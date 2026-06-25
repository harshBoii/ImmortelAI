import base64
import io
import os
import time
from typing import Any, Dict, List, Optional, TypedDict

from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI

from agent.functions import (
    _llm_call,
    extract_text,
    logger,
    llm,
    llm_strict,
    parse_json_from_llm,
)

llm_vision = ChatOpenAI(model="gpt-5.4-mini")

_EXTRACTION_PROMPT = """You are a product research analyst.

Extract ALL product/service information visible in the provided content.
Write a detailed plain-text research memo covering:
- Product or service name and tagline
- Full description and value proposition
- Category and product type (physical product vs service)
- Key benefits and differentiators
- Target audience and use cases
- Keywords buyers might search for
- Tone and brand voice notes
- FAQs if present or implied
- Certifications, compliance, or awards mentioned
- Media URLs or image references if mentioned

Rules:
- Be factual; flag uncertainty rather than inventing specifics.
- No markdown code fences. No JSON. Narrative + headings only.
"""

_CUSTOM_PRODUCT_SCHEMA = """
You MUST return a SINGLE JSON object with the following exact shape:
{{
  "companyId": "string (MUST equal the provided companyId)",
  "name": "string",
  "description": "string or null",
  "category": "string or null",
  "productType": "SERVICE" | "PRODUCT",
  "status": "DRAFT",
  "tagline": "string or null",
  "keyBenefits": ["string", ...],
  "targetAudience": "string or null",
  "keywords": ["string", ...],
  "toneNotes": "string or null",
  "mediaUrls": ["string", ...],
  "faqs": [{{"question": "string", "answer": "string"}}, ...],
  "certifications": "string or null"
}}

STRICT RULES:
- Follow field names and nesting EXACTLY.
- productType must be "SERVICE" or "PRODUCT".
- status must be "DRAFT".
- keyBenefits, keywords, mediaUrls, faqs must be arrays (use [] if unknown).
- Do NOT add extra top-level keys.
- Return ONLY the JSON object, no backticks or extra text.
"""


class CustomProductState(TypedDict):
    company_id: str
    company_domain: Optional[str]
    source_type: str
    image_base64: Optional[str]
    image_mime_type: Optional[str]
    pdf_base64: Optional[str]
    session_id: str

    tavily_scrape_data: Optional[str]
    raw_extracted_data: str
    extraction_error: Optional[str]

    custom_product: Dict[str, Any]
    result: Dict[str, Any]


def _merge_state(state: CustomProductState, updates: Dict[str, Any]) -> CustomProductState:
    merged = dict(state)
    merged.update(updates)
    return merged  # type: ignore[return-value]


def _normalise_custom_product(
    parsed: Dict[str, Any],
    *,
    company_id: str,
) -> Dict[str, Any]:
    product_type = str(parsed.get("productType") or "SERVICE").upper()
    if product_type not in ("SERVICE", "PRODUCT"):
        product_type = "SERVICE"

    key_benefits = parsed.get("keyBenefits") or []
    keywords = parsed.get("keywords") or []
    media_urls = parsed.get("mediaUrls") or []
    faqs = parsed.get("faqs") or []

    normalised_faqs: List[Dict[str, str]] = []
    if isinstance(faqs, list):
        for item in faqs:
            if isinstance(item, dict):
                question = str(item.get("question") or "").strip()
                answer = str(item.get("answer") or "").strip()
                if question or answer:
                    normalised_faqs.append({"question": question, "answer": answer})

    return {
        "companyId": company_id,
        "name": str(parsed.get("name") or "").strip() or "Untitled Product",
        "description": parsed.get("description"),
        "category": parsed.get("category"),
        "productType": product_type,
        "status": "DRAFT",
        "tagline": parsed.get("tagline"),
        "keyBenefits": [str(b) for b in key_benefits if b] if isinstance(key_benefits, list) else [],
        "targetAudience": parsed.get("targetAudience"),
        "keywords": [str(k) for k in keywords if k] if isinstance(keywords, list) else [],
        "toneNotes": parsed.get("toneNotes"),
        "mediaUrls": [str(u) for u in media_urls if u] if isinstance(media_urls, list) else [],
        "faqs": normalised_faqs,
        "certifications": parsed.get("certifications"),
    }


def tavily_website_scraper(state: CustomProductState) -> CustomProductState:
    """Scrape company website via Tavily Extract when company_domain is https://."""
    node = "CUSTOM_PRODUCT_TAVILY_SCRAPE"
    logger.info("=" * 60)
    logger.info("[%s] Node started", node)

    company_domain = (state.get("company_domain") or "").strip()
    if not company_domain.lower().startswith("https://"):
        error = "companyDomain must start with https:// for website extraction"
        logger.warning("[%s] %s", node, error)
        return _merge_state(state, {"extraction_error": error, "raw_extracted_data": ""})

    api_key = os.environ.get("TAVILY_API_KEY", "").strip()
    if not api_key:
        error = "TAVILY_API_KEY is not set"
        logger.error("[%s] %s", node, error)
        return _merge_state(state, {"extraction_error": error, "raw_extracted_data": ""})

    try:
        from tavily import TavilyClient  # type: ignore
    except ImportError as exc:
        error = f"tavily-python not installed: {exc}"
        logger.error("[%s] %s", node, error)
        return _merge_state(state, {"extraction_error": error, "raw_extracted_data": ""})

    client = TavilyClient(api_key)
    logger.info("[%s] Extracting %s", node, company_domain)
    t0 = time.time()
    try:
        response = client.extract(urls=[company_domain])
        elapsed = time.time() - t0
        results = response.get("results") or []
        failed = response.get("failed_results") or []
        if failed:
            logger.warning("[%s] Tavily failed_results=%s", node, failed)

        raw_content = ""
        if results:
            raw_content = (results[0].get("raw_content") or "").strip()

        if not raw_content:
            error = "Tavily extract returned no content"
            logger.warning("[%s] %s", node, error)
            return _merge_state(
                state,
                {
                    "tavily_scrape_data": None,
                    "raw_extracted_data": "",
                    "extraction_error": error,
                },
            )

        logger.info("[%s] Extract complete in %.2fs — %d chars", node, elapsed, len(raw_content))
        return _merge_state(
            state,
            {
                "tavily_scrape_data": raw_content,
                "raw_extracted_data": raw_content,
                "extraction_error": None,
            },
        )
    except Exception as exc:
        elapsed = time.time() - t0
        error = f"Tavily extract failed: {exc}"
        logger.error("[%s] FAILED after %.2fs: %s", node, elapsed, exc)
        return _merge_state(state, {"extraction_error": error, "raw_extracted_data": ""})


def extract_from_image(state: CustomProductState) -> CustomProductState:
    """Extract product data from a base64-encoded image using gpt-5.4-mini vision."""
    node = "CUSTOM_PRODUCT_EXTRACT_IMAGE"
    logger.info("=" * 60)
    logger.info("[%s] Node started", node)

    image_base64 = (state.get("image_base64") or "").strip()
    mime_type = (state.get("image_mime_type") or "image/png").strip()

    if not image_base64:
        error = "imageBase64 is required for image extraction"
        return _merge_state(state, {"extraction_error": error, "raw_extracted_data": ""})

    data_url = f"data:{mime_type};base64,{image_base64}"
    message = HumanMessage(
        content=[
            {"type": "text", "text": _EXTRACTION_PROMPT},
            {"type": "image_url", "image_url": {"url": data_url}},
        ]
    )

    t0 = time.time()
    try:
        response = llm_vision.invoke([message])
        elapsed = time.time() - t0
        raw = extract_text(response)
        if not raw:
            error = "Image extraction returned empty content"
            logger.warning("[%s] %s", node, error)
            return _merge_state(state, {"extraction_error": error, "raw_extracted_data": ""})

        logger.info("[%s] Extraction complete in %.2fs — %d chars", node, elapsed, len(raw))
        return _merge_state(
            state,
            {"raw_extracted_data": raw, "extraction_error": None},
        )
    except Exception as exc:
        elapsed = time.time() - t0
        error = f"Image extraction failed: {exc}"
        logger.error("[%s] FAILED after %.2fs: %s", node, elapsed, exc)
        return _merge_state(state, {"extraction_error": error, "raw_extracted_data": ""})


def _extract_pdf_text(pdf_base64: str) -> str:
    from pypdf import PdfReader  # type: ignore

    pdf_bytes = base64.b64decode(pdf_base64, validate=True)
    reader = PdfReader(io.BytesIO(pdf_bytes))
    pages: List[str] = []
    for page in reader.pages:
        text = page.extract_text() or ""
        if text.strip():
            pages.append(text.strip())
    return "\n\n".join(pages)


def extract_from_pdf(state: CustomProductState) -> CustomProductState:
    """Extract product data from a base64-encoded PDF using pypdf + gpt-5.4-mini."""
    node = "CUSTOM_PRODUCT_EXTRACT_PDF"
    logger.info("=" * 60)
    logger.info("[%s] Node started", node)

    pdf_base64 = (state.get("pdf_base64") or "").strip()
    if not pdf_base64:
        error = "pdfBase64 is required for PDF extraction"
        return _merge_state(state, {"extraction_error": error, "raw_extracted_data": ""})

    try:
        pdf_text = _extract_pdf_text(pdf_base64)
    except Exception as exc:
        error = f"PDF text extraction failed: {exc}"
        logger.error("[%s] %s", node, error)
        return _merge_state(state, {"extraction_error": error, "raw_extracted_data": ""})

    if not pdf_text.strip():
        error = "PDF contains no extractable text"
        logger.warning("[%s] %s", node, error)
        return _merge_state(state, {"extraction_error": error, "raw_extracted_data": ""})

    prompt = f"""{_EXTRACTION_PROMPT}

PDF CONTENT:
---
{pdf_text[:16000]}
---
"""

    try:
        raw = _llm_call(prompt, node, llm_client=llm)
        if not raw:
            error = "PDF extraction returned empty content"
            return _merge_state(state, {"extraction_error": error, "raw_extracted_data": ""})

        logger.info("[%s] Extraction complete — %d chars", node, len(raw))
        return _merge_state(
            state,
            {"raw_extracted_data": raw, "extraction_error": None},
        )
    except Exception as exc:
        error = f"PDF extraction failed: {exc}"
        logger.error("[%s] %s", node, error)
        return _merge_state(state, {"extraction_error": error, "raw_extracted_data": ""})


def structure_custom_product(state: CustomProductState) -> CustomProductState:
    """Convert raw extracted data into structured CustomProduct JSON."""
    node = "CUSTOM_PRODUCT_STRUCTURE"
    logger.info("=" * 60)
    logger.info("[%s] Node started", node)

    if state.get("extraction_error"):
        logger.warning("[%s] Skipping — extraction_error present", node)
        return state

    raw_data = (state.get("raw_extracted_data") or "").strip()
    if not raw_data:
        return _merge_state(
            state,
            {"extraction_error": "No raw extracted data available for structuring"},
        )

    company_id = state["company_id"]
    source_type = state.get("source_type") or "unknown"

    prompt = f"""You are a product structuring engine.

Map the extracted product research below into ONE strict JSON object
matching the CustomProduct schema for companyId="{company_id}".

SOURCE TYPE: {source_type}

EXTRACTED RESEARCH:
---
{raw_data[:16000]}
---

{_CUSTOM_PRODUCT_SCHEMA}
"""

    raw = _llm_call(prompt, node, llm_client=llm_strict)
    parsed = parse_json_from_llm(raw)

    if not isinstance(parsed, dict):
        logger.warning("[%s] LLM returned non-object; using empty fallback", node)
        parsed = {}

    custom_product = _normalise_custom_product(parsed, company_id=company_id)
    logger.info(
        "[%s] Node complete — product=%s | type=%s",
        node,
        custom_product.get("name"),
        custom_product.get("productType"),
    )
    return _merge_state(state, {"custom_product": custom_product})


def build_response(state: CustomProductState) -> CustomProductState:
    """Assemble the final API response payload."""
    node = "CUSTOM_PRODUCT_BUILD_RESPONSE"
    logger.info("=" * 60)
    logger.info("[%s] Node started", node)

    source_type = state.get("source_type") or "unknown"
    raw_data = state.get("raw_extracted_data") or ""
    custom_product = state.get("custom_product") or {}

    extraction: Dict[str, Any] = {
        "sourceType": source_type,
        "rawContentLength": len(raw_data),
    }
    if source_type == "website" and state.get("tavily_scrape_data"):
        extraction["tavilyScrapeData"] = state["tavily_scrape_data"]

    result = {
        "customProduct": custom_product,
        "extraction": extraction,
    }
    if state.get("extraction_error"):
        result["error"] = state["extraction_error"]

    logger.info("[%s] Node complete", node)
    return _merge_state(state, {"result": result})
