from fastapi import FastAPI, BackgroundTasks, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
import uuid

from class_schema import (
    AeoRequest,
    CompanyBountyRequest,
    CompanyRadarRequest,
    CompanySeedRequest,
    CustomProductRequest,
    WinningFormulaJobAck,
    WinningFormulaRequest,
)
from agent import aeo_agent_app
from agent.functions import preflight
from agent.companySeeder import company_seeder_app
from agent.companyRadar.functions import build_company_radar_api_response
from agent.companyRadar.pipe import geo_radar_app
from agent.companyBounty.pipe import company_bounty_app
from agent.customProduct.pipe import custom_product_app
from agent.winningFormula import winning_formula_app


app = FastAPI(
    title="Immortel AI API",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Engine service: real engine answers, analysis, crawler audit, sources, chat intelligence.
from agent.engines.routes import router as engines_router  # noqa: E402

app.include_router(engines_router)


@app.get("/health")
async def health_check():
    return {"status": "ok"}


@app.post("/aeo/page")
async def generate_aeo_page(payload: AeoRequest):
    """
    Run the AEO LangGraph pipeline and return the final state.
    """
    state_in = preflight(payload.model_dump())
    state = aeo_agent_app.invoke(
        state_in,
        config={"configurable": {"thread_id": payload.session_id}},
    )

    content_type = state.get("content_type", "BLOG")
    page = state.get("page")

    response = {
        "content_type": content_type,
        "status": state.get("status"),
        "content": page,
        "slug": state.get("slug"),
        "seo_title": state.get("seo_title"),
        "rejection_reason": state.get("rejection_reason"),
        "duplicate_status": state.get("duplicate_status"),
        "duplicate_reason": state.get("duplicate_reason"),
        "page": page,
        "drafted_facts_count": len(state.get("drafted_facts", [])),
        "verified_facts_count": len(state.get("verified_facts", [])),
        "faq_count": len(state.get("faq", [])),
        "claims_count": len(state.get("claims", [])),
        "prompt": payload.query,
        "dna_applied": {
            "communication": payload.communicationDna is not None,
            "audience": payload.audienceDna is not None,
            "compliance": payload.complianceDna is not None,
        },
    }

    print("Response from AEO Page :   ", response)
    return response


@app.post("/company/seed")
async def seed_company(payload: CompanySeedRequest):
    """
    Run the Company Seeder LangGraph pipeline to build a structured
    company profile (company, brandEntity, offerings, branding).
    """
    state = company_seeder_app.invoke(
        {
            "website_url": payload.website_url,
            "linkedin_url": payload.linkedin_url,
            "timestamp_iso": None,
            "tavily_scrape_data": None,
            "company_research_raw": "",
            "research_data_consistent": None,
            "company": {},
            "brandEntity": {},
            "offerings": [],
            "branding": None,
        },
        config={"configurable": {"thread_id": payload.session_id}},
    )

    return {
        "company": state.get("company"),
        "brandEntity": state.get("brandEntity"),
        "offerings": state.get("offerings"),
        "branding": state.get("branding"),
    }


@app.post("/company/radar")
async def company_radar(payload: CompanyRadarRequest):
    """
    Run the Company Radar pipeline to compute topic coverage,
    prompts, citations and metrics for a brand and its competitors.
    """
    state = geo_radar_app.invoke(
        {
            "company": payload.company.model_dump(),
            "brand_entity": payload.brandEntity.model_dump(),
            "llm_topics": payload.llmTopics,
            "competitors": payload.competitors,
            "models": payload.models,
            "webhook_url": (payload.webhookUrl or "").strip(),
            "topics": [],
            "prompts": [],
            "raw_responses": [],
            "citations": [],
            "aggregated": {},
            "metrics": {},
            "result": {},
            "webhook_delivery": {},
            "session_id": payload.session_id,
        },
        config={"configurable": {"thread_id": payload.session_id}},
    )

    # GeoRadarState.build_response stores the final payload in state["result"]
    res=build_company_radar_api_response(state)
    print("Response from Company Radar :   ", res)
    return res




def _resolve_custom_product_source(payload: CustomProductRequest) -> tuple[str, str]:
    """Return (source_type, error_message). error_message is empty when valid."""
    sources = []
    if (payload.companyDomain or "").strip():
        sources.append("website")
    if (payload.imageBase64 or "").strip():
        sources.append("image")
    if (payload.pdfBase64 or "").strip():
        sources.append("pdf")

    if len(sources) == 0:
        return "", "Provide exactly one of: companyDomain, imageBase64, pdfBase64"
    if len(sources) > 1:
        return "", "Provide exactly one of: companyDomain, imageBase64, pdfBase64"
    return sources[0], ""


@app.post("/company/custom-product")
async def company_custom_product(payload: CustomProductRequest):
    """
    Extract product data from a website, image, or PDF and return
    structured CustomProduct JSON for downstream persistence.
    """
    source_type, source_error = _resolve_custom_product_source(payload)
    if source_error:
        raise HTTPException(status_code=400, detail=source_error)

    if source_type == "website":
        domain = (payload.companyDomain or "").strip()
        if not domain.lower().startswith("https://"):
            raise HTTPException(
                status_code=400,
                detail="companyDomain must start with https:// for website extraction",
            )

    state = custom_product_app.invoke(
        {
            "company_id": payload.companyId,
            "company_domain": (payload.companyDomain or "").strip() or None,
            "source_type": source_type,
            "image_base64": (payload.imageBase64 or "").strip() or None,
            "image_mime_type": (payload.imageMimeType or "image/png").strip(),
            "pdf_base64": (payload.pdfBase64 or "").strip() or None,
            "session_id": payload.session_id,
            "tavily_scrape_data": None,
            "raw_extracted_data": "",
            "extraction_error": None,
            "custom_product": {},
            "result": {},
        },
        config={"configurable": {"thread_id": payload.session_id}},
    )

    extraction_error = state.get("extraction_error")
    if extraction_error:
        raise HTTPException(status_code=400, detail=extraction_error)

    result = state.get("result") or {}
    custom_product = result.get("customProduct") or {}
    if not custom_product.get("name"):
        raise HTTPException(status_code=500, detail="Failed to structure custom product")

    return result


@app.post("/company/bounty")
async def company_bounty(payload: CompanyBountyRequest):
    """
    Run the Company Bounty pipeline to discover niche topics
    and generate AEO-focused prompts for each.
    """
    state = company_bounty_app.invoke(
        {
            "company": payload.company.model_dump(),
            "brand_entity": payload.brandEntity.model_dump(),
            "competitors": payload.competitors,
            "models": payload.models,
            "stand_out_products": [p.model_dump() for p in payload.standOutProducts],
            "niches": [],
            "niche_prompts": [],
            "result": {},
            "session_id": payload.session_id,
        },
        config={"configurable": {"thread_id": payload.session_id}},
    )

    print("state", state)
    return state.get("result") or {}


def _run_winning_formula_job(job_id: str, payload: WinningFormulaRequest) -> None:
    """
    Background runner for the winning formula LangGraph pipeline.
    """
    state_in = {
        "job_id": job_id,
        "company_id": payload.company_id,
        "meta_integration_id": payload.meta_integration_id,
        "generated_at": payload.generated_at.isoformat(),
        "items": [item.model_dump() for item in payload.items],
        "webhook_url": (payload.webhook_url or "").strip(),
    }
    # meta_id defaults to meta_integration_id as per plan assumptions
    state_in["meta_id"] = payload.meta_integration_id

    winning_formula_app.invoke(
        state_in,
        config={"configurable": {"thread_id": job_id}},
    )


@app.post(
    "/winning-formula/from-meta-analyzed-assets",
    response_model=WinningFormulaJobAck,
)
async def enqueue_winning_formula(
    payload: WinningFormulaRequest,
    background_tasks: BackgroundTasks,
):
    """
    Accept Meta analyzed assets and enqueue a background job
    that builds the winningFormula and posts to the webhook.
    """
    job_id = str(uuid.uuid4())

    background_tasks.add_task(_run_winning_formula_job, job_id, payload)

    input_summary = {
        "items_count": len(payload.items),
        "asset_ids": [item.asset.id for item in payload.items],
    }

    return WinningFormulaJobAck(
        ok=True,
        job_id=job_id,
        company_id=payload.company_id,
        meta_integration_id=payload.meta_integration_id,
        generated_at=payload.generated_at,
        input_summary=input_summary,
    )


@app.get("/")
async def root():
    return {"message": "Immortel AI FastAPI server is running"}

@app.post("/webhook")
async def telnyx_webhook(request: Request):
    # Telnyx call control events — handle later if needed
    return {"ok": True}