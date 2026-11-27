"""Brand facts from the brand's own website (the "true values" wrong-fact detection compares against).

1. Find the pages that state checkable facts: pricing/plans, about/company, FAQ, plus the homepage — from the
   homepage's links and the sitemap (no guessed URLs).
2. Render each in headless Chromium and read the *visible* text (pricing is often filled in by JavaScript).
3. Ask the analysis model for facts, each with an exact quote copied from that page.
4. Verify in code: the quote must appear in the page text, and every amount in the value must appear in the
   quote. Anything unverified is dropped. Nothing here is trusted until the owner confirms it in the app.
"""
from __future__ import annotations

import logging
import re
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from typing import Any
from urllib.parse import urlsplit

import httpx

from .analysis import _all_nums, _nums
from .crawler import BROWSER_UA, discover_pages
from .llm import llm_json

logger = logging.getLogger("engines.site_facts")

KEYS = {
    "starting_price": "Starting price",
    "free_plan": "Free plan",
    "free_trial": "Free trial",
    "headquarters": "Headquarters",
    "founded_year": "Founded",
    "legal_name": "Company legal name",
    "customer_count": "Customers",
    "platforms": "Platforms",
}
SEVERITY = {"starting_price": "URGENT", "free_plan": "HIGH", "free_trial": "HIGH"}


def _rank(url: str) -> int:
    path = urlsplit(url).path.lower().rstrip("/")
    if re.search(r"pric|plan|subscri|buy", path):
        return 0
    if re.search(r"about|company|who-we-are|contact", path):
        return 1
    if "faq" in path:
        return 2
    if path == "":
        return 3
    return 9


def fact_pages(website: str, max_pages: int = 6) -> list[str]:
    """Homepage + the likeliest fact pages found by links/sitemap, best first."""
    base = website if website.startswith("http") else f"https://{website}"
    with httpx.Client(timeout=15) as client:
        found = discover_pages(client, base, [], max_pages=60)
    ranked = sorted({u for u in found if _rank(u) < 9}, key=lambda u: (_rank(u), len(u)))
    pages = ranked[: max_pages - 1]
    home = found[0] if found else base
    return [home] + [u for u in pages if u != home][: max_pages - 1]


def render_text(urls: list[str]) -> dict[str, str]:
    """Visible text per URL after JavaScript runs (innerText, so hidden tabs/modals are excluded)."""
    out: dict[str, str] = {}
    try:
        from playwright.sync_api import sync_playwright
    except Exception:  # noqa: BLE001
        return out
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            ctx = browser.new_context(user_agent=BROWSER_UA, locale="en-IN")
            # Keep CSS (innerText depends on what's visible); skip images, fonts and media to stay light on the site.
            ctx.route("**/*", lambda r: r.abort() if r.request.resource_type in ("image", "font", "media") else r.continue_())
            for u in urls:
                page = ctx.new_page()
                try:
                    page.goto(u, wait_until="networkidle", timeout=30000)
                except Exception:  # noqa: BLE001
                    pass
                try:
                    page.wait_for_timeout(1500)  # late price widgets
                    out[u] = page.inner_text("body", timeout=5000)
                except Exception:  # noqa: BLE001
                    out[u] = ""
                page.close()
            browser.close()
    except Exception as e:  # noqa: BLE001
        logger.warning("render_text failed: %s", e)
    return out


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s or "")
    s = s.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"').replace("–", "-").replace("—", "-")
    s = re.sub(r"₹\s+", "₹", s)
    return re.sub(r"\s+", " ", s).strip().lower()


def verify(fact: dict[str, Any], page_text: str) -> dict[str, Any] | None:
    """Keep a fact only if its quote is on the page and its amounts are in the quote."""
    quote = str(fact.get("quote") or "").strip()
    value = str(fact.get("value") or "").strip()
    if not quote or not value or len(quote) > 400:
        return None
    nt, nq = _norm(page_text), _norm(quote)
    if nq not in nt:
        # Tolerate the model joining two lines of a pricing card: every quote line must be on the page.
        parts = [p for p in re.split(r"\s*(?:\n|\||·)\s*", quote) if p.strip()]
        if len(parts) < 2 or not all(_norm(p) in nt for p in parts):
            return None
    q_nums = _all_nums(quote)
    for n in _nums(value):
        if not any(abs(n - q) <= 0.01 for q in q_nums):
            return None
    # Words in the value must come from the quote (so the quote actually supports it). Period words are exempt:
    # price cards often show "/year" or "per month" in a toggle rather than next to the amount.
    q_words = {_stem(w) for w in re.findall(r"[a-z]+", _norm(quote))}
    for w in re.findall(r"[a-z]+", _norm(value)):
        if len(w) >= 3 and w not in _EXEMPT and _stem(w) not in q_words:
            return None
    return fact


_EXEMPT = {"and", "the", "for", "per", "with", "from", "plan", "year", "years", "yearly", "month", "months", "monthly",
           "annual", "annually", "only", "inr", "gst", "incl", "excl", "plus"}


def _stem(w: str) -> str:
    return w[:-1] if len(w) > 3 and w.endswith("s") else w


def with_context(quote: str, page_text: str, min_len: int = 40) -> str:
    """A bare quote like "₹4399" proves little; show the neighbouring lines of the card it sits in
    (e.g. "Silver Plan · ₹4399 · /1 Year"). Only page lines are used, so the result stays verifiable."""
    if len(quote) >= min_len:
        return quote
    lines = [ln.strip() for ln in page_text.splitlines() if ln.strip()]
    nq = _norm(quote)
    for i, ln in enumerate(lines):
        if nq and nq in _norm(ln):
            if len(ln) > 220:
                return quote
            keep = {i}
            for j in (i - 1, i + 1, i - 2):  # nearest neighbours first; never cut a line
                if 0 <= j < len(lines) and len(" · ".join(lines[k] for k in sorted(keep | {j}))) <= 220:
                    keep.add(j)
            return " · ".join(lines[k] for k in sorted(keep))
    return quote


EXTRACT_SYSTEM = (
    "You extract checkable facts a company states about ITSELF on its own web page. Strict rules:\n"
    "- Only facts explicitly written on this page. Never infer, compute, convert currencies or guess.\n"
    "- quote: copy the exact words from the page (one line or sentence, max 200 characters) that state the fact.\n"
    "- value: use only words that appear in the quote (you may shorten it). Navigation links and buttons are not facts.\n"
    "- starting_price: ONLY if the page explicitly states a starting price ('starting at ₹X', 'plans from ₹X', "
    "'starts at', 'as low as'). Never derive it from the cheapest plan card.\n"
    "- free_plan / free_trial: what is free or the trial length, as stated (e.g. \"Lifetime free plan on mobile\").\n"
    "- headquarters: city and country as stated in an address or 'based in'. founded_year: a year the page says "
    "the company started. legal_name: e.g. '... Pvt. Ltd.'. customer_count: as stated (e.g. '1 crore+ businesses'). "
    "platforms: the apps/platforms offered (e.g. 'Android, iOS, Windows').\n"
    "- plan:<slug>: one entry per paid plan whose price is shown, value like \"₹3,999/year\", label the plan name. "
    "Use the current (not struck-through) price. If a tab or heading says which platform/bundle the plans are for "
    "(e.g. 'Desktop + Mobile', 'Android'), add it to the value and to the quote as separate parts joined with ' | ', "
    "each part copied exactly (e.g. quote 'Desktop + Mobile | Silver | ₹4399').\n"
    "- Skip anything not on the page. It is fine to return no facts."
)


STARTING_RE = re.compile(r"\b(?:start(?:s|ing)?\s+(?:at|from)|(?:plans?|pricing|prices?)\s+(?:start|from)|as\s+low\s+as|"
                         r"from\s+(?:just\s+|only\s+)?(?:₹|rs\.?|inr|\$))", re.I)


NAMED_PLATFORM_RE = re.compile(r"\b(android|ios|iphone|ipad|windows|macos|mac|linux|web|browser)\b", re.I)


def extract_from_page(url: str, text: str, brand_name: str) -> list[dict[str, Any]]:
    if len(text.strip()) < 40:
        return []
    data = llm_json(
        EXTRACT_SYSTEM,
        f"BRAND: {brand_name}\nPAGE URL: {url}\n\nPAGE TEXT (visible text after JavaScript):\n{text[:14000]}\n\n"
        "Return {\"facts\": [{\"key\": <starting_price|free_plan|free_trial|headquarters|founded_year|legal_name|"
        "customer_count|platforms|plan:<slug>>, \"label\": <short label>, \"value\": <short value>, "
        "\"quote\": <exact words from the page>}]}",
        default={"facts": []},
    ) or {"facts": []}
    out = []
    for f in (data.get("facts", []) if isinstance(data, dict) else [])[:20]:
        if not isinstance(f, dict):
            continue
        key = str(f.get("key") or "").strip().lower()
        if key not in KEYS and not re.fullmatch(r"plan:[a-z0-9][a-z0-9_-]{0,40}", key):
            continue
        fact = {
            "key": key.replace("plan:", "plan_"),
            "label": (KEYS[key] if key in KEYS else str(f.get("label") or key))[:120],
            "value": str(f.get("value") or "").strip()[:300],
            "quote": str(f.get("quote") or "").strip(),
            "sourceUrl": url,
            "severity": SEVERITY.get(key, "NORMAL"),
        }
        if key == "starting_price" and not STARTING_RE.search(fact["quote"]):
            continue  # only when the site itself states a starting price
        if key == "platforms" and not NAMED_PLATFORM_RE.search(fact["value"]):
            continue  # "Mobile App" from a history timeline isn't a platform list; need Android, iOS, Windows…
        if verify(fact, text):
            fact["quote"] = with_context(fact["quote"], text)
            out.append(fact)
    return out


def facts_from_website(website: str, brand_name: str, max_pages: int = 6) -> dict[str, Any]:
    try:
        pages = fact_pages(website, max_pages=max_pages)
    except Exception as e:  # noqa: BLE001 — discovery is best-effort; the homepage alone still helps
        logger.warning("fact page discovery failed for %s: %s", website, e)
        pages = [website if website.startswith("http") else f"https://{website}"]
    texts = render_text(pages)
    report = [{"url": u, "chars": len(texts.get(u, "")), "rendered": bool(texts.get(u))} for u in pages]
    with ThreadPoolExecutor(max_workers=4) as ex:
        per_page = list(ex.map(lambda u: extract_from_page(u, texts.get(u, ""), brand_name), pages))
    # One value per key, from the most specific page (pricing before about before FAQ before home).
    chosen: dict[str, dict[str, Any]] = {}
    for i in sorted(range(len(pages)), key=lambda i: _rank(pages[i])):
        for f in per_page[i]:
            chosen.setdefault(f["key"], f)
    return {"pages": report, "facts": list(chosen.values()),
            "extracted": sum(len(x) for x in per_page)}
