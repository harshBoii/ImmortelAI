"""FastAPI routes for the engine service. All routes require the shared secret header
`x-immortel-secret` when IMMORTEL_WEBHOOK_SECRET (or AUTH_SECRET) is configured."""
from __future__ import annotations

import asyncio
import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

import httpx
from fastapi import APIRouter, BackgroundTasks, Depends, Header, HTTPException, Request
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse

from . import analysis, chat_intel, crawler, presence_check, prompt_suggest, site_facts, sources
from .adapters import run_engine
from .config import ENGINE_IDS, engines_status, shared_secret
from .guard import check_followup

logger = logging.getLogger("engines.routes")


def require_secret(x_immortel_secret: str | None = Header(default=None)) -> None:
    secret = shared_secret()
    if secret and x_immortel_secret != secret:
        raise HTTPException(status_code=401, detail="Unauthorized")


router = APIRouter(dependencies=[Depends(require_secret)])


def post_webhook(url: str, payload: dict[str, Any], attempts: int = 4) -> bool:
    if not url:
        return False
    headers = {"Content-Type": "application/json"}
    if shared_secret():
        headers["x-immortel-secret"] = shared_secret()  # type: ignore[assignment]
    delay = 1.0
    for i in range(attempts):
        try:
            r = httpx.post(url, content=json.dumps(payload, default=str), headers=headers, timeout=60)
            if r.status_code < 300:
                return True
            logger.warning("webhook %s -> %s %s", url, r.status_code, r.text[:200])
        except Exception as e:  # noqa: BLE001
            logger.warning("webhook %s failed: %s", url, e)
        time.sleep(delay)
        delay *= 2
    return False


# ── Models ────────────────────────────────────────────────────────────────
class Subject(BaseModel):
    name: str
    aliases: list[str] = []
    domains: list[str] = []
    isSelf: bool = False


class Fact(BaseModel):
    key: str
    label: str | None = None
    value: str
    unit: str | None = None
    history: list[dict[str, Any]] = []


class BatchItem(BaseModel):
    key: str
    engine: str
    text: str
    locale: str = "en-IN"
    locationHint: str | None = "IN"


class RunBatchRequest(BaseModel):
    batchId: str
    webhookUrl: str
    items: list[BatchItem]
    subjects: list[Subject] = []
    facts: list[Fact] = []
    brandName: str = ""
    concurrency: int = Field(default=6, ge=1, le=16)
    chunkSize: int = Field(default=10, ge=1, le=50)


def _analyze(answer: dict[str, Any], subjects: list[dict[str, Any]], facts: list[dict[str, Any]], brand_name: str) -> dict[str, Any]:
    if answer.get("status") != "OK":
        return {"mentions": [], "brandMentioned": False, "ownCited": False, "citations": [], "claims": []}
    res = analysis.analyze_answer(answer["text"], answer["citations"], subjects)
    own = next((x for x in subjects if x.get("isSelf")), {})
    aliases = [own.get("name", ""), *(own.get("aliases") or [])]
    rivals = [n for x in subjects if not x.get("isSelf") for n in [x.get("name", ""), *(x.get("aliases") or [])] if n]
    claims = analysis.extract_claims(answer["text"], brand_name, facts, aliases, rivals) if facts and res["brandMentioned"] else []
    urls = [c["url"] for c in answer["citations"]]
    for c in claims:
        if c["verdict"] in ("CONTRADICTS", "OUTDATED"):
            c["likelySourceUrl"] = analysis.find_origin(c["statedValue"], urls)
    res["claims"] = claims
    return res


def _process_batch(req: RunBatchRequest) -> None:
    subjects = [s.model_dump() for s in req.subjects]
    facts = [f.model_dump() for f in req.facts]
    buf: list[dict[str, Any]] = []
    total = len(req.items)
    done = 0
    t0 = time.time()

    def one(item: BatchItem) -> dict[str, Any]:
        ans = run_engine(item.engine, [{"role": "user", "content": item.text}], locale=item.locale,
                         location_hint=item.locationHint, origin="SCHEDULED")
        return {"key": item.key, "answer": ans, "analysis": _analyze(ans, subjects, facts, req.brandName)}

    with ThreadPoolExecutor(max_workers=req.concurrency) as ex:
        futures = [ex.submit(one, it) for it in req.items]
        for fut in as_completed(futures):
            try:
                buf.append(fut.result())
            except Exception as e:  # noqa: BLE001
                logger.error("batch item failed: %s", e)
            done += 1
            if len(buf) >= req.chunkSize:
                post_webhook(req.webhookUrl, {"batchId": req.batchId, "results": buf, "done": False,
                                              "progress": {"done": done, "total": total}})
                buf = []
    post_webhook(req.webhookUrl, {"batchId": req.batchId, "results": buf, "done": True,
                                  "progress": {"done": done, "total": total, "seconds": int(time.time() - t0)}})


# ── Routes ────────────────────────────────────────────────────────────────
@router.get("/engines/status")
def status() -> dict[str, Any]:
    return {"engines": engines_status()}


@router.post("/engines/run-batch", status_code=202)
def run_batch(req: RunBatchRequest, background: BackgroundTasks) -> dict[str, Any]:
    bad = [i.engine for i in req.items if i.engine not in ENGINE_IDS]
    if bad:
        raise HTTPException(400, f"Unknown engines: {sorted(set(bad))}")
    background.add_task(_process_batch, req)
    return {"accepted": True, "batchId": req.batchId, "items": len(req.items)}


class AnswerRequest(BaseModel):
    engine: str
    text: str | None = None
    messages: list[dict[str, str]] | None = None
    locale: str = "en-IN"
    locationHint: str | None = "IN"
    subjects: list[Subject] = []
    facts: list[Fact] = []
    brandName: str = ""
    origin: str = "WIDGET_FRESH"


@router.post("/engines/answer")
def answer(req: AnswerRequest) -> dict[str, Any]:
    if req.engine not in ENGINE_IDS:
        raise HTTPException(400, "Unknown engine")
    msgs = req.messages or [{"role": "user", "content": req.text or ""}]
    ans = run_engine(req.engine, msgs, locale=req.locale, location_hint=req.locationHint, origin=req.origin)
    return {"answer": ans, "analysis": _analyze(ans, [s.model_dump() for s in req.subjects],
                                                [f.model_dump() for f in req.facts], req.brandName)}


class GuardConfig(BaseModel):
    brandName: str
    category: str = ""
    contextQuestion: str = ""
    strictness: str = "standard"


class ChatRequest(BaseModel):
    engines: list[str]
    threads: dict[str, list[dict[str, str]]] = {}
    text: str
    locale: str = "en-IN"
    locationHint: str | None = "IN"
    guard: GuardConfig
    subjects: list[Subject] = []


@router.post("/engines/chat")
async def chat(req: ChatRequest):
    """SSE stream: guard → engine_start × N → engine_done × N (as each finishes) → done."""
    engines = [e for e in req.engines if e in ENGINE_IDS]
    subjects = [s.model_dump() for s in req.subjects]

    async def gen():
        g = await asyncio.to_thread(check_followup, req.text, brand_name=req.guard.brandName,
                                    category=req.guard.category, context_question=req.guard.contextQuestion,
                                    strictness=req.guard.strictness)
        yield {"event": "guard", "data": json.dumps({"allowed": g["allowed"], "reason": g["reason"],
                                                     "redactions": g["redactions"], "text": g["text"]})}
        if not g["allowed"]:
            yield {"event": "done", "data": "{}"}
            return
        for e in engines:
            yield {"event": "engine_start", "data": json.dumps({"engine": e})}

        async def run_one(e: str) -> dict[str, Any]:
            msgs = list(req.threads.get(e, [])) + [{"role": "user", "content": g["text"]}]
            ans = await asyncio.to_thread(run_engine, e, msgs, locale=req.locale, location_hint=req.locationHint,
                                          origin="VISITOR_CHAT")
            ana = analysis.analyze_answer(ans["text"], ans["citations"], subjects) if ans["status"] == "OK" else None
            return {"engine": e, "answer": ans, "analysis": ana}

        tasks = [asyncio.create_task(run_one(e)) for e in engines]
        for coro in asyncio.as_completed(tasks):
            res = await coro
            yield {"event": "engine_done", "data": json.dumps(res, default=str)}
        yield {"event": "done", "data": "{}"}

    return EventSourceResponse(gen(), ping=10)


class AnalyzeRequest(BaseModel):
    text: str
    citations: list[dict[str, Any]] = []
    subjects: list[Subject] = []
    facts: list[Fact] = []
    brandName: str = ""


@router.post("/analyze/answer")
def analyze(req: AnalyzeRequest) -> dict[str, Any]:
    ans = {"status": "OK", "text": req.text, "citations": req.citations}
    return _analyze(ans, [s.model_dump() for s in req.subjects], [f.model_dump() for f in req.facts], req.brandName)


@router.post("/chat/turn")
def chat_turn(payload: dict[str, Any]) -> dict[str, Any]:
    return chat_intel.turn_analyze(payload)


@router.post("/chat/summarize")
def chat_summarize(payload: dict[str, Any]) -> dict[str, Any]:
    return chat_intel.summarize(payload)


@router.post("/chat/digest")
def chat_digest(payload: dict[str, Any]) -> dict[str, Any]:
    return chat_intel.digest(payload)


@router.post("/chat/brand-answer")
def chat_brand_answer(payload: dict[str, Any]) -> dict[str, Any]:
    return chat_intel.brand_answer(payload)


class AuditRequest(BaseModel):
    auditId: str
    domain: str
    urls: list[str] = []
    maxPages: int = Field(default=25, ge=1, le=100)
    facts: list[str] = []
    bots: list[str] | None = None
    webhookUrl: str = ""
    sync: bool = False


def _run_audit(req: AuditRequest) -> dict[str, Any]:
    try:
        res = crawler.audit(req.domain, urls=req.urls, max_pages=req.maxPages, facts=req.facts, bots=req.bots)
        payload = {"auditId": req.auditId, "status": "DONE", **res}
    except Exception as e:  # noqa: BLE001
        logger.exception("audit failed")
        payload = {"auditId": req.auditId, "status": "FAILED", "error": str(e)[:500]}
    if req.webhookUrl:
        post_webhook(req.webhookUrl, payload)
    return payload


@router.post("/crawler/audit")
def crawler_audit(req: AuditRequest, background: BackgroundTasks) -> dict[str, Any]:
    if req.sync:
        return _run_audit(req)
    background.add_task(_run_audit, req)
    return {"accepted": True, "auditId": req.auditId}


class ClassifyRequest(BaseModel):
    items: list[dict[str, str]]


@router.post("/sources/classify")
def sources_classify(req: ClassifyRequest) -> dict[str, Any]:
    return {"items": sources.classify(req.items)}


class PresenceRequest(BaseModel):
    jobId: str = ""
    urls: list[str]
    brandNames: list[str]
    competitors: dict[str, list[str]] = {}
    values: list[str] = []
    webhookUrl: str = ""
    sync: bool = False


@router.post("/sources/presence")
def sources_presence(req: PresenceRequest, background: BackgroundTasks) -> dict[str, Any]:
    def run() -> dict[str, Any]:
        res = {"jobId": req.jobId, "results": sources.presence_many(req.urls[:200], req.brandNames, req.competitors, req.values)}
        if req.webhookUrl:
            post_webhook(req.webhookUrl, res)
        return res
    if req.sync:
        return run()
    background.add_task(run)
    return {"accepted": True, "jobId": req.jobId}


class SiteFactsRequest(BaseModel):
    websiteUrl: str
    brandName: str = ""
    maxPages: int = Field(default=6, ge=1, le=10)


@router.post("/facts/from-website")
def facts_from_website(req: SiteFactsRequest) -> dict[str, Any]:
    """Facts the brand states on its own site, each with a verified quote and page URL (suggestions only)."""
    return site_facts.facts_from_website(req.websiteUrl, req.brandName, max_pages=req.maxPages)


class PromptSuggestRequest(BaseModel):
    profile: dict[str, Any]
    competitors: list[str] = []
    existing: list[str] = []
    count: int = Field(default=15, ge=1, le=30)


@router.post("/prompts/suggest")
def prompts_suggest(req: PromptSuggestRequest) -> dict[str, Any]:
    return {"prompts": prompt_suggest.suggest_prompts(req.profile, req.competitors, req.existing, req.count)}


class AeoPresenceRequest(BaseModel):
    productName: str = Field(min_length=2, max_length=80)
    website: str = Field(min_length=3, max_length=2048)
    clientIp: str = Field(default="", max_length=64)


@router.post("/public/aeo-presence")
def aeo_presence(req: AeoPresenceRequest, request: Request) -> dict[str, Any]:
    """Free AI-presence check for the Flotic landing page. 3 fresh checks per IP per week; results are
    cached per domain for a week (cached answers don't count against the limit). The caller (Immortel,
    authenticated by the shared secret) forwards the visitor's IP as `clientIp`."""
    ip = req.clientIp or (request.client.host if request.client else "") or "unknown"
    try:
        return presence_check.run_check(req.productName, req.website, ip)
    except presence_check.InvalidSite as e:
        raise HTTPException(422, str(e)) from e
    except presence_check.RateLimited as e:
        days = max(1, -(-e.retry_after_s // 86400))
        raise HTTPException(
            429, f"You've used your {presence_check.IP_LIMIT} free checks this week. Try again in {days} day{'s' if days > 1 else ''}.",
            headers={"Retry-After": str(e.retry_after_s)}) from e
