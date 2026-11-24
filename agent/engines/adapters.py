"""Engine adapters. Each returns the same answer shape:

{
  engine, model, configVersion, settings: {webSearch, locale, locationHint, tool},
  text, citations: [{url, title, position}],
  usage: {inputTokens, outputTokens, toolCalls}, costUsd, latencyMs,
  rawResponseKey, status: OK | ERROR | UNAVAILABLE, error?
}

No system prompt is added: we want what the engine says to a plain question, not a steered answer.
"""
from __future__ import annotations

import logging
import threading
import time
from typing import Any, Callable

import httpx

from . import storage
from .config import compute_cost, config_version, engine_api_key, engine_config, load_config

logger = logging.getLogger("engines.adapters")

Message = dict[str, str]  # {"role": "user"|"assistant", "content": str}


# ── Circuit breaker (per process) ──────────────────────────────────────────
class _Breaker:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.failures: dict[str, int] = {}
        self.open_until: dict[str, float] = {}

    def is_open(self, engine: str) -> bool:
        with self.lock:
            return time.time() < self.open_until.get(engine, 0)

    def record(self, engine: str, ok: bool) -> None:
        cfg = load_config()["breaker"]
        with self.lock:
            if ok:
                self.failures[engine] = 0
                return
            self.failures[engine] = self.failures.get(engine, 0) + 1
            if self.failures[engine] >= int(cfg.get("failure_threshold", 5)):
                self.open_until[engine] = time.time() + int(cfg.get("open_seconds", 60))
                self.failures[engine] = 0
                logger.warning("circuit open for %s", engine)


breaker = _Breaker()


def _is_transient(err: Exception) -> bool:
    status = getattr(err, "status_code", None) or getattr(getattr(err, "response", None), "status_code", None)
    if status in (408, 409, 425, 429, 500, 502, 503, 504, 529):
        return True
    name = type(err).__name__.lower()
    msg = str(err).lower()
    return any(k in name for k in ("timeout", "connection", "ratelimit", "overloaded", "servererror")) or \
        any(k in msg for k in ("429", "503", "timed out", "overloaded", "temporarily"))


def _with_retries(fn: Callable[[], dict[str, Any]], attempts: int = 3) -> dict[str, Any]:
    delay = 1.5
    for i in range(attempts):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001
            if i == attempts - 1 or not _is_transient(e):
                raise
            logger.info("transient error (%s), retry %d in %.1fs", type(e).__name__, i + 1, delay)
            time.sleep(delay)
            delay *= 2.5
    raise RuntimeError("unreachable")


def _dedupe_citations(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    out = []
    for it in items:
        url = (it.get("url") or "").strip()
        if not url or url in seen:
            continue
        seen.add(url)
        out.append({"url": url, "title": (it.get("title") or "")[:300], "position": len(out) + 1})
    return out


# ── Providers ──────────────────────────────────────────────────────────────
def _openai(cfg: dict, key: str, messages: list[Message], location_hint: str | None, web_search: bool) -> dict:
    from openai import OpenAI
    client = OpenAI(api_key=key, timeout=cfg.get("timeout_s", 90), max_retries=0)
    tools: list[dict[str, Any]] = []
    if web_search:
        tool: dict[str, Any] = {"type": "web_search", "search_context_size": cfg.get("search_context_size", "medium")}
        if location_hint:
            tool["user_location"] = {"type": "approximate", "country": location_hint}
        tools.append(tool)
    resp = client.responses.create(model=cfg["model"], input=messages, tools=tools)
    cites: list[dict[str, Any]] = []
    tool_calls = 0
    for item in resp.output or []:
        itype = getattr(item, "type", "")
        if itype == "web_search_call":
            tool_calls += 1
        if itype == "message":
            for part in getattr(item, "content", []) or []:
                for ann in getattr(part, "annotations", []) or []:
                    if getattr(ann, "type", "") == "url_citation":
                        cites.append({"url": ann.url, "title": getattr(ann, "title", "")})
    usage = resp.usage
    return {
        "text": resp.output_text or "",
        "citations": cites,
        "inputTokens": getattr(usage, "input_tokens", 0) if usage else 0,
        "outputTokens": getattr(usage, "output_tokens", 0) if usage else 0,
        "toolCalls": tool_calls,
        "model": getattr(resp, "model", cfg["model"]),
        "raw": resp.model_dump(),
    }


def _anthropic(cfg: dict, key: str, messages: list[Message], location_hint: str | None, web_search: bool) -> dict:
    import anthropic
    client = anthropic.Anthropic(api_key=key, timeout=cfg.get("timeout_s", 120), max_retries=0)
    tools: list[dict[str, Any]] = []
    if web_search:
        tool: dict[str, Any] = {"type": cfg.get("tool_type", "web_search_20250305"), "name": "web_search",
                                "max_uses": int(cfg.get("max_uses", 3))}
        if location_hint:
            tool["user_location"] = {"type": "approximate", "country": location_hint}
        tools.append(tool)
    convo: list[dict[str, Any]] = [{"role": m["role"], "content": m["content"]} for m in messages]
    texts: list[str] = []
    cites: list[dict[str, Any]] = []
    in_tok = out_tok = tool_calls = 0
    raws = []
    model_used = cfg["model"]
    for _ in range(4):  # server tools may pause a long turn; continue it
        resp = client.messages.create(model=cfg["model"], max_tokens=int(cfg.get("max_tokens", 1500)),
                                      messages=convo, tools=tools)
        raws.append(resp.model_dump())
        model_used = resp.model
        for block in resp.content:
            if block.type == "text":
                texts.append(block.text)
                for c in getattr(block, "citations", None) or []:
                    url = getattr(c, "url", None)
                    if url:
                        cites.append({"url": url, "title": getattr(c, "title", "")})
        u = resp.usage
        in_tok += getattr(u, "input_tokens", 0) or 0
        out_tok += getattr(u, "output_tokens", 0) or 0
        stu = getattr(u, "server_tool_use", None)
        tool_calls += (getattr(stu, "web_search_requests", 0) or 0) if stu else 0
        if resp.stop_reason != "pause_turn":
            break
        convo = convo + [{"role": "assistant", "content": resp.content}]
    return {"text": "".join(texts).strip(), "citations": cites, "inputTokens": in_tok, "outputTokens": out_tok,
            "toolCalls": tool_calls, "model": model_used, "raw": {"responses": raws}}


def _resolve_redirect(url: str) -> str:
    """Gemini grounding returns redirect URLs; resolve to the real page (best effort)."""
    if "grounding-api-redirect" not in url and "vertexaisearch" not in url:
        return url
    try:
        r = httpx.head(url, follow_redirects=False, timeout=6)
        loc = r.headers.get("location")
        if loc:
            return loc
        r = httpx.get(url, follow_redirects=True, timeout=8)
        return str(r.url)
    except Exception:  # noqa: BLE001
        return url


def _gemini(cfg: dict, key: str, messages: list[Message], location_hint: str | None, web_search: bool) -> dict:
    from google import genai
    from google.genai import types
    client = genai.Client(api_key=key)
    contents = [types.Content(role="user" if m["role"] == "user" else "model", parts=[types.Part(text=m["content"])])
                for m in messages]
    gen_cfg = types.GenerateContentConfig(tools=[types.Tool(google_search=types.GoogleSearch())] if web_search else None)
    resp = client.models.generate_content(model=cfg["model"], contents=contents, config=gen_cfg)
    cites: list[dict[str, Any]] = []
    tool_calls = 0
    try:
        gm = resp.candidates[0].grounding_metadata
        if gm:
            tool_calls = len(gm.web_search_queries or [])
            for ch in gm.grounding_chunks or []:
                web = getattr(ch, "web", None)
                if web and web.uri:
                    cites.append({"url": _resolve_redirect(web.uri), "title": web.title or ""})
    except (IndexError, AttributeError):
        pass
    um = resp.usage_metadata
    return {"text": resp.text or "", "citations": cites,
            "inputTokens": getattr(um, "prompt_token_count", 0) or 0,
            "outputTokens": getattr(um, "candidates_token_count", 0) or 0,
            "toolCalls": tool_calls, "model": cfg["model"], "raw": resp.model_dump(mode="json")}


def _perplexity(cfg: dict, key: str, messages: list[Message], location_hint: str | None, web_search: bool) -> dict:
    body: dict[str, Any] = {"model": cfg["model"], "messages": messages}
    if location_hint:
        body["web_search_options"] = {"user_location": {"country": location_hint}}
    r = httpx.post(f"{cfg.get('base_url', 'https://api.perplexity.ai').rstrip('/')}/chat/completions",
                   headers={"Authorization": f"Bearer {key}"}, json=body, timeout=cfg.get("timeout_s", 90))
    r.raise_for_status()
    data = r.json()
    cites = [{"url": s.get("url"), "title": s.get("title", "")} for s in data.get("search_results") or []]
    if not cites:
        cites = [{"url": u, "title": ""} for u in data.get("citations") or []]
    usage = data.get("usage") or {}
    return {"text": data["choices"][0]["message"]["content"], "citations": cites,
            "inputTokens": usage.get("prompt_tokens", 0), "outputTokens": usage.get("completion_tokens", 0),
            "toolCalls": 1 if web_search else 0, "model": data.get("model", cfg["model"]), "raw": data}


PROVIDERS: dict[str, Callable[..., dict]] = {
    "openai": _openai, "anthropic": _anthropic, "gemini": _gemini, "perplexity": _perplexity,
}


def run_engine(engine: str, messages: list[Message], *, locale: str = "en-IN", location_hint: str | None = "IN",
               store_raw: bool = True, origin: str = "SCHEDULED") -> dict[str, Any]:
    """Call one engine. Never raises: errors come back as status ERROR / UNAVAILABLE."""
    cfg = engine_config(engine)
    web_search = bool(cfg.get("web_search", True))
    base = {
        "engine": engine, "model": cfg.get("model"), "configVersion": config_version(),
        "settings": {"webSearch": web_search, "locale": locale, "locationHint": location_hint,
                     "tool": cfg.get("tool_type") or ("web_search" if web_search else None), "temperature": None},
        "text": "", "citations": [], "usage": {"inputTokens": 0, "outputTokens": 0, "toolCalls": 0},
        "costUsd": 0.0, "latencyMs": 0, "rawResponseKey": None, "origin": origin,
    }
    key = engine_api_key(engine)
    if not key:
        return {**base, "status": "UNAVAILABLE", "error": "No API key configured for this engine"}
    if breaker.is_open(engine):
        return {**base, "status": "UNAVAILABLE", "error": "Engine temporarily unavailable (circuit open)"}
    provider = PROVIDERS[cfg["provider"]]
    t0 = time.time()
    try:
        out = _with_retries(lambda: provider(cfg, key, messages, location_hint, web_search))
        breaker.record(engine, True)
    except Exception as e:  # noqa: BLE001
        breaker.record(engine, False)
        logger.error("engine %s failed: %s", engine, e)
        return {**base, "status": "ERROR", "error": f"{type(e).__name__}: {str(e)[:300]}",
                "latencyMs": int((time.time() - t0) * 1000)}
    latency = int((time.time() - t0) * 1000)
    raw_key = storage.put_json(f"answers/{engine.lower()}", {"request": messages, "response": out.get("raw")}) \
        if store_raw else None
    return {
        **base,
        "model": out.get("model") or cfg.get("model"),
        "text": out.get("text", ""),
        "citations": _dedupe_citations(out.get("citations", [])),
        "usage": {"inputTokens": out.get("inputTokens", 0), "outputTokens": out.get("outputTokens", 0),
                  "toolCalls": out.get("toolCalls", 0)},
        "costUsd": compute_cost(engine, out.get("inputTokens"), out.get("outputTokens"), out.get("toolCalls")),
        "latencyMs": latency,
        "rawResponseKey": raw_key,
        "status": "OK" if out.get("text") else "ERROR",
        **({} if out.get("text") else {"error": "Empty answer"}),
    }
