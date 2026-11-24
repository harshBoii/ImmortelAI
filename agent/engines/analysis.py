"""Answer analysis.

Mentions are found deterministically (name + alias patterns), so recalculating from stored
answers always gives the same result. Ranks come from numbered/bulleted lists in the answer.
Claims about the brand (P4) use the analysis model, but verdicts are computed in code.
"""
from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import httpx

from .llm import llm_json
from .textutil import LIST_ITEM_RE, domain_of, name_pattern, normalize_url, registrable_domain, strip_markdown

Subject = dict[str, Any]  # {name, aliases: [..], domains: [..], isSelf: bool}


def _list_items(text: str) -> list[str]:
    """Top-level list items in order (numbered, bulleted or heading-per-item)."""
    items: list[str] = []
    for line in strip_markdown(text).splitlines():
        m = LIST_ITEM_RE.match(line)
        if m and m.group(2).strip():
            items.append(m.group(2))
    return items


def find_mentions(text: str, subjects: list[Subject]) -> list[dict[str, Any]]:
    plain = strip_markdown(text or "")
    items = _list_items(text or "")
    out = []
    for s in subjects:
        pat = name_pattern([s.get("name", "")] + list(s.get("aliases") or []))
        if not pat:
            continue
        hits = list(pat.finditer(plain))
        if not hits:
            continue
        rank = None
        if len(items) >= 2:
            for i, item in enumerate(items):
                if pat.search(item):
                    rank = i + 1
                    break
        out.append({"name": s["name"], "isSelf": bool(s.get("isSelf")), "count": len(hits),
                    "firstIndex": hits[0].start(), "rank": rank})
    return out


def classify_citation_owner(url: str, subjects: list[Subject]) -> tuple[bool, str | None]:
    host = registrable_domain(domain_of(url))
    for s in subjects:
        for d in s.get("domains") or []:
            if d and registrable_domain(d) == host:
                return bool(s.get("isSelf")), (None if s.get("isSelf") else s["name"])
    return False, None


def analyze_answer(text: str, citations: list[dict[str, Any]], subjects: list[Subject]) -> dict[str, Any]:
    mentions = find_mentions(text, subjects)
    cites = []
    own_cited = False
    for c in citations or []:
        url = c.get("url") or ""
        is_own, competitor = classify_citation_owner(url, subjects)
        own_cited = own_cited or is_own
        cites.append({"url": url, "normalizedUrl": normalize_url(url), "domain": domain_of(url),
                      "title": c.get("title", ""), "position": c.get("position"), "isOwn": is_own,
                      "competitorName": competitor})
    return {
        "mentions": mentions,
        "brandMentioned": any(m["isSelf"] for m in mentions),
        "ownCited": own_cited,
        "citations": cites,
    }


# ── Claims (wrong-facts detection) ─────────────────────────────────────────
def _num(s: str) -> float | None:
    m = re.search(r"\d[\d,]*(?:\.\d+)?", s or "")
    if not m:
        return None
    try:
        return float(m.group(0).replace(",", ""))
    except ValueError:
        return None


def _same_value(a: str, b: str) -> bool:
    na, nb = _num(a), _num(b)
    if na is not None and nb is not None:
        return abs(na - nb) <= max(0.02 * max(abs(na), abs(nb)), 0.01)
    norm = lambda s: re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip()  # noqa: E731
    return norm(a) == norm(b) or (norm(b) and norm(b) in norm(a))


def verdict_for(stated: str, fact: dict[str, Any] | None, agrees: bool | None) -> str:
    if not fact:
        return "UNVERIFIABLE"
    if _same_value(stated, str(fact.get("value", ""))):
        return "MATCH"
    for old in fact.get("history") or []:
        if _same_value(stated, str(old.get("value", ""))):
            return "OUTDATED"
    if _num(stated) is not None and _num(str(fact.get("value", ""))) is not None:
        return "CONTRADICTS"
    if agrees is True:
        return "MATCH"
    if agrees is False:
        return "CONTRADICTS"
    return "UNVERIFIABLE"


def extract_claims(text: str, brand_name: str, facts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not facts or not text:
        return []
    fact_lines = "\n".join(f"- key={f['key']} | {f.get('label', f['key'])}: {f['value']}{' ' + f['unit'] if f.get('unit') else ''}"
                           for f in facts)
    data = llm_json(
        "You extract checkable factual claims an AI answer makes about a specific brand. Be literal and strict:\n"
        "- Only concrete, verifiable facts explicitly asserted about THIS brand: prices, plans, free tier, "
        "platforms, availability/regions, features or integrations it has or lacks, founding year, headquarters, "
        "ownership, customer counts.\n"
        "- NOT claims: opinions, recommendations, rankings, 'best for', comparisons of quality, or anything about "
        "other brands.\n"
        "- Silence is not a claim: if the answer simply doesn't mention something (e.g. no free plan mentioned), "
        "do not report it.\n- Never invent claims. Return at most 8.",
        f"BRAND: {brand_name}\n\nKNOWN FACT KEYS (with the brand's true values):\n{fact_lines}\n\n"
        f"ANSWER:\n{text[:6000]}\n\n"
        "Return {\"claims\": [{\"factKey\": <one of the keys above if the claim is about that fact, else null>, "
        "\"statedValue\": <the value the answer asserts, short>, \"quote\": <exact sentence from the answer>, "
        "\"agrees\": <true if consistent with the true value, false if it explicitly contradicts it, null if unclear>}]}.",
        default={"claims": []},
    ) or {"claims": []}
    by_key = {f["key"]: f for f in facts}
    out = []
    for c in (data.get("claims", []) if isinstance(data, dict) else [])[:8]:
        if not isinstance(c, dict) or not c.get("statedValue"):
            continue
        fact = by_key.get(c.get("factKey") or "")
        # Keep claims about known facts, or concrete ones (a number, price, year). Drop soft statements.
        if not fact and not re.search(r"\d", str(c["statedValue"])):
            continue
        out.append({"factKey": c.get("factKey") if fact else None, "statedValue": str(c["statedValue"])[:300],
                    "quote": str(c.get("quote", ""))[:600],
                    "verdict": verdict_for(str(c["statedValue"]), fact, c.get("agrees"))})
    return out


def _page_text(url: str) -> str:
    try:
        r = httpx.get(url, timeout=8, follow_redirects=True,
                      headers={"User-Agent": "Mozilla/5.0 (compatible; ImmortelBot/1.0; +https://immortel.ai/bot)"})
        if r.status_code >= 400:
            return ""
        html = r.text
        html = re.sub(r"(?is)<(script|style|template)[^>]*>.*?</\1>", " ", html)
        return re.sub(r"\s+", " ", re.sub(r"(?s)<[^>]+>", " ", html))
    except Exception:  # noqa: BLE001
        return ""


def find_origin(stated_value: str, citation_urls: list[str], max_pages: int = 5) -> str | None:
    """Which cited source contains the (wrong) value? Returns the first matching URL."""
    urls = [u for u in citation_urls if u][:max_pages]
    if not urls or not stated_value:
        return None
    needle_num = _num(stated_value)
    needle = re.sub(r"\s+", " ", stated_value.strip().lower())
    with ThreadPoolExecutor(max_workers=5) as ex:
        texts = list(ex.map(_page_text, urls))
    for url, txt in zip(urls, texts):
        low = txt.lower()
        if needle and needle in low:
            return url
        if needle_num is not None:
            digits = str(int(needle_num)) if needle_num.is_integer() else str(needle_num)
            if re.search(r"(?<!\d)" + re.escape(digits).replace(r"\.", r"[.,]?") + r"(?!\d)", low.replace(",", "")):
                return url
    return None
