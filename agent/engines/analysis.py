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
_MONEY_RE = re.compile(r"(?:₹|rs\.?|inr|us\$|\$|usd|€|eur|£|gbp)\s*(\d[\d,]*(?:\.\d+)?)", re.I)
_NUM_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")


_UNIT_RE = re.compile(r"(\d[\d,]*(?:\.\d+)?)\s*(crores?|cr|lakhs?|lacs?|millions?|mn|billions?|bn|thousand)\b|(\d[\d,]*(?:\.\d+)?)k\b",
                      re.IGNORECASE)
_UNIT = {"crore": 1e7, "crores": 1e7, "cr": 1e7, "lakh": 1e5, "lakhs": 1e5, "lac": 1e5, "lacs": 1e5, "million": 1e6,
         "millions": 1e6, "mn": 1e6, "billion": 1e9, "billions": 1e9, "bn": 1e9, "thousand": 1e3}


def _scale_units(s: str) -> str:
    """"1.5Cr+ businesses" → "15000000+ businesses", "5 million" → "5000000", "10k" → "10000"."""
    def repl(m: re.Match) -> str:
        num, unit = (m.group(1), m.group(2)) if m.group(1) else (m.group(3), "thousand")
        try:
            v = float(num.replace(",", "")) * _UNIT[unit.lower()]
        except (ValueError, KeyError):
            return m.group(0)
        return str(int(v)) if v.is_integer() else str(v)
    return _UNIT_RE.sub(repl, s or "")


def _nums(s: str) -> list[float]:
    """Numbers in a value, money amounts first: in "Gold 1-year plan at ₹3,399" the value is 3399, not 1.
    Indian/English units are applied: "1.5Cr+" is 15,000,000 and "5 million" is 5,000,000."""
    s = _scale_units(s)
    found = _MONEY_RE.findall(s or "") or _NUM_RE.findall(s or "")
    out = []
    for x in found:
        try:
            out.append(float(x.replace(",", "")))
        except ValueError:
            pass
    return out


def _all_nums(s: str) -> list[float]:
    """Every number in the text (for "is this amount in the quote" checks, unlike _nums which prefers money)."""
    out = []
    for x in _NUM_RE.findall(_scale_units(s)):
        try:
            out.append(float(x.replace(",", "")))
        except ValueError:
            pass
    return out


def _num(s: str) -> float | None:
    nums = _nums(s)
    return nums[0] if nums else None


def _close(x: float, y: float) -> bool:
    return abs(x - y) <= max(0.02 * max(abs(x), abs(y)), 0.01)


def _same_value(a: str, b: str) -> bool:
    na, nb = _nums(a), _nums(b)
    if na and nb:
        return any(_close(x, y) for x in na for y in nb)
    norm = lambda s: re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip()  # noqa: E731
    return norm(a) == norm(b) or (norm(b) and norm(b) in norm(a))


PLATFORM_RE = re.compile(r"\b(?:android|ios|iphone|ipad|mobile|desktop|pc|windows|macos|mac|web|online|cloud)\b", re.I)
MULTI_YEAR_RE = re.compile(r"\b(?:[2-9]|two|three|four|five)[\s-]*(?:years?|yrs?)\b", re.I)
MONTH_RE = re.compile(r"(?:/\s*mo(?:nth)?\b|per\s+month|a\s+month|\bmonthly\b|/\s*m\b|\bp\.?m\b)", re.I)
YEAR_RE = re.compile(r"(?:/\s*y(?:ea)?r\b|per\s+(?:year|annum)|a\s+year|\byearly\b|\bannual(?:ly)?\b|\b1[\s-]*year\b|\bp\.?a\b)", re.I)


def _period(s: str) -> str | None:
    if MULTI_YEAR_RE.search(s):
        return "multi"
    if MONTH_RE.search(s):  # "₹308/month when billed annually" is a monthly figure
        return "month"
    if YEAR_RE.search(s):
        return "year"
    return None


def _fact_period(fact: dict[str, Any], value: str) -> str | None:
    """Period of a fact's amount: from its value, else from its label/key ("price_month", "Price (per year)")."""
    p = _period(value)
    if p:
        return p
    hint = f"{fact.get('label', '')} {str(fact.get('key', '')).replace('_', ' ')}".lower()
    if re.search(r"\b(month|monthly)\b", hint):
        return "month"
    if re.search(r"\b(year|yearly|annual|annually)\b", hint):
        return "year"
    return None


def _compare_amounts(stated: str, value: str, context: str = "", value_period: str | None = None) -> str:
    """'match' | 'differ' | 'incomparable' for two values that both contain numbers."""
    ps, pv = _period(stated), value_period or _period(value)
    a, b = _nums(stated), _nums(value)
    if any(_close(x, y) for x in a for y in b):
        return "match"
    if ps and pv and ps != pv and "multi" not in (ps, pv):  # per month vs per year: compare yearly amounts
        ya = [x * 12 for x in a] if ps == "month" else a
        yb = [x * 12 for x in b] if pv == "month" else b
        if any(_close(x, y) for x in ya for y in yb):
            return "match"
    # A different amount only counts as wrong when it's about the same thing:
    if "multi" in (ps, pv) and ps != pv:
        return "incomparable"  # a 3-year plan price vs a yearly price
    if (ps is None) != (pv is None):
        return "incomparable"  # one side's period is unknown ("₹366/month" vs "₹4399")
    # Platform named in the claim or its sentence ("the desktop Gold plan at ₹3,399") but not in the fact.
    if {m.lower() for m in PLATFORM_RE.findall(f"{stated} {context}")} - {m.lower() for m in PLATFORM_RE.findall(value)}:
        return "incomparable"  # "Android Silver ₹699" vs a price that isn't for Android
    return "differ"


def verdict_for(stated: str, fact: dict[str, Any] | None, agrees: bool | None, context: str = "") -> str:
    if not fact:
        return "UNVERIFIABLE"
    value = str(fact.get("value", ""))
    ns, nf = _nums(stated), _nums(value)
    if ns and nf:
        period = _fact_period(fact, value)
        cmp = _compare_amounts(stated, value, context, period)
        if cmp == "match":
            return "MATCH"
        for old in fact.get("history") or []:
            ov = str(old.get("value", ""))
            if _nums(ov) and _compare_amounts(stated, ov, context, _fact_period(fact, ov)) == "match":
                return "OUTDATED"
        return "UNVERIFIABLE" if cmp == "incomparable" else "CONTRADICTS"
    if nf and not ns:
        return "UNVERIFIABLE"  # a statement without an amount can't contradict a price
    if _same_value(stated, value):
        return "MATCH"
    for old in fact.get("history") or []:
        if _same_value(stated, str(old.get("value", ""))):
            return "OUTDATED"
    if ns and not nf:
        return "UNVERIFIABLE"  # a detail the fact doesn't state (e.g. "15-day trial" vs "Free trial")
    if agrees is True:
        return "MATCH"
    # A text fact is only contradicted by a negation ("no free plan", "doesn't offer…"), not by a model's
    # reading of different wording ("a free Android app" vs "Lifetime free plan").
    # "…does not list a free tier, but its own app says it has a free version" is a mixed report, not a contradiction.
    # "Some review sites say there is no free version" relays others' claims (often to dispute them).
    if agrees is False and NEGATION_RE.search(stated) and not CONTRAST_RE.search(context or "") \
            and not ATTRIBUTION_RE.search(f"{stated} {context}"):
        return "CONTRADICTS"
    return "UNVERIFIABLE"


CONTRAST_RE = re.compile(r"\b(but|however|although|though|whereas|yet)\b", re.IGNORECASE)
ATTRIBUTION_RE = re.compile(
    r"\b(?:some|one|other|another|a few|several|certain|many|third-party)\s+(?:\w+\s+)?(?:sources?|sites?|reviews?|reviewers?|"
    r"listings?|pages?|articles?|blogs?|users?)\b|\b(?:reportedly|according to|sources disagree|conflicting)\b", re.IGNORECASE)


NEGATION_RE = re.compile(r"\b(no|not|never|none|without|lacks?|isn'?t|doesn'?t|does not|don'?t|do not|cannot|can'?t|"
                         r"discontinued|unavailable|only paid)\b", re.IGNORECASE)
NON_CLAIM_RE = re.compile(r"(not (explicitly )?(mentioned|stated|specified|available in the answer|found)|none (mentioned|stated)|"
                          r"^\s*(n/?a|unknown|unclear|none)\s*$|no .{0,40}\b(mentioned|stated|found)\b|^\s*no claim\b|"
                          r"\b(didn'?t|did not|couldn'?t|could not) find\b|\b(could not|couldn'?t|cannot|can'?t)( be)? verif|\b(less|not) clear(ly)?\b)", re.IGNORECASE)
_STOP = {"the", "and", "for", "with", "its", "has", "have", "are", "was", "from", "that", "this", "per", "plan", "plans"}


def _norm_text(t: str) -> str:
    t = strip_markdown(t or "").lower().replace("’", "'").replace("“", '"').replace("”", '"').replace("–", "-").replace("—", "-")
    t = re.sub(r"[^a-z0-9₹$.%'+ ]+", " ", re.sub(r"\s+", " ", t))
    t = re.sub(r"(?<!\d)\.|\.(?!\d)", " ", t)  # keep "1.5", drop sentence full stops
    return re.sub(r"\s+", " ", t).strip()


def quote_in_answer(quote: str, text: str) -> bool:
    """The quote must come from the answer (the model sometimes cites our own fact list or invents a sentence)."""
    q, t = _norm_text(quote), _norm_text(text)
    if len(q) < 8:
        return False
    if q in t:
        return True
    words = [w for w in q.split() if len(w) > 2]
    tw = set(t.split())
    return bool(words) and sum(w in tw for w in words) / len(words) >= 0.9


def value_in_quote(stated: str, quote: str) -> bool:
    """The claimed value must be what the quote says: its amounts are in the quote, and most of its words are."""
    q_nums = _all_nums(quote)
    for n in _nums(stated):
        if not any(abs(n - x) <= 0.01 for x in q_nums):
            return False
    qw = set(_norm_text(quote).split())
    words = [w for w in _norm_text(stated).split() if len(w) > 2 and w not in _STOP and not re.fullmatch(r"[\d.,₹$%+-]+", w)]
    if not words:
        return True
    stem = lambda w: w[:-1] if len(w) > 3 and w.endswith("s") else w  # noqa: E731
    qs = {stem(w) for w in qw}
    return sum(stem(w) in qs for w in words) / len(words) >= 0.5


def _blocks(text: str) -> list[str]:
    """Paragraphs and list items of an answer."""
    return [b for b in re.split(r"\n\s*\n|\n(?=\s*(?:[-*•]|\d{1,2}[.)]|#{1,4})\s)", text or "") if b.strip()]


def about_brand(quote: str, text: str, names: list[str]) -> bool:
    """Is the claim about this brand? The paragraph/list item holding the quote (or the heading right above it)
    must name the brand — answers compare several brands, and their facts must not be filed under ours."""
    pat = name_pattern([n for n in names if n])
    if pat is None:
        return True
    if pat.search(quote or ""):
        return True
    norm = lambda x: re.sub(r"\s+", " ", x or "").strip().lower()  # noqa: E731
    nq = norm(quote)[:120]
    if not nq:
        return False
    blocks = _blocks(text)
    for i, block in enumerate(blocks):
        if nq in norm(block):
            prev = blocks[i - 1] if i > 0 else ""
            heading = prev if len(prev) < 100 else ""
            return bool(pat.search(block) or pat.search(heading))
    return False


def extract_claims(text: str, brand_name: str, facts: list[dict[str, Any]], aliases: list[str] | None = None,
                   competitors: list[str] | None = None) -> list[dict[str, Any]]:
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
        if NON_CLAIM_RE.search(str(c["statedValue"])):  # "not mentioned" is silence, not a claim
            continue
        quote, stated = str(c.get("quote") or ""), str(c["statedValue"])
        if not about_brand(quote, text, [brand_name, *(aliases or [])]):
            continue
        if not quote_in_answer(quote, text) or not value_in_quote(stated, quote):
            continue  # invented quote, or a value the quote doesn't say (e.g. the fact itself copied back)
        own_pat, rival_pat = name_pattern([brand_name, *(aliases or [])]), name_pattern(competitors or [])
        if rival_pat and rival_pat.search(stated):
            continue  # names a competitor: its prices/facts get mixed in ("myBillBook Plus ₹403/month; Vyapar …")
        fact = by_key.get(c.get("factKey") or "")
        if fact and str(fact["key"]).startswith("plan_"):
            plan = str(fact["key"])[5:].replace("_", " ").replace("-", " ")
            if plan and plan not in _norm_text(quote):
                fact = None  # "premium plans ₹3,420" isn't a claim about the Gold plan
        # Keep claims about known facts, or concrete ones (a number, price, year). Drop soft statements.
        if not fact and not re.search(r"\d", str(c["statedValue"])):
            continue
        out.append({"factKey": fact["key"] if fact else None, "statedValue": str(c["statedValue"])[:300],
                    "quote": str(c.get("quote", ""))[:600],
                    "verdict": verdict_for(stated, fact, c.get("agrees"), context=quote)})
    # A text fact the same answer also states correctly ("one source says no free tier, but its own app has a
    # free version") isn't flagged: the answer as a whole is right. Amounts stay flagged — repeating an old price
    # next to the right one still misleads.
    right = {c["factKey"] for c in out if c["verdict"] == "MATCH"}
    for c in out:
        f = by_key.get(c["factKey"] or "")
        if c["verdict"] == "CONTRADICTS" and c["factKey"] in right and f and not _nums(str(f.get("value", ""))):
            c["verdict"] = "UNVERIFIABLE"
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
