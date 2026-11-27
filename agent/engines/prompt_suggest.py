"""Suggested prompts for AI Visibility: questions real buyers ask AI engines in this brand's category.

Suggestions only — the owner picks which ones to track. Built from the company profile (category, offerings,
audiences, location) and the competitors the owner added.
"""
from __future__ import annotations

import re
from typing import Any

from .llm import llm_json

SETS = ("Category", "Comparison", "Brand", "Local", "Competitor")

SYSTEM = (
    "You write the questions real buyers type into ChatGPT, Perplexity, Gemini or Claude while choosing a product. "
    "Write them the way a person would ask: specific needs, budget, business type, location, platform. Rules:\n"
    "- Category (about half): no brand names; the buyer doesn't know which product yet "
    "(e.g. 'best GST billing app for a small kirana store').\n"
    "- Comparison: the brand vs a named competitor, or 'X vs Y for <use case>'.\n"
    "- Competitor: alternatives to a named competitor (the brand may or may not appear in answers).\n"
    "- Brand: questions about the brand itself (pricing, free plan, offline use, reviews, a feature).\n"
    "- Local: only if location matters for the purchase.\n"
    "- No duplicates or near-duplicates, no questions the brand could not plausibly be an answer to.\n"
    "- footer=true for up to 3 Brand/Comparison questions a visitor on the brand's own website would want "
    "answered (they are shown in the site's Ask AI footer)."
)


def _norm(q: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", q.lower()).strip()


def suggest_prompts(profile: dict[str, Any], competitors: list[str], existing: list[str], count: int = 15) -> list[dict[str, Any]]:
    brand = str(profile.get("brandName") or "").strip()
    lines = [
        f"BRAND: {brand}",
        f"ONE-LINER: {profile.get('oneLiner') or ''}",
        f"CATEGORY: {profile.get('category') or ''} · INDUSTRY: {profile.get('industry') or ''}",
        f"OFFERINGS: {', '.join(profile.get('offerings') or [])}",
        f"AUDIENCES: {', '.join(profile.get('audiences') or [])}",
        f"LOCATION: {', '.join(x for x in [profile.get('city'), profile.get('country')] if x)}",
        f"COMPETITORS: {', '.join(competitors) or '(none added)'}",
        f"ALREADY TRACKED (do not repeat): {'; '.join(existing[:60]) or '(none)'}",
    ]
    data = llm_json(
        SYSTEM,
        "\n".join(lines) + f"\n\nReturn {{\"prompts\": [{{\"query\": str, \"set\": one of {list(SETS)}, "
        f"\"reason\": <why buyers ask this, short>, \"footer\": bool}}]}} with {count} prompts.",
        default={"prompts": []},
    ) or {"prompts": []}
    seen = {_norm(q) for q in existing}
    out: list[dict[str, Any]] = []
    footers = 0
    for p in (data.get("prompts", []) if isinstance(data, dict) else []):
        if not isinstance(p, dict):
            continue
        q = re.sub(r"\s+", " ", str(p.get("query") or "")).strip()
        if not (8 <= len(q) <= 200) or _norm(q) in seen:
            continue
        seen.add(_norm(q))
        s = str(p.get("set") or "Category").strip().title()
        footer = bool(p.get("footer")) and footers < 3 and s in ("Brand", "Comparison")
        footers += int(footer)
        out.append({"query": q, "set": s if s in SETS else "Category", "reason": str(p.get("reason") or "")[:200], "footer": footer})
        if len(out) >= count:
            break
    return out
