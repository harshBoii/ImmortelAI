"""Source classification and presence checks for the source map and pitch list."""
from __future__ import annotations

import hashlib
import re
from concurrent.futures import ThreadPoolExecutor
from typing import Any
from urllib.parse import urlsplit

import httpx
from protego import Protego

from .llm import llm_json
from .textutil import domain_of, name_pattern, registrable_domain

KINDS = ["REVIEW", "FORUM", "VIDEO", "REFERENCE", "EDITORIAL", "DIRECTORY", "SOCIAL", "GOVERNMENT",
         "MARKETPLACE", "BLOG", "LISTICLE", "COMPARISON", "VENDOR", "OTHER"]
# Bump when the classifier's kinds change, so the app re-classifies domains labelled by an older version.
LLM_CLASSIFIER = "llm2"

DOMAIN_KINDS: dict[str, str] = {
    # review sites (global + India)
    "g2.com": "REVIEW", "capterra.com": "REVIEW", "capterra.in": "REVIEW", "trustpilot.com": "REVIEW",
    "getapp.com": "REVIEW", "softwareadvice.com": "REVIEW", "trustradius.com": "REVIEW", "gartner.com": "REVIEW",
    "softwaresuggest.com": "REVIEW", "techjockey.com": "REVIEW", "saasworthy.com": "REVIEW",
    "mouthshut.com": "REVIEW", "selecthub.com": "REVIEW", "featuredcustomers.com": "REVIEW",
    # forums / UGC
    "reddit.com": "FORUM", "quora.com": "FORUM", "stackexchange.com": "FORUM", "stackoverflow.com": "FORUM",
    "news.ycombinator.com": "FORUM", "indiehackers.com": "FORUM",
    # video
    "youtube.com": "VIDEO", "youtu.be": "VIDEO", "vimeo.com": "VIDEO",
    # reference
    "wikipedia.org": "REFERENCE", "investopedia.com": "REFERENCE", "cleartax.in": "REFERENCE",
    # editorial / news (India-first)
    "economictimes.indiatimes.com": "EDITORIAL", "indiatimes.com": "EDITORIAL", "livemint.com": "EDITORIAL",
    "moneycontrol.com": "EDITORIAL", "yourstory.com": "EDITORIAL", "inc42.com": "EDITORIAL",
    "business-standard.com": "EDITORIAL", "thehindubusinessline.com": "EDITORIAL", "entrackr.com": "EDITORIAL",
    "financialexpress.com": "EDITORIAL", "ndtv.com": "EDITORIAL", "forbes.com": "EDITORIAL",
    "techcrunch.com": "EDITORIAL", "theverge.com": "EDITORIAL", "zdnet.com": "EDITORIAL", "pcmag.com": "EDITORIAL",
    "techradar.com": "EDITORIAL", "businessinsider.com": "EDITORIAL", "the-ken.com": "EDITORIAL",
    # directories
    "justdial.com": "DIRECTORY", "indiamart.com": "DIRECTORY", "tracxn.com": "DIRECTORY", "crunchbase.com": "DIRECTORY",
    "clutch.co": "DIRECTORY", "producthunt.com": "DIRECTORY", "alternativeto.net": "DIRECTORY",
    "goodfirms.co": "DIRECTORY", "sulekha.com": "DIRECTORY", "glassdoor.com": "DIRECTORY", "ambitionbox.com": "DIRECTORY",
    # social / blogs
    "linkedin.com": "SOCIAL", "x.com": "SOCIAL", "twitter.com": "SOCIAL", "facebook.com": "SOCIAL",
    "instagram.com": "SOCIAL", "medium.com": "BLOG", "substack.com": "BLOG", "wordpress.com": "BLOG",
    "blogspot.com": "BLOG",
    # marketplaces / app stores
    "amazon.in": "MARKETPLACE", "amazon.com": "MARKETPLACE", "flipkart.com": "MARKETPLACE",
    "play.google.com": "MARKETPLACE", "apps.apple.com": "MARKETPLACE", "apps.shopify.com": "MARKETPLACE",
}


def classify_by_domain(url: str) -> str | None:
    """Kind from the curated domain list (reliable)."""
    host = domain_of(url)
    if not host:
        return None
    if host.endswith(".gov") or host.endswith(".gov.in") or host.endswith(".nic.in") or ".gov." in host:
        return "GOVERNMENT"
    for d, kind in DOMAIN_KINDS.items():
        if host == d or host.endswith("." + d):
            return kind
    return None


def classify_by_rules(url: str) -> str | None:
    """Curated domains first, then URL-path guesses (a vendor's /blog/best-… page also looks like a listicle)."""
    host = domain_of(url)
    if not host:
        return None
    by_domain = classify_by_domain(url)
    if by_domain:
        return by_domain
    path = (urlsplit(url).path or "").lower()
    if re.search(r"(^|/)(best|top)[-_]\d*|/top-?\d+|alternatives?([-/]|$)|-alternatives", path):
        return "LISTICLE"
    if re.search(r"-vs-|/vs/|[-/]versus[-/]|compare|comparison", path):
        return "COMPARISON"
    if host.startswith("blog.") or "/blog/" in path:
        return "BLOG"
    if host.startswith("community.") or host.startswith("forum.") or "/forum" in path:
        return "FORUM"
    return None


def classify(items: list[dict[str, str]]) -> list[dict[str, str]]:
    """items: [{url, title}] → [{url, domain, kind, classifiedBy}] (rules first, LLM fallback for the rest)."""
    out: list[dict[str, str]] = []
    unknown: list[dict[str, str]] = []
    for it in items:
        url = it.get("url", "")
        kind = classify_by_rules(url)
        # "domain" = curated list (reliable); "path" = a guess from the URL; LLM results are labelled LLM_CLASSIFIER.
        how = "domain" if classify_by_domain(url) else "path"
        row = {"url": url, "domain": registrable_domain(domain_of(url)),
               "kind": kind or "OTHER", "classifiedBy": how if kind else "pending"}
        out.append(row)
        if not kind:
            unknown.append({"url": it.get("url", ""), "title": it.get("title", "")})
    if unknown:
        data = llm_json(
            "Classify web sources that AI answer engines cite. Kinds: " + ", ".join(KINDS) + ". "
            "LISTICLE = 'best/top N' articles; COMPARISON = 'X vs Y'; EDITORIAL = news/magazines; "
            "BLOG = independent or personal blogs; DIRECTORY = business listings; "
            "VENDOR = a company's own site selling its product or service (product, pricing, feature, landing or signup "
            "pages, and its own blog posts promoting that product) — you cannot get 'listed' there; OTHER if unsure.",
            "Sources:\n" + "\n".join(f"{i}. {u['url']} | {u['title']}" for i, u in enumerate(unknown[:60])) +
            "\nReturn {\"kinds\": [<kind for each source, same order>]}",
            default={"kinds": []},
        ) or {}
        kinds = data.get("kinds", []) if isinstance(data, dict) else []
        idx = 0
        for row in out:
            if row["classifiedBy"] == "pending":
                k = kinds[idx] if idx < len(kinds) and kinds[idx] in KINDS else "OTHER"
                row["kind"], row["classifiedBy"] = k, LLM_CLASSIFIER
                idx += 1
    return out


UA = "Mozilla/5.0 (compatible; ImmortelBot/1.0; +https://immortel.ai/bot)"
_robots_cache: dict[str, Protego | None] = {}


def _allowed(url: str) -> bool:
    parts = urlsplit(url)
    root = f"{parts.scheme}://{parts.netloc}"
    if root not in _robots_cache:
        try:
            r = httpx.get(root + "/robots.txt", timeout=6, headers={"User-Agent": UA})
            _robots_cache[root] = Protego.parse(r.text) if r.status_code == 200 else None
        except Exception:  # noqa: BLE001
            _robots_cache[root] = None
    rp = _robots_cache[root]
    return True if rp is None else rp.can_fetch(url, "ImmortelBot")


def presence(url: str, brand_names: list[str], competitors: dict[str, list[str]], values: list[str] | None = None) -> dict[str, Any]:
    if not _allowed(url):
        return {"url": url, "ok": False, "reason": "robots"}
    try:
        r = httpx.get(url, timeout=12, follow_redirects=True, headers={"User-Agent": UA})
    except Exception as e:  # noqa: BLE001
        return {"url": url, "ok": False, "reason": type(e).__name__}
    if r.status_code >= 400:
        return {"url": url, "ok": False, "reason": f"HTTP {r.status_code}"}
    html = r.text
    title_m = re.search(r"<title[^>]*>(.*?)</title>", html, re.I | re.S)
    text = re.sub(r"(?is)<(script|style|template)[^>]*>.*?</\1>", " ", html)
    text = re.sub(r"\s+", " ", re.sub(r"(?s)<[^>]+>", " ", text))
    bp = name_pattern(brand_names)
    brand_present = bool(bp and bp.search(text))
    comp_present = [name for name, aliases in competitors.items()
                    if (p := name_pattern([name] + list(aliases or []))) and p.search(text)]
    found_values = [v for v in (values or []) if v and v.lower() in text.lower()]
    return {"url": url, "ok": True, "title": (title_m.group(1).strip()[:200] if title_m else ""),
            "brandPresent": brand_present, "competitorsPresent": comp_present, "valuesFound": found_values,
            "snapshotHash": hashlib.sha256(text.encode("utf-8", "ignore")).hexdigest()[:32]}


def presence_many(items: list[str], brand_names: list[str], competitors: dict[str, list[str]],
                  values: list[str] | None = None) -> list[dict[str, Any]]:
    with ThreadPoolExecutor(max_workers=6) as ex:
        return list(ex.map(lambda u: presence(u, brand_names, competitors, values), items))
