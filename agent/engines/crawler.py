"""AI-crawler readability audit.

For each page: robots.txt verdict per AI bot token, a fetch with each bot's user agent (status,
blocks, CDN challenges), raw-HTML text (what non-JS bots read) vs. headless-Chromium rendered text,
key brand facts present without JavaScript, JSON-LD types, meta robots, llms.txt.

Results are *simulated* from Immortel's servers; a CDN that verifies bots by IP may treat the real
bot differently. The UI always says so.
"""
from __future__ import annotations

import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any
from urllib.parse import urljoin, urlsplit

import httpx
from lxml import html as lxml_html
from protego import Protego

from .textutil import domain_of, normalize_url

logger = logging.getLogger("engines.crawler")

# Robots tokens checked in robots.txt (tokens without a fetcher are robots-only).
ROBOTS_TOKENS = ["GPTBot", "OAI-SearchBot", "ChatGPT-User", "ClaudeBot", "Claude-SearchBot", "Claude-User",
                 "PerplexityBot", "Perplexity-User", "Google-Extended", "Applebot-Extended", "CCBot"]

FETCH_BOTS: dict[str, str] = {
    "GPTBot": "Mozilla/5.0 AppleWebKit/537.36 (KHTML, like Gecko; compatible; GPTBot/1.2; +https://openai.com/gptbot)",
    "OAI-SearchBot": "Mozilla/5.0 AppleWebKit/537.36 (KHTML, like Gecko; compatible; OAI-SearchBot/1.0; +https://openai.com/searchbot)",
    "ChatGPT-User": "Mozilla/5.0 AppleWebKit/537.36 (KHTML, like Gecko; compatible; ChatGPT-User/1.0; +https://openai.com/bot)",
    "ClaudeBot": "Mozilla/5.0 AppleWebKit/537.36 (KHTML, like Gecko; compatible; ClaudeBot/1.0; +claudebot@anthropic.com)",
    "PerplexityBot": "Mozilla/5.0 AppleWebKit/537.36 (KHTML, like Gecko; compatible; PerplexityBot/1.0; +https://perplexity.ai/perplexitybot)",
}
BROWSER_UA = ("Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0) AppleWebKit/537.36 (KHTML, like Gecko) "
              "Chrome/130.0 Safari/537.36")

CHALLENGE_MARKERS = re.compile(
    r"(cf-chl|challenge-platform|just a moment\.\.\.|captcha|datadome|px-captcha|"
    r"request unsuccessful\. incapsula|verify you are human)", re.IGNORECASE)
BLOCK_PAGE_MARKERS = re.compile(r"(access denied|attention required|you have been blocked|forbidden)", re.IGNORECASE)
# The site (or its CDN) is throttling *us* — says nothing about how it treats the real bots.
RATE_LIMIT_MARKERS = re.compile(r"(error 1015|you are being rate limited|too many requests)", re.IGNORECASE)
POLITE_DELAY_S = 0.8  # between requests per worker; real sites (e.g. Cloudflare) rate-limit bursts
SECONDARY_BOT_PAGES = 3  # GPTBot reads every page; other bots only need a few pages to reveal UA-based blocks
# Endpoints and archives that aren't content pages (and are often firewalled for everyone).
JUNK_PATH = re.compile(r"(xmlrpc\.php|/wp-(admin|login|json|includes|content)|/feed/?$|/rss|/tag/|/author/|/cdn-cgi/|"
                       r"\.php$|/page/\d+|/amp/?$|/print/?$|/(login|log-in|signin|sign-in|register|signup|sign-up|logout|"
                       r"password|forgot-password|account|cart|checkout)(/|$))", re.IGNORECASE)
PRIORITY_WORDS = ("pricing", "price", "plans", "product", "features", "faq", "about", "compare", "-vs-", "/vs",
                  "alternative", "solutions", "contact")


# ── Text extraction ───────────────────────────────────────────────────────
def visible_text(html: str) -> str:
    """Text a non-JS reader sees: drop script/style/template, keep noscript."""
    if not html:
        return ""
    try:
        doc = lxml_html.fromstring(html)
    except Exception:  # noqa: BLE001
        return re.sub(r"\s+", " ", re.sub(r"(?s)<[^>]+>", " ", html)).strip()
    for bad in doc.xpath("//script|//style|//template|//svg"):
        bad.getparent().remove(bad) if bad.getparent() is not None else None
    text = doc.text_content() if doc is not None else ""
    return re.sub(r"\s+", " ", text).strip()


def _lines(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+|\s{2,}", text)
    return [p.strip() for p in parts if len(p.strip()) >= 25]


def missing_sections(raw: str, rendered: str, limit: int = 5) -> list[str]:
    raw_low = raw.lower()
    out = []
    for line in _lines(rendered):
        probe = line.lower()[:60]
        if probe and probe not in raw_low:
            out.append(line[:160])
        if len(out) >= limit:
            break
    return out


def facts_present(raw: str, facts: list[str]) -> tuple[list[str], list[str]]:
    low = raw.lower()
    digits_only = re.sub(r"[^\d]", "", raw)
    present, missing = [], []
    for f in facts:
        f = (f or "").strip()
        if not f:
            continue
        hit = f.lower() in low
        if not hit:
            d = re.sub(r"[^\d]", "", f)
            hit = len(d) >= 3 and d in digits_only
        (present if hit else missing).append(f)
    return present, missing


def jsonld_types(html: str, url: str) -> list[str]:
    try:
        import extruct
        data = extruct.extract(html, base_url=url, syntaxes=["json-ld"], uniform=True)
    except Exception:  # noqa: BLE001
        return []
    types: list[str] = []

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            t = node.get("@type")
            if isinstance(t, str):
                types.append(t)
            elif isinstance(t, list):
                types.extend(str(x) for x in t)
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)
    walk(data.get("json-ld", []))
    return sorted(set(types))


def meta_robots(html: str, headers: dict[str, str]) -> list[str]:
    out = []
    xr = headers.get("x-robots-tag", "")
    if xr:
        out.append(f"X-Robots-Tag: {xr}")
    for m in re.finditer(r'<meta[^>]+name=["\'](robots|gptbot|claudebot|perplexitybot)["\'][^>]*content=["\']([^"\']+)',
                         html or "", re.IGNORECASE):
        out.append(f"meta {m.group(1)}: {m.group(2)}")
    return out


# ── robots.txt ────────────────────────────────────────────────────────────
def robots_rule_line(robots_txt: str, token: str, path: str) -> tuple[int, str] | None:
    """Most specific Allow/Disallow line that applies to `token` for `path` (for display)."""
    groups: list[tuple[list[str], list[tuple[int, str, str]]]] = []
    agents: list[str] = []
    rules: list[tuple[int, str, str]] = []
    last_was_agent = False
    for i, raw in enumerate(robots_txt.splitlines(), start=1):
        line = raw.split("#", 1)[0].strip()
        if not line or ":" not in line:
            continue
        k, v = (x.strip() for x in line.split(":", 1))
        k = k.lower()
        if k == "user-agent":
            if not last_was_agent and (agents or rules):
                groups.append((agents, rules))
                agents, rules = [], []
            agents.append(v.lower())
            last_was_agent = True
        elif k in ("allow", "disallow"):
            rules.append((i, k, v))
            last_was_agent = False
    if agents or rules:
        groups.append((agents, rules))
    specific = [g for g in groups if token.lower() in g[0]]
    chosen = specific or [g for g in groups if "*" in g[0]]
    best: tuple[int, str, str] | None = None
    for _, rs in chosen:
        for (ln, kind, pattern) in rs:
            if kind == "disallow" and pattern == "":
                continue
            regex = "^" + re.escape(pattern).replace(r"\*", ".*").replace(r"\$", "$")
            if re.match(regex, path) and (best is None or len(pattern) > len(best[2])):
                best = (ln, kind, pattern)
    if not best:
        return None
    return best[0], f"{best[1].capitalize()}: {best[2]}"


# ── Fetching ──────────────────────────────────────────────────────────────
def _get(client: httpx.Client, url: str, ua: str) -> dict[str, Any]:
    t0 = time.time()
    try:
        r = client.get(url, headers={"User-Agent": ua, "Accept": "text/html,*/*"}, follow_redirects=True)
        body = r.text if "html" in r.headers.get("content-type", "") or r.text[:200].lstrip().startswith("<") else ""
        return {"status": r.status_code, "html": body, "headers": {k.lower(): v for k, v in r.headers.items()},
                "finalUrl": str(r.url), "ms": int((time.time() - t0) * 1000), "bytes": len(r.content),
                "redirects": len(r.history)}
    except Exception as e:  # noqa: BLE001
        return {"status": None, "html": "", "headers": {}, "finalUrl": url, "ms": int((time.time() - t0) * 1000),
                "bytes": 0, "redirects": 0, "error": f"{type(e).__name__}: {e}"[:200]}


def discover_pages(client: httpx.Client, base: str, priority: list[str], max_pages: int) -> list[str]:
    host = domain_of(base)
    found: list[str] = [base]
    seen = {normalize_url(base)}

    def add(u: str) -> None:
        if not u or not re.match(r"https?://", u, re.I):  # skip javascript:, mailto:, tel:, data: links
            return
        nu = normalize_url(u)
        if not nu or domain_of(nu) != host or nu in seen:
            return
        if re.search(r"\.(pdf|jpg|jpeg|png|gif|svg|webp|zip|mp4|css|js)$", urlsplit(nu).path, re.I):
            return
        if JUNK_PATH.search(urlsplit(nu).path) or urlsplit(nu).query:
            return  # junk paths, and query URLs (?p=123 short links, filters) aren't distinct content pages
        seen.add(nu)
        found.append(nu)

    for u in priority:
        add(u)
    home = _get(client, base, BROWSER_UA)
    links: list[str] = []
    if home.get("html"):
        for m in re.finditer(r'href=["\']([^"\'#]+)', home["html"]):
            links.append(urljoin(home["finalUrl"], m.group(1)))
    sm = _get(client, urljoin(base, "/sitemap.xml"), BROWSER_UA)
    locs = re.findall(r"<loc>\s*([^<\s]+)\s*</loc>", sm.get("html") or "", re.I) if sm.get("status") == 200 else []
    if not locs and sm.get("status") == 200:
        locs = re.findall(r"<loc>\s*([^<\s]+)\s*</loc>", httpx.get(urljoin(base, "/sitemap.xml"), timeout=10).text, re.I)
    if locs and any(l.endswith(".xml") for l in locs[:3]):
        sub = _get(client, locs[0], BROWSER_UA)
        locs = re.findall(r"<loc>\s*([^<\s]+)\s*</loc>", sub.get("html") or "", re.I) or locs
    candidates = links + locs
    candidates.sort(key=lambda u: (0 if any(w in u.lower() for w in PRIORITY_WORDS) else 1, len(u)))
    for u in candidates:
        if len(found) >= max_pages:
            break
        add(u)
    return found[:max_pages]


def render(urls: list[str]) -> dict[str, str]:
    """Rendered HTML per URL via headless Chromium. Empty dict if Playwright is unavailable."""
    out: dict[str, str] = {}
    try:
        from playwright.sync_api import sync_playwright
    except Exception:  # noqa: BLE001
        return out
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            ctx = browser.new_context(user_agent=BROWSER_UA)
            # Text is all we need: skip images, fonts, media and CSS (each page would otherwise pull dozens of assets).
            ctx.route("**/*", lambda r: r.abort() if r.request.resource_type in ("image", "font", "media", "stylesheet") else r.continue_())
            for u in urls:
                page = ctx.new_page()
                try:
                    page.goto(u, wait_until="networkidle", timeout=25000)
                except Exception:  # noqa: BLE001
                    try:
                        page.wait_for_timeout(1500)
                    except Exception:  # noqa: BLE001
                        pass
                try:
                    out[u] = page.content()
                except Exception:  # noqa: BLE001
                    out[u] = ""
                page.close()
            browser.close()
    except Exception as e:  # noqa: BLE001
        logger.warning("render failed: %s", e)
    return out


# ── Audit ─────────────────────────────────────────────────────────────────
def audit(domain: str, *, urls: list[str] | None = None, max_pages: int = 25, facts: list[str] | None = None,
          bots: list[str] | None = None) -> dict[str, Any]:
    base = domain if domain.startswith("http") else f"https://{domain}"
    base = base.rstrip("/") + "/"
    facts = facts or []
    fetch_bots = [b for b in (bots or list(FETCH_BOTS)) if b in FETCH_BOTS]
    with httpx.Client(timeout=20, http2=False) as client:
        pages = discover_pages(client, base, urls or [], max_pages)
        robots = _get(client, urljoin(base, "/robots.txt"), BROWSER_UA)
        robots_status = robots.get("status")
        robots_txt = robots["html"] if robots_status == 200 else ""
        if robots.get("status") == 200 and not robots_txt:
            try:
                robots_txt = client.get(urljoin(base, "/robots.txt"), headers={"User-Agent": BROWSER_UA}).text
            except Exception:  # noqa: BLE001
                robots_txt = ""
        rp = Protego.parse(robots_txt) if robots_txt else None
        llms = _get(client, urljoin(base, "/llms.txt"), BROWSER_UA)
        llms_status = llms.get("status")
        has_llms = llms_status == 200 and bool((llms.get("html") or "").strip() or llms.get("bytes"))

        throttled = {"hit": False}

        def fetch(ub: tuple[str, str]) -> tuple[tuple[str, str], dict[str, Any]]:
            if throttled["hit"]:  # stop hammering a site that is already rate-limiting us
                return ub, {"status": None, "html": "", "headers": {}, "skipped": "rate_limited", "ms": 0, "bytes": 0}
            res = _get(client, ub[0], FETCH_BOTS[ub[1]])
            if _is_rate_limited(res):
                throttled["hit"] = True
            time.sleep(POLITE_DELAY_S)
            return ub, res

        primary = "GPTBot" if "GPTBot" in fetch_bots else (fetch_bots[0] if fetch_bots else "")
        jobs = [(u, b) for i, u in enumerate(pages) for b in fetch_bots if b == primary or i < SECONDARY_BOT_PAGES]
        with ThreadPoolExecutor(max_workers=2) as ex:
            fetched = list(ex.map(fetch, jobs))
    rendered = render(pages)

    results: list[dict[str, Any]] = []
    robots_by_token: dict[str, dict[str, Any]] = {}
    for token in ROBOTS_TOKENS:
        allowed_home = rp.can_fetch(base, token) if rp else True
        rule = robots_rule_line(robots_txt, token, "/") if robots_txt else None
        robots_by_token[token] = {"allowedHome": allowed_home, "rule": rule[1] if rule else None,
                                  "line": rule[0] if rule else None}

    rendered_text_cache = {u: visible_text(rendered.get(u, "")) for u in pages}
    # Our browser render was served a block/rate-limit page: we couldn't render it — that says nothing about
    # the page or the bots, so don't compare against it.
    render_blocked = {u for u, t in rendered_text_cache.items()
                      if 0 < len(t) < 3000 and (BLOCK_PAGE_MARKERS.search(t) or CHALLENGE_MARKERS.search(t) or RATE_LIMIT_MARKERS.search(t))}
    for u in render_blocked:
        rendered_text_cache[u] = ""
    for (url, bot), res in fetched:
        path = urlsplit(url).path or "/"
        allowed = rp.can_fetch(url, bot) if rp else True
        rule = robots_rule_line(robots_txt, bot, path) if robots_txt else None
        html = res.get("html") or ""
        raw_text = visible_text(html)
        rendered_text = rendered_text_cache.get(url) or ""
        rendered_len = max(len(rendered_text), 1)
        ratio = round(min(len(raw_text) / rendered_len, 1.0), 3) if rendered_text else (1.0 if raw_text else 0.0)
        present, missing = facts_present(raw_text, facts)
        r_present, _ = facts_present(rendered_text, facts) if rendered_text else ([], [])
        needs_js = [f for f in missing if f in r_present]
        status = res.get("status")
        if res.get("skipped") == "rate_limited" or _is_rate_limited(res):
            results.append({
                "url": url, "bot": bot, "robotsAllowed": allowed, "robotsRule": rule[1] if rule else None,
                "robotsLine": rule[0] if rule else None, "httpStatus": status, "blockedBy": None,
                "rawChars": 0, "renderedChars": len(rendered_text), "readableRatio": 0.0, "missingFacts": [],
                "factsPresent": [], "jsonLdTypes": [], "metaRobots": [], "latencyMs": res.get("ms"),
                "bytes": res.get("bytes"), "verdict": "UNKNOWN",
                "issues": [{"code": "RATE_LIMITED", "detail": "Not checked: the site was rate-limiting our checker"
                            if res.get("skipped") else f"The site rate-limited our checker (HTTP {status}); inconclusive"}],
                "rawExcerpt": "", "renderedExcerpt": rendered_text[:3000], "missingSections": [],
            })
            continue
        challenge = bool(CHALLENGE_MARKERS.search(html[:20000])) if html else False
        # Blocked for a real browser too (our render)? Then it's a page-level block, not about AI bots.
        # The bot was blocked AND a real browser gets the same block page → page-level block, not about AI bots.
        bot_blocked = bool(status and status >= 400) or bool(html and len(html) < 5000 and BLOCK_PAGE_MARKERS.search(html))
        everyone_blocked = bot_blocked and url in render_blocked
        blocked_by = None
        if everyone_blocked:
            pass
        elif challenge:
            blocked_by = "CDN challenge"
        elif status in (401, 403, 429, 503):
            blocked_by = f"HTTP {status}"
        elif status and status < 400 and len(html) < 5000 and BLOCK_PAGE_MARKERS.search(html):
            blocked_by = "Block page"
        issues = []
        if not allowed:
            issues.append({"code": "ROBOTS_BLOCKED", "detail": rule[1] if rule else "Disallowed by robots.txt"})
        if status is None:
            issues.append({"code": "FETCH_FAILED", "detail": res.get("error", "no response")})
        elif blocked_by:
            issues.append({"code": "HTTP_BLOCKED" if not challenge else "CDN_CHALLENGE", "detail": blocked_by})
        elif everyone_blocked:
            issues.append({"code": "HTTP_ERROR", "detail": f"Blocked for visitors too (HTTP {status}) — not specific to AI bots"})
        elif status >= 400:
            issues.append({"code": "HTTP_ERROR", "detail": f"HTTP {status}"})
        if status and status < 400 and not blocked_by:
            if ratio < 0.3:
                issues.append({"code": "LOW_RAW_TEXT", "detail": f"Only {int(ratio * 100)}% of the page text is readable without JavaScript"})
            elif ratio < 0.7:
                issues.append({"code": "PARTIAL_RAW_TEXT", "detail": f"{int(ratio * 100)}% of the page text is readable without JavaScript"})
            if needs_js:
                issues.append({"code": "FACTS_NEED_JS", "detail": "Only visible after JavaScript: " + ", ".join(needs_js[:5])})
        types = jsonld_types(html, url) if html else []
        if status and status < 400 and not types:
            issues.append({"code": "NO_JSONLD", "detail": "No JSON-LD structured data"})
        mr = meta_robots(html, res.get("headers", {})) if status and status < 400 and not blocked_by else []
        if any(re.search(r"noindex|noai|none", m, re.I) for m in mr):
            issues.append({"code": "NOINDEX", "detail": "; ".join(mr)})
        if res.get("ms", 0) > 5000:
            issues.append({"code": "SLOW", "detail": f"{res['ms']} ms"})
        if res.get("bytes", 0) > 3_000_000:
            issues.append({"code": "HEAVY", "detail": f"{res['bytes'] // 1024} KB"})
        hard = {"ROBOTS_BLOCKED", "FETCH_FAILED", "HTTP_BLOCKED", "CDN_CHALLENGE", "HTTP_ERROR", "LOW_RAW_TEXT", "FACTS_NEED_JS"}
        codes = {i["code"] for i in issues}
        verdict = "FAIL" if codes & hard else ("WARN" if codes else "PASS")
        results.append({
            "url": url, "bot": bot, "robotsAllowed": allowed, "robotsRule": rule[1] if rule else None,
            "robotsLine": rule[0] if rule else None, "httpStatus": status, "blockedBy": blocked_by,
            "rawChars": len(raw_text), "renderedChars": len(rendered_text), "readableRatio": ratio,
            "missingFacts": needs_js, "factsPresent": present, "jsonLdTypes": types, "metaRobots": mr,
            "latencyMs": res.get("ms"), "bytes": res.get("bytes"), "verdict": verdict, "issues": issues,
            "rawExcerpt": raw_text[:3000], "renderedExcerpt": rendered_text[:3000],
            "missingSections": missing_sections(raw_text, rendered_text) if rendered_text else [],
        })

    per_bot = {}
    for b in fetch_bots:
        rows = [r for r in results if r["bot"] == b]
        checked = [r for r in rows if r["verdict"] != "UNKNOWN"]
        per_bot[b] = {"pages": len(rows), "checked": len(checked), "readable": sum(1 for r in checked if r["verdict"] != "FAIL"),
                      "blocked": sum(1 for r in checked if r["blockedBy"] or not r["robotsAllowed"])}
    site_issues = []
    limited = [r for r in results if r["verdict"] == "UNKNOWN"]
    if render_blocked:
        site_issues.append({"code": "RENDER_LIMITED", "detail": f"Couldn't render {len(render_blocked)} page(s) in a browser (the site blocked or rate-limited us), so JavaScript readability wasn't measured there."})
    if limited or _is_rate_limited(robots) or _is_rate_limited(llms):
        site_issues.append({"code": "RATE_LIMITED", "detail": f"{domain_of(base)} rate-limited our checker: {len(limited)} of "
                            f"{len(results)} checks are inconclusive. This is about our checker, not the AI bots. Try again later."})
    if llms_status in (404, 410):
        site_issues.append({"code": "NO_LLMS_TXT", "detail": "No /llms.txt"})
    if robots_status in (404, 410):
        site_issues.append({"code": "NO_ROBOTS_TXT", "detail": "No robots.txt (all bots allowed by default)"})
    elif robots_status != 200:
        site_issues.append({"code": "ROBOTS_UNREADABLE", "detail": f"Couldn't read robots.txt ({'HTTP ' + str(robots_status) if robots_status else 'no response'}); its rules are unknown"})
    return {"domain": domain_of(base), "pages": pages, "robots": robots_by_token, "perBot": per_bot,
            "siteIssues": site_issues, "hasLlmsTxt": has_llms if llms_status in (200, 404, 410) else None,
            "rateLimited": bool(limited), "results": results}


def _is_rate_limited(res: dict[str, Any]) -> bool:
    if res.get("status") == 429:
        return True
    html = res.get("html") or ""
    return bool(html) and (res.get("status") or 0) >= 400 and bool(RATE_LIMIT_MARKERS.search(html[:20000]))
