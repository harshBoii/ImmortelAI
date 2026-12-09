"""Free AI-presence (AEO) check for the Flotic landing page hero.

One check = a light read of the site's homepage (robots.txt for AI bots, llms.txt, JSON-LD, meta
description, text readable without JavaScript) + live answers from up to three engines asked
"what is <product>?". The result is a 0–100 directional score and a widget placement
recommendation: hero (strong, >= 60) or footer (developing).

Limits (stored in SQLite so they survive restarts):
  * 3 fresh checks per client IP per rolling 7 days (IPs are stored hashed);
  * results cached per domain for 7 days. A cached answer doesn't use up the visitor's quota.
"""
from __future__ import annotations

import hashlib
import ipaddress
import json
import logging
import os
import re
import socket
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from urllib.parse import urljoin

import httpx
from protego import Protego

from .adapters import run_engine
from .analysis import find_mentions
from .config import ENGINE_IDS, engine_available
from .crawler import BROWSER_UA, jsonld_types, meta_robots, visible_text
from .llm import llm_json
from .textutil import domain_of, registrable_domain

logger = logging.getLogger("engines.presence_check")

WEEK_S = 7 * 24 * 3600
IP_LIMIT = int(os.environ.get("PRESENCE_CHECK_IP_LIMIT", "3"))
CACHE_TTL_S = int(os.environ.get("PRESENCE_CHECK_CACHE_SECONDS", str(WEEK_S)))
DB_PATH = Path(os.environ.get("PRESENCE_CHECK_DB", Path(__file__).resolve().parents[2] / "data" / "presence_check.sqlite3"))
ENGINE_ORDER = ("CHATGPT", "PERPLEXITY", "GEMINI", "CLAUDE")
MAX_ENGINES = 3
HERO_THRESHOLD = 60
AI_BOTS = ("GPTBot", "OAI-SearchBot", "ClaudeBot", "PerplexityBot", "Google-Extended")
NOT_FOUND = re.compile(
    r"(couldn'?t find|could not find|no (specific |reliable |verifiable )?information|not (aware|familiar)|"
    r"unable to (find|locate|verify)|doesn'?t appear|does not appear|no results|not enough information|"
    r"i don'?t have (specific |any )?(information|details))", re.I)


class RateLimited(Exception):
    def __init__(self, retry_after_s: int):
        super().__init__("rate limited")
        self.retry_after_s = retry_after_s


class InvalidSite(Exception):
    pass


# ── Storage ───────────────────────────────────────────────────────────────
_db_lock = threading.Lock()
_domain_locks: dict[str, threading.Lock] = {}


def _conn() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(DB_PATH, timeout=10)
    c.execute("CREATE TABLE IF NOT EXISTS cache (domain TEXT PRIMARY KEY, result TEXT NOT NULL, created_at REAL NOT NULL)")
    c.execute("CREATE TABLE IF NOT EXISTS hits (id INTEGER PRIMARY KEY AUTOINCREMENT, ip_hash TEXT NOT NULL, at REAL NOT NULL)")
    c.execute("CREATE INDEX IF NOT EXISTS hits_ip ON hits (ip_hash, at)")
    return c


def hash_ip(ip: str) -> str:
    salt = os.environ.get("PRESENCE_CHECK_SALT") or os.environ.get("IMMORTEL_WEBHOOK_SECRET") or "flotic"
    return hashlib.sha256(f"{salt}:{ip}".encode()).hexdigest()[:32]


def cached(domain: str) -> dict[str, Any] | None:
    with _db_lock, _conn() as c:
        row = c.execute("SELECT result, created_at FROM cache WHERE domain = ?", (domain,)).fetchone()
    if not row or time.time() - row[1] > CACHE_TTL_S:
        return None
    return {**json.loads(row[0]), "cached": True, "checkedAt": int(row[1])}


def _store(domain: str, result: dict[str, Any]) -> None:
    with _db_lock, _conn() as c:
        c.execute("INSERT OR REPLACE INTO cache (domain, result, created_at) VALUES (?, ?, ?)",
                  (domain, json.dumps(result), time.time()))
        c.execute("DELETE FROM cache WHERE created_at < ?", (time.time() - CACHE_TTL_S,))


def reserve(ip_hash: str) -> int:
    """Use one of the IP's weekly checks. Returns checks left; raises RateLimited when none are left."""
    now = time.time()
    with _db_lock, _conn() as c:
        c.execute("DELETE FROM hits WHERE at < ?", (now - WEEK_S,))
        rows = [r[0] for r in c.execute("SELECT at FROM hits WHERE ip_hash = ? ORDER BY at", (ip_hash,))]
        if len(rows) >= IP_LIMIT:
            raise RateLimited(int(rows[0] + WEEK_S - now) + 1)
        c.execute("INSERT INTO hits (ip_hash, at) VALUES (?, ?)", (ip_hash, now))
        return IP_LIMIT - len(rows) - 1


def refund(ip_hash: str) -> None:
    """Give a check back when it failed on our side."""
    with _db_lock, _conn() as c:
        c.execute("DELETE FROM hits WHERE id = (SELECT MAX(id) FROM hits WHERE ip_hash = ?)", (ip_hash,))


def remaining(ip_hash: str) -> int:
    with _db_lock, _conn() as c:
        n = c.execute("SELECT COUNT(*) FROM hits WHERE ip_hash = ? AND at >= ?", (ip_hash, time.time() - WEEK_S)).fetchone()[0]
    return max(IP_LIMIT - n, 0)


# ── Input ─────────────────────────────────────────────────────────────────
def normalize_site(website: str) -> str:
    """Bare host (no www) of a public website, or InvalidSite."""
    host = domain_of((website or "").strip())
    if not host or "." not in host or len(host) > 253 or not re.fullmatch(r"[a-z0-9.-]+", host):
        raise InvalidSite("Enter a valid website, e.g. yourproduct.com")
    try:
        ipaddress.ip_address(host)
        raise InvalidSite("Enter a website domain, not an IP address")
    except ValueError:
        pass
    return host


def _public_host(host: str) -> bool:
    """Guard against SSRF: every address the host resolves to must be public."""
    try:
        infos = socket.getaddrinfo(host, 443, proto=socket.IPPROTO_TCP)
    except socket.gaierror:
        return False
    addrs = {ipaddress.ip_address(i[4][0]) for i in infos}
    return bool(addrs) and all(a.is_global for a in addrs)


# ── Site signals ──────────────────────────────────────────────────────────
def _fetch(client: httpx.Client, url: str, max_redirects: int = 5) -> httpx.Response | None:
    """GET following redirects by hand, so every hop is checked to be a public address first."""
    try:
        for _ in range(max_redirects + 1):
            parsed = httpx.URL(url)
            if parsed.scheme not in ("http", "https") or not _public_host(parsed.host or ""):
                return None
            r = client.get(url, headers={"User-Agent": BROWSER_UA, "Accept": "text/html,*/*"})
            if r.is_redirect and r.headers.get("location"):
                url = str(r.url.join(r.headers["location"]))
                continue
            return r
    except Exception as e:  # noqa: BLE001
        logger.info("presence fetch %s failed: %s", url, e)
    return None


def site_signals(host: str, product_name: str) -> dict[str, Any]:
    base = f"https://{host}/"
    with httpx.Client(timeout=12, follow_redirects=False) as client:
        home = _fetch(client, base) or _fetch(client, f"https://www.{host}/")
        robots = _fetch(client, urljoin(base, "/robots.txt"))
        llms = _fetch(client, urljoin(base, "/llms.txt"))
    reachable = bool(home and home.status_code < 400)
    html = home.text if reachable else ""
    final_url = str(home.url) if home else base
    text = visible_text(html) if html else ""
    robots_txt = robots.text if robots is not None and robots.status_code == 200 else ""
    rp = Protego.parse(robots_txt) if robots_txt else None
    blocked = [b for b in AI_BOTS if rp and not rp.can_fetch(final_url, b)]
    desc = re.search(r'<meta[^>]+name=["\']description["\'][^>]*content=["\']([^"\']{20,})', html, re.I)
    title = re.search(r"<title[^>]*>(.*?)</title>", html, re.I | re.S)
    noindex = any(re.search(r"noindex|noai|none", m, re.I) for m in meta_robots(html, dict(home.headers) if home else {}))
    return {
        "reachable": reachable,
        "finalUrl": final_url,
        "title": re.sub(r"\s+", " ", title.group(1)).strip()[:160] if title else "",
        "description": desc.group(1).strip()[:300] if desc else "",
        "textChars": len(text),
        "text": text[:4000],
        "jsonLd": jsonld_types(html, final_url) if html else [],
        "hasLlmsTxt": bool(llms is not None and llms.status_code == 200 and llms.text.strip()
                           and not llms.text.lstrip().lower().startswith("<")),
        "blockedBots": blocked,
        "noindex": noindex,
        "nameOnPage": product_name.lower() in text.lower() if text else False,
    }


# ── Engine answers ────────────────────────────────────────────────────────
def _engines() -> list[str]:
    return [e for e in ENGINE_ORDER if e in ENGINE_IDS and engine_available(e)][:MAX_ENGINES]


def engine_answers(product_name: str, host: str) -> list[dict[str, Any]]:
    question = (f"What is {product_name} ({host})? Briefly describe what the product does, who it is for, "
                f"and how it compares to alternatives.")

    def ask(engine: str) -> dict[str, Any]:
        ans = run_engine(engine, [{"role": "user", "content": question}], location_hint=None,
                         store_raw=False, origin="FREE_CHECK")
        text = ans.get("text") or ""
        subject = {"name": product_name, "aliases": [host.split(".")[0]], "domains": [host], "isSelf": True}
        mentioned = bool(find_mentions(text, [subject])) if text else False
        own = registrable_domain(host)
        cited = any(registrable_domain(domain_of(c.get("url", ""))) == own for c in ans.get("citations") or [])
        return {"engine": engine, "ok": ans.get("status") == "OK", "text": text[:2500], "mentioned": mentioned,
                "ownSiteCited": cited, "hedged": bool(NOT_FOUND.search(text[:1500]))}

    engines = _engines()
    if not engines:
        return []
    with ThreadPoolExecutor(max_workers=len(engines)) as ex:
        return list(ex.map(ask, engines))


def judge(product_name: str, signals: dict[str, Any], answers: list[dict[str, Any]]) -> dict[str, bool]:
    """Does each answer describe *this* product (not a namesake)? Falls back to heuristics."""
    ok = [a for a in answers if a["ok"] and a["text"]]
    fallback = {a["engine"]: a["mentioned"] and not a["hedged"] for a in answers}
    if not ok:
        return fallback
    site = f"{signals.get('title', '')}\n{signals.get('description', '')}\n{signals.get('text', '')[:1500]}"
    user = json.dumps({"product": product_name, "website_excerpt": site,
                       "answers": {a["engine"]: a["text"][:1500] for a in ok}})
    res = llm_json(
        "You check whether AI answers correctly identify a product. For each engine answer, set true only if it "
        "describes the same product as the website excerpt (right company and what it does), false if it says it "
        "can't find it, describes a different company with the same name, or is vague guesswork. "
        'Return {"recognized": {"<ENGINE>": true|false}}.', user, default=None)
    rec = (res or {}).get("recognized") if isinstance(res, dict) else None
    if not isinstance(rec, dict):
        return fallback
    return {a["engine"]: bool(rec.get(a["engine"], fallback[a["engine"]])) for a in answers}


# ── Score ─────────────────────────────────────────────────────────────────
LABELS = {"CHATGPT": "ChatGPT", "PERPLEXITY": "Perplexity", "GEMINI": "Gemini", "CLAUDE": "Claude"}


def score(product_name: str, host: str, signals: dict[str, Any], answers: list[dict[str, Any]],
          recognized: dict[str, bool]) -> dict[str, Any]:
    checked = [a for a in answers if a["ok"]]
    n = max(len(checked), 1)
    rec = [a for a in checked if recognized.get(a["engine"])]
    cited = [a for a in checked if a["ownSiteCited"]]
    pts = 0.0
    pts += 50 * len(rec) / n                       # engines describe the product correctly
    pts += 15 * len(cited) / n                     # engines cite the product's own site
    pts += 0 if signals["blockedBots"] else 10     # AI crawlers allowed by robots.txt
    pts += 8 if signals["jsonLd"] else 0           # structured data
    pts += 7 if signals["textChars"] >= 1500 else (3 if signals["textChars"] >= 400 else 0)  # readable without JS
    pts += 5 if signals["description"] else 0      # meta description
    pts += 5 if signals["hasLlmsTxt"] else 0       # llms.txt
    if signals["noindex"]:
        pts -= 10
    if not checked:  # no engine answered: score only what we could see on the site, scaled to 100
        pts = pts * 100 / 35
    value = max(0, min(100, round(pts)))
    strong = value >= HERO_THRESHOLD

    items: list[str] = []
    if checked:
        names = ", ".join(LABELS[a["engine"]] for a in rec)
        items.append(f"{len(rec)} of {len(checked)} AI engines described {product_name} correctly" + (f" ({names})" if rec else ""))
        items.append(f"{len(cited)} of {len(checked)} cited {host} as a source")
    else:
        items.append("AI engines couldn't be reached for this check; the score reflects site signals only")
    items.append("AI crawlers allowed in robots.txt" if not signals["blockedBots"]
                 else f"robots.txt blocks {', '.join(signals['blockedBots'])}")
    items.append("Structured data found (" + ", ".join(signals["jsonLd"][:3]) + ")" if signals["jsonLd"]
                 else "No JSON-LD structured data on the homepage")
    items.append("Homepage text readable without JavaScript" if signals["textChars"] >= 1500
                 else "Little homepage text is readable without JavaScript")
    items.append("llms.txt published" if signals["hasLlmsTxt"] else "No llms.txt yet")
    if signals["noindex"]:
        items.append("Homepage asks bots not to index it (noindex)")

    if strong:
        summary = (f"AI engines already have a clear picture of {product_name}. Introduce the widget below your "
                   f"hero sign-up so curious visitors can explore those answers right away.")
    else:
        summary = (f"AI engines don't yet have a consistent picture of {product_name}. Start the widget in your "
                   f"footer while you strengthen the product information answer engines can read.")
    return {"score": value, "strength": "strong" if strong else "developing", "placement": "hero" if strong else "footer",
            "summary": summary, "signals": items,
            "engines": [{"engine": a["engine"], "label": LABELS[a["engine"]], "answered": a["ok"],
                         "recognized": bool(recognized.get(a["engine"])), "ownSiteCited": a["ownSiteCited"]}
                        for a in answers]}


# ── Entry point ───────────────────────────────────────────────────────────
def run_check(product_name: str, website: str, client_ip: str) -> dict[str, Any]:
    product_name = re.sub(r"\s+", " ", product_name or "").strip()
    if not 1 < len(product_name) <= 80:
        raise InvalidSite("Enter your product name")
    host = normalize_site(website)
    ip_hash = hash_ip(client_ip or "unknown")

    hit = cached(host)
    if hit:
        return {**hit, "remaining": remaining(ip_hash)}

    lock = _domain_locks.setdefault(host, threading.Lock())
    with lock:  # one live check per domain at a time; the second caller gets the cached result
        hit = cached(host)
        if hit:
            return {**hit, "remaining": remaining(ip_hash)}
        if not _public_host(host):
            raise InvalidSite("We couldn't reach that website. Check the address and try again.")
        left = reserve(ip_hash)
        try:
            with ThreadPoolExecutor(max_workers=2) as ex:
                f_sig = ex.submit(site_signals, host, product_name)
                f_ans = ex.submit(engine_answers, product_name, host)
                signals, answers = f_sig.result(), f_ans.result()
            if not signals["reachable"] and not any(a["ok"] for a in answers):
                raise InvalidSite("We couldn't reach that website. Check the address and try again.")
            recognized = judge(product_name, signals, answers)
            result = {"productName": product_name, "website": f"https://{host}", "domain": host,
                      **score(product_name, host, signals, answers, recognized)}
        except Exception:
            refund(ip_hash)
            raise
        _store(host, result)
        return {**result, "cached": False, "checkedAt": int(time.time()), "remaining": left}
