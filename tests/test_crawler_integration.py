"""Crawler audit against a local test site, using real headless Chromium (no external network)."""
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from agent.engines import crawler

HOME = """<!doctype html><html><head><title>Acme</title>
<script type="application/ld+json">{"@context":"https://schema.org","@type":"Organization","name":"Acme"}</script>
</head><body><header><a href="/pricing">Pricing</a> <a href="/about">About</a></header>
<main><h1>Acme Billing</h1><p>Offline-first GST billing software for kirana stores and small retailers across India.</p>
<p>Works on Android, Windows and the web. Trusted by thousands of shops.</p></main></body></html>"""

PRICING_CSR = """<!doctype html><html><head><title>Pricing</title></head><body><div id="root"></div>
<script>document.getElementById('root').innerHTML =
'<h1>Pricing</h1><p>Starter costs ₹1,299 per month for one counter and includes GST billing.</p>' +
'<p>Growth plan adds three counters, inventory and e-invoicing for growing retailers.</p>';</script></body></html>"""

ABOUT = """<!doctype html><html><body><h1>About Acme</h1><p>Founded in 2019 in Pune, Acme builds simple billing tools
for small retailers who need reliable offline invoicing.</p></body></html>"""


class Site(BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802
        ua = self.headers.get("User-Agent", "")
        if "ClaudeBot" in ua and self.path != "/robots.txt":
            return self._send(403, "<html><body>Access denied</body></html>")
        routes = {"/": HOME, "/pricing": PRICING_CSR, "/about": ABOUT,
                  "/robots.txt": "User-agent: PerplexityBot\nDisallow: /\n"}
        if self.path in routes:
            ctype = "text/plain" if self.path.endswith(".txt") else "text/html; charset=utf-8"
            return self._send(200, routes[self.path], ctype)
        return self._send(404, "not found")

    def _send(self, code, body, ctype="text/html; charset=utf-8"):
        data = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


@pytest.fixture(scope="module")
def site():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Site)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}"
    srv.shutdown()


@pytest.fixture(scope="module")
def result(site):
    return crawler.audit(site, max_pages=3, facts=["₹1,299", "Growth plan"])


def row(result, path, bot):
    return next(r for r in result["results"] if r["url"].endswith(path) and r["bot"] == bot)


def test_client_rendered_pricing_fails_for_gptbot(result):
    r = row(result, "/pricing", "GPTBot")
    codes = {i["code"] for i in r["issues"]}
    assert r["verdict"] == "FAIL"
    assert "LOW_RAW_TEXT" in codes and "FACTS_NEED_JS" in codes
    assert "₹1,299" in r["missingFacts"]
    assert "1,299" not in r["rawExcerpt"] and "1,299" in r["renderedExcerpt"]


def test_robots_blocked_bot_shows_rule_line(result):
    r = row(result, "/pricing", "PerplexityBot")
    assert r["robotsAllowed"] is False and r["robotsRule"] == "Disallow: /" and r["robotsLine"] == 2
    assert r["verdict"] == "FAIL"


def test_cdn_style_block_detected(result):
    r = row(result, "/", "ClaudeBot")
    assert r["blockedBy"] == "HTTP 403" and r["verdict"] == "FAIL"


def test_server_rendered_home_is_readable(result):
    r = row(result, "/", "GPTBot")
    assert r["readableRatio"] > 0.9 and "Organization" in r["jsonLdTypes"]
    assert r["verdict"] in ("PASS", "WARN")


def test_site_level_issues(result):
    codes = {i["code"] for i in result["siteIssues"]}
    assert "NO_LLMS_TXT" in codes
    assert result["perBot"]["ClaudeBot"]["blocked"] == len([r for r in result["results"] if r["bot"] == "ClaudeBot"])


def test_rerun_is_stable(site, result):
    again = crawler.audit(site, max_pages=3, facts=["₹1,299", "Growth plan"])
    simplify = lambda res: sorted((r["url"], r["bot"], r["verdict"]) for r in res["results"])  # noqa: E731
    assert simplify(again) == simplify(result)


# ── A site whose CDN rate-limits the checker (Cloudflare error 1015) ─────────
class Throttled(Site):
    def do_GET(self):  # noqa: N802
        if self.path == "/" and "bot" not in self.headers.get("User-Agent", "").lower():
            return self._send(200, HOME)
        return self._send(429, "<html><body>Error 1015 · You are being rate limited</body></html>")


@pytest.fixture(scope="module")
def throttled_site():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Throttled)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}"
    srv.shutdown()


def test_rate_limited_checks_are_inconclusive_not_blocked(throttled_site):
    res = crawler.audit(throttled_site, max_pages=2)
    assert res["rateLimited"] is True
    assert all(r["verdict"] == "UNKNOWN" and r["blockedBy"] is None for r in res["results"])
    assert all(v["blocked"] == 0 for v in res["perBot"].values())
    codes = {i["code"] for i in res["siteIssues"]}
    assert "RATE_LIMITED" in codes and "ROBOTS_UNREADABLE" in codes
    assert "NO_ROBOTS_TXT" not in codes and "NO_LLMS_TXT" not in codes  # 429 is not "missing"
    assert res["hasLlmsTxt"] is None


def test_junk_paths_are_not_audited():
    for path in ["/v/z/xmlrpc.php", "/feed", "/wp-admin/x", "/wp-json/v2", "/tag/billing", "/author/sam", "/cdn-cgi/l/email"]:
        assert crawler.JUNK_PATH.search(path), path
    for path in ["/", "/pricing", "/about-us", "/gst-billing-software", "/features/inventory"]:
        assert not crawler.JUNK_PATH.search(path), path


class Firewalled(Site):
    """/blocked is firewalled for everyone (browsers too); everything else is the normal site."""
    def do_GET(self):  # noqa: N802
        if self.path == "/blocked":
            return self._send(403, "<html><title>Attention Required! | Cloudflare</title><body>Sorry, you have been blocked</body></html>")
        if self.path == "/" and "ClaudeBot" not in self.headers.get("User-Agent", ""):
            return self._send(200, HOME.replace('<a href="/about">About</a>', '<a href="/about">About</a> <a href="/blocked">Blocked</a>'))
        return super().do_GET()  # ClaudeBot still gets the base site's 403


@pytest.fixture(scope="module")
def firewalled_site():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Firewalled)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}"
    srv.shutdown()


def test_page_blocked_for_everyone_is_not_a_bot_block(firewalled_site, monkeypatch):
    monkeypatch.setattr(crawler, "SECONDARY_BOT_PAGES", 1)
    res = crawler.audit(firewalled_site, max_pages=4, bots=["GPTBot", "ClaudeBot"])
    blocked_page = [r for r in res["results"] if r["url"].endswith("/blocked")]
    assert blocked_page and all(r["blockedBy"] is None for r in blocked_page)
    assert any(i["code"] == "HTTP_ERROR" and "visitors too" in i["detail"] for i in blocked_page[0]["issues"])
    # ClaudeBot (a secondary bot) is only checked on the first page; its 403 there is a real UA block.
    claude = [r for r in res["results"] if r["bot"] == "ClaudeBot"]
    assert len(claude) == 1 and claude[0]["blockedBy"] == "HTTP 403"
    assert len([r for r in res["results"] if r["bot"] == "GPTBot"]) == len(res["pages"])


class RenderBlocked(Site):
    """Bots get the page; our browser render is rate-limited (Cloudflare 1015) — as seen on a real site."""
    def do_GET(self):  # noqa: N802
        if "bot" not in self.headers.get("User-Agent", "").lower():
            return self._send(429, "<html><body>Error 1015 · You are being rate limited</body></html>")
        return self._send(200, HOME) if self.path == "/" else super().do_GET()


@pytest.fixture(scope="module")
def render_blocked_site():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), RenderBlocked)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}"
    srv.shutdown()


def test_blocked_render_is_not_a_page_block(render_blocked_site):
    res = crawler.audit(render_blocked_site, max_pages=1, bots=["GPTBot"])
    home = res["results"][0]
    assert home["httpStatus"] == 200 and home["blockedBy"] is None
    assert not any("visitors too" in i["detail"] for i in home["issues"])
    assert home["readableRatio"] == 1.0  # no render to compare against → not reported as unreadable
    assert any(i["code"] == "RENDER_LIMITED" for i in res["siteIssues"])
