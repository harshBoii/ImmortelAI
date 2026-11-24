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
