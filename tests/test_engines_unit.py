"""Unit tests for the engine service (no network, no paid API calls)."""
import json

import pytest

from agent.engines import analysis, sources
from agent.engines.crawler import facts_present, missing_sections, robots_rule_line, visible_text
from agent.engines.textutil import normalize_url, redact_pii, registrable_domain


# ── URL normalisation ─────────────────────────────────────────────────────
@pytest.mark.parametrize("a,b", [
    ("https://www.G2.com/products/acme/?utm_source=x&utm_medium=y#reviews", "https://g2.com/products/acme"),
    ("http://example.com:80/a/?b=2&a=1&fbclid=zz", "http://example.com/a?a=1&b=2"),
    ("example.com", "https://example.com/"),
    ("https://reddit.com/r/smallbusiness/comments/abc/?ref=share", "https://reddit.com/r/smallbusiness/comments/abc"),
])
def test_normalize_url(a, b):
    assert normalize_url(a) == b


def test_same_url_with_tracking_counts_once():
    urls = ["https://x.com/p?utm_source=a", "https://www.x.com/p/?utm_campaign=b", "https://x.com/p#top"]
    assert len({normalize_url(u) for u in urls}) == 1


def test_registrable_domain():
    assert registrable_domain("blog.acme.co.in") == "acme.co.in"
    assert registrable_domain("www.economictimes.indiatimes.com") == "indiatimes.com"


# ── Personal-data redaction ───────────────────────────────────────────────
def test_redacts_email_phone_name():
    text, kinds = redact_pii("Hi, my name is Ravi Kumar, call me on +91 98765 43210 or ravi@kirana.in")
    assert "98765" not in text and "ravi@kirana.in" not in text and "Ravi Kumar" not in text
    assert {"email", "phone", "name"} <= set(kinds)


def test_redacts_gstin_and_keeps_normal_numbers():
    text, kinds = redact_pii("GSTIN 27AAPFU0939F1ZV. We have 3 counters and 1200 SKUs, plan costs 1299")
    assert "27AAPFU0939F1ZV" not in text
    assert "3 counters" in text and "1200 SKUs" in text and "1299" in text
    assert "tax id" in kinds


def test_no_false_positive_on_plain_question():
    text, kinds = redact_pii("Does Acme work offline for 2 stores?")
    assert kinds == [] and text == "Does Acme work offline for 2 stores?"


# ── Mentions & ranks ──────────────────────────────────────────────────────
SUBJECTS = [
    {"name": "Acme Billing", "aliases": ["Acme"], "domains": ["acmebilling.in"], "isSelf": True},
    {"name": "Vyapar", "aliases": [], "domains": ["vyaparapp.in"], "isSelf": False},
    {"name": "Zoho Books", "aliases": ["Zoho"], "domains": ["zoho.com"], "isSelf": False},
]


def test_mentions_and_rank_from_numbered_list():
    text = ("Here are the best billing apps:\n\n1. **Vyapar** – popular with kirana stores.\n"
            "2. **Acme** – offline-first.\n3. Zoho Books – good for accountants.\n\nAcme also has GST e-invoicing.")
    res = analysis.find_mentions(text, SUBJECTS)
    by = {m["name"]: m for m in res}
    assert by["Vyapar"]["rank"] == 1
    assert by["Acme Billing"]["rank"] == 2 and by["Acme Billing"]["count"] == 2 and by["Acme Billing"]["isSelf"]
    assert by["Zoho Books"]["rank"] == 3


def test_no_rank_without_list_and_no_substring_matches():
    res = analysis.find_mentions("Acmeville is a town. Vyapar is fine.", SUBJECTS)
    names = {m["name"] for m in res}
    assert names == {"Vyapar"}
    assert res[0]["rank"] is None


def test_analyze_answer_marks_own_and_competitor_citations():
    out = analysis.analyze_answer("Acme is good.", [
        {"url": "https://www.acmebilling.in/pricing?utm_source=x", "title": "Pricing", "position": 1},
        {"url": "https://vyaparapp.in/blog", "title": "Vyapar", "position": 2},
        {"url": "https://www.g2.com/x", "title": "G2", "position": 3},
    ], SUBJECTS)
    assert out["brandMentioned"] and out["ownCited"]
    assert out["citations"][0]["isOwn"] and out["citations"][0]["normalizedUrl"] == "https://acmebilling.in/pricing"
    assert out["citations"][1]["competitorName"] == "Vyapar"
    assert not out["citations"][2]["isOwn"] and out["citations"][2]["competitorName"] is None


# ── Claim verdicts (computed in code, not by the model) ───────────────────
FACT = {"key": "price_month", "value": "₹1,299", "history": [{"value": "₹999", "validTo": "2026-04-01"}]}


@pytest.mark.parametrize("stated,agrees,expected", [
    ("Rs 1299 per month", None, "MATCH"),
    ("₹999/month", None, "OUTDATED"),
    ("₹1,499 a month", None, "CONTRADICTS"),
])
def test_verdict_numeric(stated, agrees, expected):
    assert analysis.verdict_for(stated, FACT, agrees) == expected


def test_verdict_unverifiable_never_wrong():
    assert analysis.verdict_for("supports e-invoicing", None, False) == "UNVERIFIABLE"
    assert analysis.verdict_for("does not support e-invoicing", {"key": "einvoice", "value": "Supported"}, False) == "CONTRADICTS"
    assert analysis.verdict_for("unclear", {"key": "einvoice", "value": "Supported"}, None) == "UNVERIFIABLE"


# ── Crawler helpers ───────────────────────────────────────────────────────
ROBOTS = """User-agent: *
Disallow: /admin

User-agent: PerplexityBot
Disallow: /

User-agent: GPTBot
Allow: /blog
Disallow: /private
"""


def test_robots_rule_line():
    assert robots_rule_line(ROBOTS, "PerplexityBot", "/pricing") == (5, "Disallow: /")
    assert robots_rule_line(ROBOTS, "GPTBot", "/private/x") == (9, "Disallow: /private")
    assert robots_rule_line(ROBOTS, "GPTBot", "/pricing") is None
    assert robots_rule_line(ROBOTS, "ClaudeBot", "/admin/x") == (2, "Disallow: /admin")


def test_visible_text_drops_scripts_keeps_noscript():
    html = "<html><body><div id='root'></div><script>var price='₹1,299'</script><noscript>Enable JS</noscript></body></html>"
    assert "1,299" not in visible_text(html)
    assert "Enable JS" in visible_text(html)


def test_facts_present_and_missing_sections():
    present, missing = facts_present("Starter plan ₹1,299 per month", ["₹1,299", "Growth plan"])
    assert present == ["₹1,299"] and missing == ["Growth plan"]
    miss = missing_sections("Pricing", "Pricing. Starter costs ₹1,299 per month for one counter. Growth adds three counters.")
    assert miss and "Starter costs" in miss[0]


# ── Source classification (rules only) ────────────────────────────────────
@pytest.mark.parametrize("url,kind", [
    ("https://www.g2.com/products/acme/reviews", "REVIEW"),
    ("https://www.reddit.com/r/smallbusiness/comments/1", "FORUM"),
    ("https://economictimes.indiatimes.com/tech/x", "EDITORIAL"),
    ("https://someblog.in/best-billing-software-2024", "LISTICLE"),
    ("https://someblog.in/acme-vs-vyapar", "COMPARISON"),
    ("https://gst.gov.in/help", "GOVERNMENT"),
    ("https://www.youtube.com/watch?v=x", "VIDEO"),
])
def test_classify_rules(url, kind):
    assert sources.classify_by_rules(url) == kind


def test_unknown_domain_has_no_rule():
    assert sources.classify_by_rules("https://randomsite.io/about") is None


def test_extract_claims_drops_soft_statements(monkeypatch):
    monkeypatch.setattr(analysis, "llm_json", lambda *a, **k: {"claims": [
        {"factKey": None, "statedValue": "Vyapar is a strong option for kirana stores", "quote": "…", "agrees": None},
        {"factKey": None, "statedValue": "has 1 crore users", "quote": "…", "agrees": None},
        {"factKey": "price_month", "statedValue": "₹999 a month", "quote": "…", "agrees": False},
    ]})
    out = analysis.extract_claims("text", "Vyapar", [FACT])
    assert [c["statedValue"] for c in out] == ["has 1 crore users", "₹999 a month"]
    assert out[0]["verdict"] == "UNVERIFIABLE" and out[1]["verdict"] == "OUTDATED"
