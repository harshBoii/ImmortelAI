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
    # Plan durations and percentages are not the price.
    ("Desktop Gold 1-year plan at ₹1,299 per month", None, "MATCH"),
    ("Gold 1 Year is ₹1,299.00/mo billed annually", None, "MATCH"),
    ("₹1,299 a month plus 18% GST", None, "MATCH"),
    ("1-year plan at ₹1,499", None, "CONTRADICTS"),
    ("12 months at 1,299 each", None, "MATCH"),
])
def test_verdict_numeric(stated, agrees, expected):
    assert analysis.verdict_for(stated, FACT, agrees) == expected


def test_num_prefers_money_amounts():
    assert analysis._num("Desktop Gold 1-year plan at ₹3,399 per year") == 3399
    assert analysis._num("Rs. 699 for 1 device") == 699
    assert analysis._num("from $9.99 per user") == 9.99
    assert analysis._num("founded in 2017") == 2017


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
        {"factKey": None, "statedValue": "Vyapar is a strong option for kirana stores", "quote": "Vyapar is a strong option for kirana stores.", "agrees": None},
        {"factKey": None, "statedValue": "has 1 crore users", "quote": "It has 1 crore users and costs ₹999 a month.", "agrees": None},
        {"factKey": "price_month", "statedValue": "₹999 a month", "quote": "It has 1 crore users and costs ₹999 a month.", "agrees": False},
    ]})
    out = analysis.extract_claims("Vyapar is a strong option for kirana stores. It has 1 crore users and costs ₹999 a month.", "Vyapar", [FACT])
    assert [c["statedValue"] for c in out] == ["has 1 crore users", "₹999 a month"]
    assert out[0]["verdict"] == "UNVERIFIABLE" and out[1]["verdict"] == "OUTDATED"


def test_normalize_url_tolerates_malformed_links():
    from agent.engines.textutil import normalize_url
    assert normalize_url("javascript:;") == ""
    assert normalize_url("https://vyaparapp.in:;") == ""
    assert normalize_url("https://www.Example.com/Pricing/?utm_source=x") == "https://example.com/Pricing"


# ── Claim quality (cases seen on real answers about a real brand) ────────────
FREE = {"key": "free_plan", "value": "Lifetime Free Plan Available"}
TRIAL = {"key": "free_trial", "value": "Free trial"}


@pytest.mark.parametrize("stated,fact,agrees,expected", [
    ("a free Android app", FREE, False, "UNVERIFIABLE"),            # different wording is not a contradiction
    ("Vyapar does not offer a free version", FREE, False, "CONTRADICTS"),  # a negation is
    ("no free plan", FREE, False, "CONTRADICTS"),
    ("15-day trial period on its Windows app", TRIAL, False, "UNVERIFIABLE"),  # detail the fact doesn't state
    ("lifetime free plan with basic features", FREE, True, "MATCH"),
])
def test_text_fact_verdicts(stated, fact, agrees, expected):
    assert analysis.verdict_for(stated, fact, agrees) == expected


ANSWER = """Here are good options:

- **Vyapar**: The most-cited option. The mobile app is free and the desktop app has a 15-day free trial.
- **myBillBook**: myBillBook doesn't offer a free plan, but you can try some features with a free trial.

### GoGSTBill
Free trial available and a free-forever plan."""


def test_claims_must_be_about_the_brand(monkeypatch):
    monkeypatch.setattr(analysis, "llm_json", lambda *a, **k: {"claims": [
        {"factKey": "free_plan", "statedValue": "The mobile app is free", "quote": "The mobile app is free and the desktop app has a 15-day free trial.", "agrees": True},
        {"factKey": "free_plan", "statedValue": "no free plan", "quote": "myBillBook doesn't offer a free plan, but you can try some features with a free trial.", "agrees": False},
        {"factKey": "free_plan", "statedValue": "a free-forever plan", "quote": "Free trial available and a free-forever plan.", "agrees": True},
        {"factKey": "free_trial", "statedValue": "not mentioned", "quote": "Here are good options:", "agrees": None},
    ]})
    out = analysis.extract_claims(ANSWER, "Vyapar", [FREE, TRIAL], ["Vyapar App"])
    assert [c["statedValue"] for c in out] == ["The mobile app is free"]


# ── Prices: periods and platforms (real Vyapar cases) ──────────────────────
GOLD = {"key": "plan_gold", "value": "₹4799/year"}
SILVER = {"key": "plan_silver", "value": "₹4399/year"}


@pytest.mark.parametrize("stated,fact,expected", [
    ("Only ₹366.58 per month", SILVER, "MATCH"),                         # monthly equivalent of ₹4399/year
    ("₹308/month when billed annually, plus GST", GOLD, "CONTRADICTS"),  # = ₹3,696/year
    ("₹8,848 for a 3-year Gold plan", GOLD, "UNVERIFIABLE"),             # multi-year vs yearly
    ("Android Silver ₹699/year", SILVER, "UNVERIFIABLE"),                # different platform
    ("Desktop Gold 1 Year is ₹3,399.00/yr", GOLD, "UNVERIFIABLE"),
    ("₹3,799/year", SILVER, "CONTRADICTS"),
    ("₹4,799 a year", GOLD, "MATCH"),
])
def test_price_periods_and_platforms(stated, fact, expected):
    assert analysis.verdict_for(stated, fact, None) == expected


# ── Claim grounding (real failure cases) ─────────────────────────────────────
GROUND = """**Vyapar:** Available on Android, Windows, Mac, and iOS. Both support GST billing in India.
Its page also says it has about 5 million Indian entrepreneurs as users.
One source lists the desktop Gold plan at ₹3,399.00/yr billed annually.
Vyapar's premium plans are reported at roughly ₹3,420 to ₹3,499 a year, and myBillBook at about ₹399 to ₹3,490 a year."""
CUST = {"key": "customer_count", "value": "1.5Cr+ businesses across India"}


def test_claims_must_be_grounded_in_the_answer(monkeypatch):
    monkeypatch.setattr(analysis, "llm_json", lambda *a, **k: {"claims": [
        {"factKey": "customer_count", "statedValue": "1.5Cr+ businesses across India", "quote": "Both support GST billing in India.", "agrees": True},
        {"factKey": "legal_name", "statedValue": "Simply Vyapar Apps Pvt. Ltd.", "quote": "- **legal_name** | Company legal name: Simply Vyapar Apps Pvt. Ltd.", "agrees": True},
        {"factKey": "customer_count", "statedValue": "about 5 million users", "quote": "Its page also says it has about 5 million Indian entrepreneurs as users.", "agrees": False},
        {"factKey": "plan_gold", "statedValue": "₹3,399/yr billed annually", "quote": "One source lists the desktop Gold plan at ₹3,399.00/yr billed annually.", "agrees": False},
        {"factKey": None, "statedValue": "myBillBook is about ₹399 to ₹3,490 a year", "quote": "Vyapar's premium plans are reported at roughly ₹3,420 to ₹3,499 a year, and myBillBook at about ₹399 to ₹3,490 a year.", "agrees": None},
        {"factKey": "founded_year", "statedValue": "No claim about founded year", "quote": "Both support GST billing in India.", "agrees": None},
    ]})
    out = analysis.extract_claims(GROUND, "Vyapar", [CUST, GOLD, {"key": "legal_name", "value": "Simply Vyapar Apps Pvt. Ltd."}], [], ["myBillBook"])
    got = {(c["factKey"], c["verdict"]) for c in out}
    assert got == {("customer_count", "CONTRADICTS"), ("plan_gold", "UNVERIFIABLE")}  # desktop Gold vs a non-desktop fact


MIXED = """Vyapar: A third says Vyapar does not list a free tier, but the company's own app description says it has a free version.
Vyapar's premium plans are reported at roughly ₹3,420 to ₹3,499 a year.
I couldn't verify current Vyapar pricing from the official page."""


def test_mixed_text_answers_plan_names_and_non_claims(monkeypatch):
    monkeypatch.setattr(analysis, "llm_json", lambda *a, **k: {"claims": [
        {"factKey": "free_plan", "statedValue": "no free tier listed", "quote": "A third says Vyapar does not list a free tier, but the company's own app description says it has a free version.", "agrees": False},
        {"factKey": "free_plan", "statedValue": "has a free version", "quote": "A third says Vyapar does not list a free tier, but the company's own app description says it has a free version.", "agrees": True},
        {"factKey": "plan_gold", "statedValue": "Gold plan is about ₹3,420 to ₹3,499 a year", "quote": "Vyapar's premium plans are reported at roughly ₹3,420 to ₹3,499 a year.", "agrees": False},
        {"factKey": "plan_gold", "statedValue": "Pricing could not be verified", "quote": "I couldn't verify current Vyapar pricing from the official page.", "agrees": False},
    ]})
    out = analysis.extract_claims(MIXED, "Vyapar", [FREE, GOLD], [], [])
    by = {(c["factKey"], c["verdict"]) for c in out}
    assert ("free_plan", "CONTRADICTS") not in by and ("free_plan", "MATCH") in by
    assert not any(k == "plan_gold" for k, _ in by)  # neither the unnamed-plan price nor the non-claim is filed under Gold


def test_claims_naming_a_competitor_or_vague_are_dropped(monkeypatch):
    text = "myBillBook lists a Plus plan at ₹403/month and Pro at ₹665/month; Vyapar has a free option. Vyapar's exact current plan price is less clearly presented."
    monkeypatch.setattr(analysis, "llm_json", lambda *a, **k: {"claims": [
        {"factKey": "plan_gold", "statedValue": "myBillBook Plus plan at ₹403/month; Vyapar has a free option", "quote": "myBillBook lists a Plus plan at ₹403/month and Pro at ₹665/month; Vyapar has a free option.", "agrees": False},
        {"factKey": "plan_gold", "statedValue": "Vyapar's exact current plan price is less clearly presented", "quote": "Vyapar's exact current plan price is less clearly presented.", "agrees": None},
    ]})
    assert analysis.extract_claims(text, "Vyapar", [GOLD], [], ["myBillBook"]) == []


def test_unknown_period_is_not_compared():
    bare = {"key": "plan_silver", "value": "₹4399"}
    assert analysis.verdict_for("Only ₹366.58 per month", bare, None) == "UNVERIFIABLE"
    assert analysis.verdict_for("₹4,399", bare, None) == "MATCH"
    assert analysis.verdict_for("₹3,799", bare, None) == "CONTRADICTS"  # neither side states a period


def test_relayed_text_claims_are_not_flagged():
    assert analysis.verdict_for("some sources say there is no free version", FREE, False,
                                context="Some review sites say there is no free version.") == "UNVERIFIABLE"
    assert analysis.verdict_for("Vyapar has no free plan", FREE, False, context="Vyapar has no free plan.") == "CONTRADICTS"
    # Prices relayed from other sources are still checked (repeating an old price still spreads it).
    assert analysis.verdict_for("₹3,799/year", SILVER, False, context="Some listings say ₹3,799/year.") == "CONTRADICTS"


def test_counts_with_indian_and_english_units():
    cust = {"key": "customer_count", "value": "1.5Cr+ businesses across India"}
    assert analysis._nums("1.5Cr+ businesses") == [15000000]
    assert analysis.verdict_for("about 5 million users", cust, False) == "CONTRADICTS"
    assert analysis.verdict_for("15 million businesses", cust, None) == "MATCH"
    assert analysis.verdict_for("1.5 crore businesses", cust, None) == "MATCH"
    assert analysis._nums("10k shops") == [10000] and analysis._nums("₹308/month") == [308]
