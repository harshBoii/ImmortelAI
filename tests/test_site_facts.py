"""Website facts + prompt suggestions. Uses a local site and real headless Chromium; the model is stubbed."""
import threading
from http.server import ThreadingHTTPServer

import pytest

from agent.engines import prompt_suggest, site_facts
from tests.test_crawler_integration import Site


@pytest.fixture(scope="module")
def site():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Site)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}"
    srv.shutdown()


# ── Verification (no network) ──────────────────────────────────────────────
PAGE = "Pricing\nStarter costs ₹1,299 per month for one counter.\nGrowth\n₹2,499 / month\nFounded in 2019 in Pune."


@pytest.mark.parametrize("fact,ok", [
    ({"value": "₹1,299/month (Starter)", "quote": "Starter costs ₹1,299 per month for one counter."}, True),
    ({"value": "₹1,299/month", "quote": "starter costs ₹ 1,299 per month for one counter"}, True),  # spacing/case
    ({"value": "₹2,499/month (Growth)", "quote": "Growth | ₹2,499 / month"}, True),  # two card lines joined
    ({"value": "₹999/month", "quote": "Starter costs ₹999 per month"}, False),  # quote not on page
    ({"value": "₹1,499/month", "quote": "Starter costs ₹1,299 per month for one counter."}, False),  # amount not in quote
    ({"value": "2019", "quote": "Founded in 2019 in Pune."}, True),
    ({"value": "Pune", "quote": ""}, False),
    ({"value": "Desktop and mobile", "quote": "Founded in 2019 in Pune."}, False),  # words not in the quote
    ({"value": "₹2,499/year", "quote": "Growth | ₹2,499 / month"}, True),  # period words are exempt
])
def test_verify(fact, ok):
    assert (site_facts.verify(fact, PAGE) is not None) is ok


def test_extract_drops_invented_quotes(monkeypatch):
    monkeypatch.setattr(site_facts, "llm_json", lambda *a, **k: {"facts": [
        {"key": "plan:starter", "label": "Starter", "value": "₹1,299/month", "quote": "Starter costs ₹1,299 per month for one counter."},
        {"key": "starting_price", "label": "Starting price", "value": "₹499/month", "quote": "Plans from ₹499 a month"},  # not on the page
        {"key": "made_up_key", "value": "x", "quote": "Pricing"},
        {"key": "plan:growth", "label": "Growth", "value": "₹2,499/month", "quote": "₹2,499 / month"},
    ]})
    facts = site_facts.extract_from_page("https://x.test/pricing", PAGE, "Acme")
    assert [(f["key"], f["value"]) for f in facts] == [("plan_starter", "₹1,299/month"), ("plan_growth", "₹2,499/month")]
    assert facts[0]["sourceUrl"] == "https://x.test/pricing"


def test_short_quotes_get_card_context():
    card = "Plans\nSilver Plan\n₹4399\n/1 Year\nBuy now\nGold Plan\n₹4799\n/1 Year"
    assert site_facts.with_context("₹4399", card) == "Plans · Silver Plan · ₹4399 · /1 Year"
    assert site_facts.with_context("A long enough sentence that already explains itself fully.", card).startswith("A long")
    long_neighbour = "Intro " + "x" * 230 + "\nStart your free trial today.\nFooter"
    assert site_facts.with_context("Start your free trial", long_neighbour) == "Start your free trial today. · Footer"
    fact = {"value": "₹4399/1 Year (Silver)", "quote": site_facts.with_context("₹4399", card)}
    assert site_facts.verify(fact, card) is not None  # the widened quote is still verifiable on the page


def test_known_keys_get_readable_labels(monkeypatch):
    monkeypatch.setattr(site_facts, "llm_json", lambda *a, **k: {"facts": [
        {"key": "free_plan", "label": "free_plan", "value": "Founded in Pune", "quote": "Founded in 2019 in Pune."}]})
    # value has no numbers; quote is on the page -> kept, with the canonical label
    facts = site_facts.extract_from_page("https://x.test/", PAGE, "Acme")
    assert facts and facts[0]["label"] == "Free plan"


# ── Real rendering against the local site ──────────────────────────────────
def test_pages_found_and_js_price_rendered(site, monkeypatch):
    pages = site_facts.fact_pages(site, max_pages=4)
    assert pages[0].rstrip("/") == site
    assert any(p.endswith("/pricing") for p in pages) and any(p.endswith("/about") for p in pages)
    texts = site_facts.render_text(pages)
    pricing = next(t for u, t in texts.items() if u.endswith("/pricing"))
    assert "₹1,299 per month" in pricing  # only present after JavaScript runs

    def fake_llm(system, user, **k):
        if "/pricing" in user:
            return {"facts": [{"key": "plan:starter", "label": "Starter", "value": "₹1,299/month (Starter)",
                               "quote": "Starter costs ₹1,299 per month for one counter and includes GST billing."}]}
        if "/about" in user:
            return {"facts": [{"key": "founded_year", "label": "Founded", "value": "2019", "quote": "Founded in 2019 in Pune"},
                              {"key": "headquarters", "label": "Headquarters", "value": "Pune, India", "quote": "headquartered in Pune, India"}]}
        return {"facts": []}
    monkeypatch.setattr(site_facts, "llm_json", fake_llm)
    out = site_facts.facts_from_website(site, "Acme", max_pages=4)
    got = {f["key"]: f for f in out["facts"]}
    assert got["plan_starter"]["sourceUrl"].endswith("/pricing")
    assert got["founded_year"]["value"] == "2019"
    assert "headquarters" not in got  # "India" is not on the page -> the quote fails verification
    assert all(p["rendered"] for p in out["pages"])


# ── Prompt suggestions ─────────────────────────────────────────────────────
def test_suggest_prompts_dedupes_and_caps_footer(monkeypatch):
    monkeypatch.setattr(prompt_suggest, "llm_json", lambda *a, **k: {"prompts": [
        {"query": "Best GST billing app for kirana stores?", "set": "category", "footer": True},
        {"query": "best gst billing app for kirana stores", "set": "Category"},  # duplicate
        {"query": "Is Acme free?", "set": "Brand", "footer": True},
        {"query": "Acme vs Zed for retail", "set": "Comparison", "footer": True},
        {"query": "Acme offline mode", "set": "Brand", "footer": True},
        {"query": "Acme pricing", "set": "Brand", "footer": True},
        {"query": "short", "set": "Brand"},  # too short
        {"query": "Already tracked question here", "set": "Brand"},
        {"query": "Zed alternatives for pharmacies", "set": "Weird"},
    ]})
    out = prompt_suggest.suggest_prompts({"brandName": "Acme"}, ["Zed"], ["Already tracked question here"], count=20)
    qs = [p["query"] for p in out]
    assert qs == ["Best GST billing app for kirana stores?", "Is Acme free?", "Acme vs Zed for retail", "Acme offline mode",
                  "Acme pricing", "Zed alternatives for pharmacies"]
    assert out[0]["set"] == "Category" and out[0]["footer"] is False  # footer only for Brand/Comparison
    assert sum(p["footer"] for p in out) == 3
    assert out[-1]["set"] == "Category"  # unknown set falls back


def test_starting_price_only_when_the_site_says_so(monkeypatch):
    page = "Plans\nSilver Plan\n₹4399\n/1 Year\nGold Plan\n₹4799\nPlans start from ₹699 a year for Android."
    monkeypatch.setattr(site_facts, "llm_json", lambda *a, **k: {"facts": [
        {"key": "starting_price", "value": "₹4399/year", "quote": "₹4399"},  # cheapest card ≠ a stated starting price
        {"key": "starting_price", "value": "₹699/year", "quote": "Plans start from ₹699 a year for Android."},
    ]})
    facts = site_facts.extract_from_page("https://x.test/pricing", page, "Acme")
    assert [f["value"] for f in facts] == ["₹699/year"]


def test_platforms_must_name_platforms(monkeypatch):
    page = "2025 · Today · Launched Mobile App\nAvailable on Android & iOS"
    monkeypatch.setattr(site_facts, "llm_json", lambda *a, **k: {"facts": [
        {"key": "platforms", "value": "Mobile App", "quote": "Launched Mobile App"},
        {"key": "platforms", "value": "Android & iOS", "quote": "Available on Android & iOS"},
    ]})
    assert [f["value"] for f in site_facts.extract_from_page("https://x.test/", page, "Acme")] == ["Android & iOS"]
