"""Free AEO presence check: IP limit (3/week), 7-day domain cache, input guards. No network or paid calls."""
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from agent.engines import presence_check as pc
from agent.engines import routes

SECRET = "test-secret"
SIGNALS = {"reachable": True, "finalUrl": "https://acme.com/", "title": "Acme", "description": "Acme billing for shops",
           "textChars": 2000, "text": "Acme billing software", "jsonLd": ["Organization"], "hasLlmsTxt": False,
           "blockedBots": [], "noindex": False, "nameOnPage": True}


@pytest.fixture(autouse=True)
def env(monkeypatch, tmp_path):
    monkeypatch.setenv("IMMORTEL_WEBHOOK_SECRET", SECRET)
    monkeypatch.setattr(pc, "DB_PATH", tmp_path / "pc.sqlite3")
    monkeypatch.setattr(pc, "_public_host", lambda h: True)
    calls = {"engines": 0}

    def answers(name, host):
        calls["engines"] += 1
        return [{"engine": "CHATGPT", "ok": True, "text": f"{name} is billing software", "mentioned": True,
                 "ownSiteCited": True, "hedged": False},
                {"engine": "PERPLEXITY", "ok": True, "text": f"{name} helps shops", "mentioned": True,
                 "ownSiteCited": False, "hedged": False}]

    monkeypatch.setattr(pc, "site_signals", lambda host, name: dict(SIGNALS))
    monkeypatch.setattr(pc, "engine_answers", answers)
    monkeypatch.setattr(pc, "judge", lambda name, s, a: {x["engine"]: True for x in a})
    return calls


def client():
    app = FastAPI()
    app.include_router(routes.router)
    return TestClient(app)


def post(c, website, ip="1.2.3.4", name="Acme"):
    return c.post("/public/aeo-presence", headers={"x-immortel-secret": SECRET},
                  json={"productName": name, "website": website, "clientIp": ip})


def test_strong_result_recommends_hero():
    r = post(client(), "https://www.acme.com/pricing?utm_source=x")
    assert r.status_code == 200
    body = r.json()
    assert body["domain"] == "acme.com" and body["placement"] == "hero" and body["score"] >= 60
    assert body["cached"] is False and body["remaining"] == 2


def test_cache_per_domain_skips_engines_and_quota(env):
    c = client()
    assert post(c, "acme.com").json()["cached"] is False
    again = post(c, "https://www.ACME.com/")
    assert again.json()["cached"] is True and again.json()["remaining"] == 2
    assert env["engines"] == 1


def test_three_fresh_checks_per_ip_per_week():
    c = client()
    for d in ("a.com", "b.com", "c.com"):
        assert post(c, d).status_code == 200
    r = post(c, "d.com")
    assert r.status_code == 429 and "Retry-After" in r.headers
    assert post(c, "a.com").status_code == 200  # cached domain still answers
    assert post(c, "d.com", ip="5.6.7.8").status_code == 200  # other IPs unaffected


def test_cache_expires_after_a_week(monkeypatch):
    c = client()
    post(c, "acme.com")
    monkeypatch.setattr(pc, "CACHE_TTL_S", -1)
    assert post(c, "acme.com").json()["cached"] is False


def test_failed_check_refunds_quota(monkeypatch):
    c = client()
    monkeypatch.setattr(pc, "site_signals", lambda h, n: (_ for _ in ()).throw(RuntimeError("boom")))
    with pytest.raises(RuntimeError):
        post(c, "acme.com")
    assert pc.remaining(pc.hash_ip("1.2.3.4")) == 3


@pytest.mark.parametrize("site", ["localhost", "127.0.0.1", "not a site", ""])
def test_rejects_invalid_sites(site):
    assert post(client(), site).status_code == 422


def test_private_hosts_rejected(monkeypatch):
    monkeypatch.setattr(pc, "_public_host", lambda h: False)
    assert post(client(), "internal.example.com").status_code == 422


def test_requires_secret():
    r = client().post("/public/aeo-presence", json={"productName": "Acme", "website": "acme.com"})
    assert r.status_code == 401


def test_weak_signals_recommend_footer():
    s = dict(SIGNALS, jsonLd=[], description="", textChars=100, blockedBots=["GPTBot"])
    ans = [{"engine": "CHATGPT", "ok": True, "text": "I couldn't find", "mentioned": False, "ownSiteCited": False, "hedged": True}]
    out = pc.score("Acme", "acme.com", s, ans, {"CHATGPT": False})
    assert out["placement"] == "footer" and out["score"] < 60
    assert any("blocks GPTBot" in x for x in out["signals"])
