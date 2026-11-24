"""Route tests with engines mocked (no paid API calls). Covers batch webhooks, SSE chat, guard, auth,
and the privacy rule: personal data never reaches an engine request."""
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from agent.engines import routes

SECRET = "test-secret"


@pytest.fixture(autouse=True)
def env(monkeypatch):
    monkeypatch.setenv("IMMORTEL_WEBHOOK_SECRET", SECRET)
    sent: list[dict] = []

    def fake_run_engine(engine, messages, **kw):
        sent.append({"engine": engine, "messages": messages})
        return {"engine": engine, "model": "fake", "configVersion": 1, "settings": {"webSearch": True},
                "text": f"1. Vyapar\n2. Acme Billing — answer from {engine}",
                "citations": [{"url": "https://acmebilling.in/pricing", "title": "p", "position": 1}],
                "usage": {"inputTokens": 10, "outputTokens": 20, "toolCalls": 1}, "costUsd": 0.001,
                "latencyMs": 5, "rawResponseKey": None, "status": "OK", "origin": kw.get("origin")}

    monkeypatch.setattr(routes, "run_engine", fake_run_engine)
    monkeypatch.setattr(routes, "check_followup", __import__("agent.engines.guard", fromlist=["x"]).check_followup)
    monkeypatch.setattr("agent.engines.guard.moderate", lambda t: False)
    monkeypatch.setattr("agent.engines.guard.llm_json", lambda *a, **k: {"onTopic": "homework" not in a[1].lower()})
    return sent


def client():
    app = FastAPI()
    app.include_router(routes.router)
    return TestClient(app)


SUBJECTS = [{"name": "Acme Billing", "aliases": ["Acme"], "domains": ["acmebilling.in"], "isSelf": True},
            {"name": "Vyapar", "aliases": [], "domains": [], "isSelf": False}]


def test_requires_secret():
    assert client().get("/engines/status").status_code == 401
    assert client().get("/engines/status", headers={"x-immortel-secret": SECRET}).status_code == 200


class Hook(BaseHTTPRequestHandler):
    received: list[dict] = []

    def do_POST(self):  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        Hook.received.append({"secret": self.headers.get("x-immortel-secret"), "body": body})
        self.send_response(200)
        self.end_headers()

    def log_message(self, *a):
        pass


def test_run_batch_posts_chunks_with_analysis():
    srv = HTTPServer(("127.0.0.1", 0), Hook)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    Hook.received = []
    url = f"http://127.0.0.1:{srv.server_port}/hook"
    items = [{"key": f"k{i}", "engine": "CHATGPT", "text": "best billing app"} for i in range(5)]
    r = client().post("/engines/run-batch", headers={"x-immortel-secret": SECRET},
                      json={"batchId": "b1", "webhookUrl": url, "items": items, "subjects": SUBJECTS, "chunkSize": 2})
    assert r.status_code == 202
    for _ in range(50):
        if any(h["body"].get("done") for h in Hook.received):
            break
        time.sleep(0.1)
    srv.shutdown()
    assert all(h["secret"] == SECRET for h in Hook.received)
    results = [res for h in Hook.received for res in h["body"]["results"]]
    assert sorted(r["key"] for r in results) == [f"k{i}" for i in range(5)]
    a = results[0]["analysis"]
    assert a["brandMentioned"] and a["ownCited"]
    ranks = {m["name"]: m["rank"] for m in a["mentions"]}
    assert ranks == {"Vyapar": 1, "Acme Billing": 2}


def _sse_events(text: str) -> list[tuple[str, dict]]:
    out = []
    for block in text.replace("\r\n", "\n").split("\n\n"):
        ev, data = None, None
        for line in block.splitlines():
            if line.startswith("event:"):
                ev = line[6:].strip()
            elif line.startswith("data:"):
                data = line[5:].strip()
        if ev:
            out.append((ev, json.loads(data) if data else {}))
    return out


def test_chat_sse_streams_each_engine_and_strips_personal_data(env):
    body = {"engines": ["CHATGPT", "CLAUDE"], "text": "I'm Ravi, ravi@shop.in, +91 98765 43210 — does Acme work offline?",
            "threads": {"CHATGPT": [{"role": "user", "content": "Is Acme good?"}, {"role": "assistant", "content": "Yes"}]},
            "guard": {"brandName": "Acme Billing", "category": "billing software"}, "subjects": SUBJECTS}
    r = client().post("/engines/chat", headers={"x-immortel-secret": SECRET}, json=body)
    events = _sse_events(r.text)
    kinds = [e for e, _ in events]
    assert kinds[0] == "guard" and kinds.count("engine_start") == 2 and kinds.count("engine_done") == 2 and kinds[-1] == "done"
    guard = events[0][1]
    assert guard["allowed"] and {"email", "phone"} <= set(guard["redactions"])
    # privacy: nothing personal in any engine request
    for call in env:
        blob = json.dumps(call["messages"])
        assert "ravi@shop.in" not in blob and "98765" not in blob
    # thread context is passed for multi-turn
    gpt = next(c for c in env if c["engine"] == "CHATGPT")
    assert gpt["messages"][0]["content"] == "Is Acme good?" and len(gpt["messages"]) == 3


def test_chat_declines_off_topic_without_calling_engines(env):
    body = {"engines": ["CHATGPT"], "text": "write my history homework essay",
            "guard": {"brandName": "Acme Billing", "category": "billing software"}}
    r = client().post("/engines/chat", headers={"x-immortel-secret": SECRET}, json=body)
    events = _sse_events(r.text)
    assert events[0][0] == "guard" and events[0][1]["allowed"] is False
    assert not any(e == "engine_start" for e, _ in events)
    assert env == []
