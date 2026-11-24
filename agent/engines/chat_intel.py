"""Chat intelligence for the Ask AI widget.

The analysis model extracts *features* (signals with quotes, intent flags, fit, fact contradictions);
the lead score and stage are computed deterministically in Immortel (TypeScript) from these features.
"""
from __future__ import annotations

import json
from typing import Any

from .llm import llm_json


def _transcript(lines: list[dict[str, Any]], limit: int = 40) -> str:
    out = []
    for m in lines[-limit:]:
        who = m.get("role", "?")
        if who == "ENGINE":
            who = f"ENGINE {m.get('engine', '')}".strip()
        elif who == "FORM_RECEIPT":
            who = "FORM SUBMITTED"
        out.append(f"[{who}] {str(m.get('text', ''))[:1500]}")
    return "\n".join(out)


def turn_analyze(payload: dict[str, Any]) -> dict[str, Any]:
    brand = payload.get("brand", {})
    fields = payload.get("qualificationFields", [])
    facts = payload.get("facts", [])
    forms = payload.get("forms", [])
    latest_engine_replies = payload.get("latestEngineReplies", [])
    data = llm_json(
        "You analyse a live website chat for a B2B/B2C brand. Visitors ask AI engines about the brand; the brand "
        "wants to (1) understand the visitor, (2) correct factual errors engines make about the brand, and "
        "(3) offer a short form at the right moment (never pushy). Extract only what the visitor actually said "
        "or chose. Every signal must include the exact quote it came from.",
        "BRAND: " + json.dumps({"name": brand.get("name"), "oneLiner": brand.get("oneLiner"),
                                "idealCustomer": brand.get("icp")}) +
        "\nQUALIFICATION FIELDS: " + json.dumps(fields) +
        "\nCONFIRMED BRAND FACTS: " + json.dumps(facts) +
        "\nAVAILABLE FORMS: " + json.dumps([{"id": f.get("id"), "label": f.get("label"), "fieldKeys": f.get("fieldKeys")} for f in forms]) +
        "\nLATEST ENGINE REPLIES: " + json.dumps(latest_engine_replies)[:8000] +
        "\nTRANSCRIPT:\n" + _transcript(payload.get("transcript", [])) +
        "\n\nReturn JSON: {"
        "\"signals\": [{\"key\": <qualification field key or free key like 'current_tool'>, \"value\": <short>, \"quote\": <visitor's words>}],"
        "\"intent\": {\"pricing\": bool, \"demo\": bool, \"comparison\": bool, \"timeline\": <'now'|'soon'|'later'|null>, \"switching\": bool},"
        "\"fit\": <0..1 how well the visitor matches the ideal customer, 0.5 if unknown>,"
        "\"competitorsMentioned\": [<names the visitor mentioned>],"
        "\"factNotes\": [{\"engine\": <ENGINE id>, \"factKey\": <key>, \"wrongValue\": <what engine said>, \"note\": <one short sentence correcting it, starting with the true value>}],"
        "\"offerForm\": <null or {\"formId\": <id>, \"message\": <one short friendly line offering it>, \"reason\": <why now>}>,"
        "\"unanswered\": [<visitor questions nobody answered>]"
        "}. Offer a form only if intent is clear (pricing/demo/timeline) or the visitor asks to talk to someone. "
        "Only add factNotes for clear contradictions of CONFIRMED BRAND FACTS in LATEST ENGINE REPLIES.",
        default={},
    ) or {}
    return {
        "signals": [s for s in data.get("signals", []) if isinstance(s, dict) and s.get("key") and s.get("value")],
        "intent": data.get("intent") or {},
        "fit": float(data.get("fit", 0.5) or 0.5),
        "competitorsMentioned": [c for c in data.get("competitorsMentioned", []) if isinstance(c, str)],
        "factNotes": [n for n in data.get("factNotes", []) if isinstance(n, dict) and n.get("note")],
        "offerForm": data.get("offerForm") if isinstance(data.get("offerForm"), dict) else None,
        "unanswered": [u for u in data.get("unanswered", []) if isinstance(u, str)],
    }


def summarize(payload: dict[str, Any]) -> dict[str, Any]:
    data = llm_json(
        "You write concise sales-ready summaries of website chats. Be factual; never invent details.",
        "BRAND: " + str(payload.get("brandName")) +
        "\nKNOWN SIGNALS: " + json.dumps(payload.get("signals", [])) +
        "\nTRANSCRIPT:\n" + _transcript(payload.get("transcript", []), limit=80) +
        "\n\nReturn JSON: {\"summary\": <one line, max 30 words: who they are, what they want, urgency>,"
        "\"intent\": <short label>, \"questionsAsked\": [..], \"objections\": [..],"
        "\"competitorsMentioned\": [..], \"productsOfInterest\": [..],"
        "\"sentiment\": \"POSITIVE\"|\"NEUTRAL\"|\"NEGATIVE\", \"unanswered\": [..], \"nextStep\": <one concrete action>}",
        default={},
    ) or {}
    return {
        "summary": str(data.get("summary", ""))[:400],
        "intent": str(data.get("intent", ""))[:120],
        "questionsAsked": data.get("questionsAsked", [])[:20],
        "objections": data.get("objections", [])[:10],
        "competitorsMentioned": data.get("competitorsMentioned", [])[:10],
        "productsOfInterest": data.get("productsOfInterest", [])[:10],
        "sentiment": data.get("sentiment") if data.get("sentiment") in ("POSITIVE", "NEUTRAL", "NEGATIVE") else "NEUTRAL",
        "unanswered": data.get("unanswered", [])[:10],
        "nextStep": str(data.get("nextStep", ""))[:300],
    }


def digest(payload: dict[str, Any]) -> dict[str, Any]:
    sessions = payload.get("sessions", [])[:400]
    compact = [{"s": s.get("summary"), "q": s.get("questions", [])[:6], "o": s.get("objections", []),
                "c": s.get("competitors", []), "u": s.get("unanswered", [])} for s in sessions]
    data = llm_json(
        "You summarise many website chats into a short digest for a brand owner. Cluster similar questions. "
        "Counts must be computed from the data given; do not guess.",
        f"BRAND: {payload.get('brandName')}\nPERIOD: {payload.get('period')}\nTOTAL CHATS: {len(sessions)}\n"
        f"HOT LEADS: {payload.get('hotLeads', 0)}\nCHATS: {json.dumps(compact)[:60000]}\n\n"
        "Return JSON: {\"clusters\": [{\"label\": <topic>, \"count\": <int>, \"examples\": [<2 short quotes>]}],"
        "\"objections\": [{\"label\": .., \"count\": ..}], \"competitors\": [{\"name\": .., \"count\": ..}],"
        "\"unanswered\": [{\"question\": .., \"count\": ..}], \"text\": <3 sentences, include numbers>}",
        default={},
    ) or {}
    return {k: data.get(k, [] if k != "text" else "") for k in ("clusters", "objections", "competitors", "unanswered", "text")}


def brand_answer(payload: dict[str, Any]) -> dict[str, Any]:
    """Brand-layer fallback answer, grounded only in the brand's own knowledge."""
    data = llm_json(
        "You answer as the brand's own assistant, using ONLY the knowledge provided. If the knowledge does not "
        "contain the answer, say you don't know and offer to have the team answer. Keep it under 80 words. "
        "Tone: " + str(payload.get("tone") or "helpful, plain, friendly"),
        "BRAND: " + str(payload.get("brandName")) +
        "\nKNOWLEDGE:\n" + str(payload.get("knowledge", ""))[:12000] +
        "\nQUESTION: " + str(payload.get("question", "")) +
        "\n\nReturn JSON: {\"answer\": <text>, \"known\": true|false}",
        default={"answer": "", "known": False},
    ) or {}
    return {"answer": str(data.get("answer", ""))[:800], "known": bool(data.get("known", False))}
