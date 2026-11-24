"""Small JSON-mode helper for analysis tasks (claims, chat signals, summaries, guard)."""
from __future__ import annotations

import json
import logging
import os
import re
from typing import Any

from openai import OpenAI

from .config import analysis_model

logger = logging.getLogger("engines.llm")
_client: OpenAI | None = None


def client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"), timeout=60, max_retries=2)
    return _client


def _parse(raw: str) -> Any:
    raw = (raw or "").strip()
    raw = re.sub(r"^```(?:json)?|```$", "", raw, flags=re.MULTILINE).strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        m = re.search(r"[\[{].*[\]}]", raw, flags=re.DOTALL)
        if m:
            try:
                return json.loads(m.group(0))
            except json.JSONDecodeError:
                pass
    return None


def llm_json(system: str, user: str, model: str | None = None, default: Any = None) -> Any:
    """Ask the analysis model for a JSON object. Returns `default` on any failure."""
    try:
        resp = client().responses.create(
            model=model or analysis_model(),
            input=[{"role": "system", "content": system + "\nRespond with a single JSON object only."},
                   {"role": "user", "content": user}],
            text={"format": {"type": "json_object"}},
        )
        parsed = _parse(resp.output_text)
        return parsed if parsed is not None else default
    except Exception as e:  # noqa: BLE001
        logger.warning("llm_json failed: %s", e)
        return default


def moderate(text: str) -> bool:
    """True when the text is flagged by the moderation endpoint. Fails open (False) on errors."""
    try:
        res = client().moderations.create(model="omni-moderation-latest", input=text[:8000])
        return bool(res.results and res.results[0].flagged)
    except Exception as e:  # noqa: BLE001
        logger.warning("moderation unavailable: %s", e)
        return False
