from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

ENGINE_IDS = ("CHATGPT", "PERPLEXITY", "GEMINI", "CLAUDE")
_CONFIG_PATH = Path(os.environ.get("ENGINES_CONFIG", Path(__file__).resolve().parents[2] / "engines.yaml"))


@lru_cache(maxsize=1)
def load_config() -> dict[str, Any]:
    with open(_CONFIG_PATH, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    cfg.setdefault("engines", {})
    cfg.setdefault("analysis", {"provider": "openai", "model": "gpt-5.4-mini", "guard_model": "gpt-5.4-nano"})
    cfg.setdefault("breaker", {"failure_threshold": 5, "open_seconds": 60})
    return cfg


def config_version() -> int:
    return int(load_config().get("version", 1))


def engine_config(engine: str) -> dict[str, Any]:
    engines = load_config()["engines"]
    if engine not in engines:
        raise KeyError(f"Unknown engine {engine}")
    return engines[engine]


def engine_api_key(engine: str) -> str | None:
    for env_name in engine_config(engine).get("key_env", []):
        val = os.environ.get(env_name)
        if val:
            return val
    return None


def engine_available(engine: str) -> bool:
    try:
        return bool(engine_api_key(engine))
    except KeyError:
        return False


def engines_status() -> list[dict[str, Any]]:
    out = []
    for eid, cfg in load_config()["engines"].items():
        out.append({
            "engine": eid,
            "label": cfg.get("label", eid),
            "model": cfg.get("model"),
            "webSearch": bool(cfg.get("web_search", True)),
            "available": engine_available(eid),
            "configVersion": config_version(),
        })
    return out


def compute_cost(engine: str, input_tokens: int | None, output_tokens: int | None, tool_calls: int | None) -> float:
    price = engine_config(engine).get("price", {}) or {}
    cost = 0.0
    cost += (input_tokens or 0) / 1_000_000 * float(price.get("input_per_mtok", 0))
    cost += (output_tokens or 0) / 1_000_000 * float(price.get("output_per_mtok", 0))
    cost += (tool_calls or 0) * float(price.get("per_tool_call", 0))
    cost += float(price.get("per_request", 0))
    return round(cost, 6)


def analysis_model() -> str:
    return load_config()["analysis"].get("model", "gpt-5.4-mini")


def guard_model() -> str:
    return load_config()["analysis"].get("guard_model", analysis_model())


def shared_secret() -> str | None:
    return os.environ.get("IMMORTEL_WEBHOOK_SECRET") or os.environ.get("AUTH_SECRET")
