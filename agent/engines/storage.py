"""Raw-response storage in R2 (S3-compatible). Failures never break an answer."""
from __future__ import annotations

import json
import logging
import os
import uuid
from datetime import datetime, timezone

logger = logging.getLogger("engines.storage")
_client = None


def _r2():
    global _client
    if _client is not None:
        return _client
    endpoint = os.environ.get("R2_ENDPOINT")
    key = os.environ.get("R2_ACCESS_KEY_ID")
    secret = os.environ.get("R2_SECRET_ACCESS_KEY")
    if not (endpoint and key and secret):
        return None
    import boto3
    _client = boto3.client("s3", endpoint_url=endpoint, aws_access_key_id=key,
                           aws_secret_access_key=secret, region_name="auto")
    return _client


def put_json(prefix: str, payload: dict) -> str | None:
    client = _r2()
    bucket = os.environ.get("R2_BUCKET_NAME")
    if client is None or not bucket:
        return None
    now = datetime.now(timezone.utc)
    key = f"{prefix}/{now:%Y/%m/%d}/{uuid.uuid4().hex}.json"
    try:
        client.put_object(Bucket=bucket, Key=key, Body=json.dumps(payload, default=str).encode("utf-8"),
                          ContentType="application/json")
        return f"r2://{bucket}/{key}"
    except Exception as e:  # noqa: BLE001
        logger.warning("R2 put failed for %s: %s", prefix, e)
        return None


def put_text(prefix: str, text: str) -> str | None:
    return put_json(prefix, {"text": text})
