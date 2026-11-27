"""Pure text helpers (no network). Fully unit-tested in tests/test_textutil.py."""
from __future__ import annotations

import re
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

TRACKING_PARAMS = {
    "utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content", "utm_id",
    "gclid", "fbclid", "msclkid", "mc_cid", "mc_eid", "ref", "ref_src", "igshid", "si",
    "_hsenc", "_hsmi", "yclid", "spm",
}


def normalize_url(url: str) -> str:
    """Lowercase scheme/host, drop fragments, tracking params, default ports and trailing slash."""
    if not url:
        return ""
    url = url.strip()
    if "://" not in url:
        url = "https://" + url
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError:  # malformed links seen on real sites, e.g. "javascript:;" or "https://x.com:;"
        return ""
    scheme = (parts.scheme or "https").lower()
    host = (parts.hostname or "").lower()
    if host.startswith("www."):
        host = host[4:]
    netloc = host if not port or (scheme, port) in {("http", 80), ("https", 443)} else f"{host}:{port}"
    query = [(k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True)
             if k.lower() not in TRACKING_PARAMS and not k.lower().startswith("utm_")]
    path = parts.path or "/"
    if len(path) > 1 and path.endswith("/"):
        path = path.rstrip("/")
    return urlunsplit((scheme, netloc, path, urlencode(sorted(query)), ""))


def domain_of(url: str) -> str:
    try:
        host = (urlsplit(url if "://" in url else "https://" + url).hostname or "").lower()
    except ValueError:
        return ""
    return host[4:] if host.startswith("www.") else host


def registrable_domain(host: str) -> str:
    """Best-effort eTLD+1 (handles common 2-part TLDs like co.in, co.uk)."""
    host = domain_of(host)
    parts = host.split(".")
    if len(parts) <= 2:
        return host
    two_part = {"co.in", "co.uk", "com.au", "org.in", "net.in", "gov.in", "ac.in", "co.jp", "com.br", "com.sg"}
    if ".".join(parts[-2:]) in two_part and len(parts) >= 3:
        return ".".join(parts[-3:])
    return ".".join(parts[-2:])


# ── Personal-data redaction ────────────────────────────────────────────────
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
# Phone numbers: +91 98xxxxxxxx, 098..., (555) 123-4567, 9876543210 — 8+ digits with separators.
PHONE_RE = re.compile(r"(?<![\w@])(?:\+?\d{1,3}[\s\-.]?)?(?:\(?\d{2,5}\)?[\s\-.]?)?\d{3,5}[\s\-.]?\d{3,5}(?![\w@])")
# Indian identifiers often typed by SMB owners
GSTIN_RE = re.compile(r"\b\d{2}[A-Z]{5}\d{4}[A-Z][1-9A-Z]Z[0-9A-Z]\b")
PAN_RE = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")
AADHAAR_RE = re.compile(r"\b\d{4}\s?\d{4}\s?\d{4}\b")
CARD_RE = re.compile(r"\b(?:\d[ \-]?){13,19}\b")
NAME_INTRO_RE = re.compile(r"\b(my name is|i am|i'm|this is|mera naam)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)", re.IGNORECASE)


def _digits(s: str) -> int:
    return sum(ch.isdigit() for ch in s)


def redact_pii(text: str) -> tuple[str, list[str]]:
    """Remove personal data before text is sent to any engine.

    Returns (redacted_text, kinds_removed). Best-effort by design — contact details are
    collected through form steps, which never reach this path.
    """
    if not text:
        return text, []
    removed: list[str] = []

    def sub(pattern: re.Pattern, label: str, s: str, check=None) -> str:
        def repl(m: re.Match) -> str:
            if check and not check(m.group(0)):
                return m.group(0)
            removed.append(label)
            return f"[{label} removed]"
        return pattern.sub(repl, s)

    out = sub(EMAIL_RE, "email", text)
    out = sub(GSTIN_RE, "tax id", out)
    out = sub(PAN_RE, "tax id", out)
    out = sub(CARD_RE, "card number", out, check=lambda m: 13 <= _digits(m) <= 19 and _luhn_ok(m))
    out = sub(AADHAAR_RE, "id number", out, check=lambda m: _digits(m) == 12)
    out = sub(PHONE_RE, "phone", out, check=lambda m: 8 <= _digits(m) <= 15)

    def name_repl(m: re.Match) -> str:
        removed.append("name")
        return f"{m.group(1)} [name removed]"
    out = NAME_INTRO_RE.sub(name_repl, out)
    return out, removed


def _luhn_ok(s: str) -> bool:
    digits = [int(c) for c in s if c.isdigit()]
    if len(digits) < 13:
        return False
    total, alt = 0, False
    for d in reversed(digits):
        if alt:
            d *= 2
            if d > 9:
                d -= 9
        total += d
        alt = not alt
    return total % 10 == 0


# ── Mention helpers ───────────────────────────────────────────────────────
LIST_ITEM_RE = re.compile(r"^\s*(?:(\d{1,2})[.)]|[-*•]|#{1,4})\s+(.*)$")


def name_pattern(names: list[str]) -> re.Pattern | None:
    names = sorted({n.strip() for n in names if n and len(n.strip()) >= 2}, key=len, reverse=True)
    if not names:
        return None
    escaped = [re.escape(n).replace(r"\ ", r"[\s\-]?") for n in names]
    return re.compile(r"(?<![A-Za-z0-9])(" + "|".join(escaped) + r")(?![A-Za-z0-9])", re.IGNORECASE)


def strip_markdown(text: str) -> str:
    text = re.sub(r"\*\*|__|`", "", text or "")
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    return text
