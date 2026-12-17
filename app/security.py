import hmac
import ipaddress
import re
from typing import Iterable
from urllib.parse import urlparse
from fastapi import HTTPException

INSECURE_WORKER_SECRETS = frozenset({
    "",
    "secret-placeholder",
    "changeme",
    "replace-with-random-worker-secret",
})

INSECURE_API_KEYS = frozenset({
    "",
    "sk-placeholder",
    "your_api_key_here",
})

_HOSTNAME_RE = re.compile(
    r"^[a-zA-Z0-9]([a-zA-Z0-9_-]{0,61}[a-zA-Z0-9])?"
    r"(\.[a-zA-Z0-9]([a-zA-Z0-9_-]{0,61}[a-zA-Z0-9])?)*$"
)


def constant_time_contains(candidate: str, valid_values: Iterable[str]) -> bool:
    """Compare candidate against every valid value without short-circuiting."""
    candidate_bytes = candidate.encode("utf-8")
    matched = False
    for value in valid_values:
        if hmac.compare_digest(candidate_bytes, value.encode("utf-8")):
            matched = True
    return matched


def verify_worker_secret(provided_secret: str | None, expected_secret: str) -> None:
    """Enforce non-empty, non-placeholder shared secret in constant time."""
    expected = (expected_secret or "").strip()
    if expected in INSECURE_WORKER_SECRETS:
        raise HTTPException(status_code=503, detail="Worker shared secret is not configured securely")
    if provided_secret is None:
        raise HTTPException(status_code=401, detail="Missing worker secret")
    if not hmac.compare_digest(provided_secret.encode("utf-8"), expected.encode("utf-8")):
        raise HTTPException(status_code=401, detail="Invalid worker secret")


def is_valid_hostname_or_ip(host: str) -> str:
    """Validate that host is a strict IPv4/IPv6 address or RFC 1123 hostname."""
    cleaned = host.strip()
    if not cleaned or len(cleaned) > 253:
        raise ValueError("Host must be between 1 and 253 characters")
    if any(ch in cleaned for ch in ("/", "\\", "@", "?", "#", " ", "\t", "\r", "\n")):
        raise ValueError("Host contains forbidden characters")

    try:
        ipaddress.ip_address(cleaned)
        return cleaned
    except ValueError:
        pass

    if not _HOSTNAME_RE.match(cleaned):
        raise ValueError("Host must be a valid IP address or hostname")
    return cleaned


def format_http_url(host: str, port: int, path: str = "") -> str:
    """Format an HTTP URL safely, bracketing IPv6 literals."""
    try:
        addr = ipaddress.ip_address(host)
        formatted_host = f"[{addr.compressed}]" if addr.version == 6 else addr.compressed
    except ValueError:
        formatted_host = host
    return f"http://{formatted_host}:{port}{path}"


def validate_http_url(url: str, field_name: str = "url") -> str:
    """Ensure configured service URLs use http/https and contain no control characters."""
    cleaned = (url or "").strip()
    if any(ord(c) < 32 or ord(c) == 127 for c in cleaned):
        raise ValueError(f"{field_name} contains control characters")
    parsed = urlparse(cleaned)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"{field_name} must be an http:// or https:// URL with a host")
    return cleaned


def build_cors_config(cors_origins: str) -> tuple[list[str], bool]:
    """Parse CORS origins and prevent allow_credentials=True when '*' is present."""
    origins = [origin.strip() for origin in cors_origins.split(",") if origin.strip()]
    has_wildcard = "*" in origins
    if has_wildcard:
        origins = ["*"]
    allow_credentials = bool(origins) and not has_wildcard
    return origins, allow_credentials
