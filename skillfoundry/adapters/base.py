"""Base adapter contract, normalized ExternalCandidate model, and guarded HTTP fetcher."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Protocol
from urllib.parse import urlparse

import httpx

ALLOWED_PUBLIC_HOSTS = frozenset({"api.github.com", "raw.githubusercontent.com"})


class DiscoveryAdapterError(RuntimeError):
    """Raised when a discovery adapter fails or exceeds its safety budget."""


class BoundedHttpError(DiscoveryAdapterError):
    """Raised when an HTTP response violates scheme, host, or byte-size bounds."""


@dataclass
class ExternalCandidate:
    """Normalized metadata for a candidate skill discovered from an external public source."""

    source_id: str
    adapter: str
    name: str
    description: str
    source_url: str
    repo: str = ""
    revision: str = ""
    path: str = ""
    download_url: str = ""
    license: str = "UNKNOWN"
    stars: int = 0
    score: float = 0.0
    already_in_vault: bool = False
    id: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.id:
            raw = f"{self.source_id}|{self.source_url}|{self.revision}"
            self.id = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ExternalCandidate":
        valid = set(cls.__dataclass_fields__.keys())
        return cls(**{k: v for k, v in data.items() if k in valid})


class DiscoveryAdapter(Protocol):
    """Stateless read-only adapter contract for public skill discovery."""

    name: str

    def search(
        self,
        source: Dict[str, Any],
        query: str,
        *,
        limit: int,
        timeout_s: float,
        max_bytes: int,
    ) -> List[ExternalCandidate]: ...


def validate_public_url(url: str, *, allowed_hosts: frozenset[str] = ALLOWED_PUBLIC_HOSTS) -> str:
    parsed = urlparse(url)
    if parsed.scheme != "https":
        raise BoundedHttpError(f"Only https:// URLs are permitted for discovery (got {parsed.scheme!r})")
    host = (parsed.hostname or "").lower()
    if host not in allowed_hosts:
        raise BoundedHttpError(f"Host {host!r} is not in allowlisted public discovery hosts")
    return url


def bounded_get_bytes(
    url: str,
    *,
    timeout_s: float = 10.0,
    max_bytes: int = 262144,
    headers: Optional[Dict[str, str]] = None,
    params: Optional[Dict[str, Any]] = None,
) -> bytes:
    """Perform a read-only HTTPS GET returning raw bytes with strict host and byte-cap enforcement."""
    validate_public_url(url)
    req_headers = {"User-Agent": "SkillFoundry/2.0 (read-only-discovery)"}
    if headers:
        req_headers.update(headers)

    buf = bytearray()
    with httpx.Client(timeout=timeout_s, follow_redirects=False) as client:
        with client.stream("GET", url, headers=req_headers, params=params) as resp:
            if resp.status_code == 403 and resp.headers.get("x-ratelimit-remaining") == "0":
                raise DiscoveryAdapterError("Public API rate limit exceeded (try again later or set GITHUB_TOKEN)")
            if resp.status_code >= 400:
                raise DiscoveryAdapterError(f"HTTP {resp.status_code} from {urlparse(url).hostname}")
            cl = resp.headers.get("content-length")
            if cl and cl.isdigit() and int(cl) > max_bytes:
                raise BoundedHttpError(f"Response Content-Length {cl} exceeds limit {max_bytes} bytes")
            for chunk in resp.iter_bytes():
                buf.extend(chunk)
                if len(buf) > max_bytes:
                    raise BoundedHttpError(f"Streamed response exceeded {max_bytes} byte cap")
    return bytes(buf)


def bounded_get_json(
    url: str,
    *,
    timeout_s: float = 10.0,
    max_bytes: int = 524288,
    headers: Optional[Dict[str, str]] = None,
    params: Optional[Dict[str, Any]] = None,
) -> Any:
    """Perform a read-only HTTPS GET with strict allowlisted host and byte-cap enforcement."""
    raw = bounded_get_bytes(url, timeout_s=timeout_s, max_bytes=max_bytes, headers=headers, params=params)
    try:
        return json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise DiscoveryAdapterError(f"Invalid JSON payload: {exc}") from exc
