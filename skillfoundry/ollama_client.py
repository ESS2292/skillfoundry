"""Lightweight Ollama HTTP client with strict keep_alive memory control."""
from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

import httpx

from skillfoundry.config import FoundryConfig

_FAILURE_COOLDOWN_S = 15.0
_ENDPOINT_DOWN_UNTIL: Dict[str, float] = {}


def reset_circuit_breaker(url: Optional[str] = None) -> None:
    """Clear cached connection-failure cooldown state (useful after recovery or in tests)."""
    if url is None:
        _ENDPOINT_DOWN_UNTIL.clear()
    else:
        _ENDPOINT_DOWN_UNTIL.pop(_normalize_windows_loopback(url), None)


def _normalize_windows_loopback(url: str) -> str:
    """Avoid Windows 2s IPv6 [::1] SYN fallback delay when Ollama binds IPv4 127.0.0.1."""
    clean = url.rstrip("/")
    if clean.startswith("http://localhost:"):
        return "http://127.0.0.1:" + clean[len("http://localhost:") :]
    if clean == "http://localhost":
        return "http://127.0.0.1"
    if clean.startswith("https://localhost:"):
        return "https://127.0.0.1:" + clean[len("https://localhost:") :]
    return clean


class OllamaClient:
    """Sync HTTP client for Ollama /api/embed and /api/chat with explicit keep_alive and TCP pooling."""

    def __init__(self, cfg: FoundryConfig) -> None:
        self.cfg = cfg
        self.base_url = _normalize_windows_loopback(cfg.ollama_host)
        self._http: Optional[httpx.Client] = None

    def _client(self) -> httpx.Client:
        if self._http is None or self._http.is_closed:
            max_to = max(float(self.cfg.embed_timeout_s), float(self.cfg.judge_timeout_s), 5.0)
            self._http = httpx.Client(timeout=max_to)
        return self._http

    def close(self) -> None:
        if self._http is not None and not self._http.is_closed:
            self._http.close()

    def embed(
        self,
        text: str,
        *,
        model: Optional[str] = None,
        keep_alive: Optional[str] = None,
    ) -> List[float]:
        vecs = self.embed_batch([text], model=model, keep_alive=keep_alive)
        if not vecs:
            raise RuntimeError("Ollama returned empty embeddings")
        return vecs[0]

    def _check_circuit(self) -> None:
        down_until = _ENDPOINT_DOWN_UNTIL.get(self.base_url)
        if down_until is not None and time.monotonic() < down_until:
            raise ConnectionError(f"Ollama endpoint {self.base_url} in cooldown after recent connection failure")

    def _post_json(self, path: str, payload: Dict[str, Any], timeout: float) -> Dict[str, Any]:
        self._check_circuit()
        try:
            resp = self._client().post(f"{self.base_url}{path}", json=payload, timeout=timeout)
            resp.raise_for_status()
        except (httpx.ConnectError, httpx.ConnectTimeout, OSError):
            _ENDPOINT_DOWN_UNTIL[self.base_url] = time.monotonic() + _FAILURE_COOLDOWN_S
            raise
        _ENDPOINT_DOWN_UNTIL.pop(self.base_url, None)
        return resp.json()

    def embed_batch(
        self,
        texts: List[str],
        *,
        model: Optional[str] = None,
        keep_alive: Optional[str] = None,
    ) -> List[List[float]]:
        if not texts:
            return []
        payload: Dict[str, Any] = {
            "model": model or self.cfg.embed_model,
            "input": texts,
            "keep_alive": keep_alive if keep_alive is not None else self.cfg.embed_keep_alive,
        }
        data = self._post_json("/api/embed", payload, timeout=self.cfg.embed_timeout_s)
        embeddings = data.get("embeddings")
        if not isinstance(embeddings, list) or len(embeddings) != len(texts):
            raise RuntimeError(f"Unexpected /api/embed response shape: keys={list(data.keys())}")
        return [[float(x) for x in vec] for vec in embeddings]

    def chat(
        self,
        messages: List[Dict[str, str]],
        *,
        model: Optional[str] = None,
        keep_alive: Optional[str] = None,
        timeout_s: Optional[float] = None,
        json_mode: bool = False,
        temperature: float = 0.1,
    ) -> str:
        payload: Dict[str, Any] = {
            "model": model or self.cfg.judge_model,
            "messages": messages,
            "stream": False,
            "think": False,
            "keep_alive": keep_alive if keep_alive is not None else self.cfg.judge_keep_alive,
            "options": {
                "temperature": temperature,
                "num_ctx": 2048,
                "num_predict": 450,
            },
        }
        if json_mode:
            payload["format"] = "json"
        timeout = timeout_s if timeout_s is not None else self.cfg.judge_timeout_s
        data = self._post_json("/api/chat", payload, timeout=timeout)
        msg = data.get("message") or {}
        content = msg.get("content")
        if not isinstance(content, str):
            raise RuntimeError(f"Unexpected /api/chat response: {data!r}")
        return content

    def is_available(self) -> bool:
        try:
            with httpx.Client(timeout=2.5) as client:
                r = client.get(f"{self.base_url}/api/tags")
                if r.status_code == 200:
                    _ENDPOINT_DOWN_UNTIL.pop(self.base_url, None)
                    return True
                return False
        except Exception:
            _ENDPOINT_DOWN_UNTIL[self.base_url] = time.monotonic() + _FAILURE_COOLDOWN_S
            return False
