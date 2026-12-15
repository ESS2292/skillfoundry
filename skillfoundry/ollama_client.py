"""Lightweight Ollama HTTP client with strict keep_alive memory control."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import httpx

from skillfoundry.config import FoundryConfig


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
        resp = self._client().post(
            f"{self.base_url}/api/embed",
            json=payload,
            timeout=self.cfg.embed_timeout_s,
        )
        resp.raise_for_status()
        data = resp.json()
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
        resp = self._client().post(
            f"{self.base_url}/api/chat",
            json=payload,
            timeout=timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        msg = data.get("message") or {}
        content = msg.get("content")
        if not isinstance(content, str):
            raise RuntimeError(f"Unexpected /api/chat response: {data!r}")
        return content

    def is_available(self) -> bool:
        try:
            with httpx.Client(timeout=2.5) as client:
                r = client.get(f"{self.base_url}/api/tags")
                return r.status_code == 200
        except Exception:
            return False
