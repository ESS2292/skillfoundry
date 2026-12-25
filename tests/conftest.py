"""Shared pytest fixtures for SkillFoundry."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any, Dict, List

import pytest

from skillfoundry.config import FoundryConfig


def deterministic_embed(text: str, dim: int = 32) -> List[float]:
    """Deterministic unit-normalized bag-of-tokens embedding for offline unit tests."""
    vec = [0.0] * dim
    tokens = [t.strip(".,:;!?()[]{}\"'`#*-").lower() for t in text.split()]
    tokens = [t for t in tokens if len(t) >= 2]
    if not tokens:
        vec[0] = 1.0
        return vec
    for tok in tokens:
        digest = hashlib.sha256(tok.encode("utf-8")).digest()
        idx = int.from_bytes(digest[:2], "little") % dim
        sign = 1.0 if (digest[2] & 1) == 0 else -1.0
        vec[idx] += sign
        # Also hash 3-char prefixes for mild semantic overlap
        if len(tok) >= 4:
            pdig = hashlib.sha256(tok[:4].encode("utf-8")).digest()
            pidx = int.from_bytes(pdig[:2], "little") % dim
            vec[pidx] += 0.35 if (pdig[2] & 1) == 0 else -0.35
    norm = math.sqrt(sum(x * x for x in vec))
    if norm == 0.0:
        vec[0] = 1.0
        return vec
    return [x / norm for x in vec]


class FakeOllamaClient:
    """In-memory mock Ollama client for fast deterministic tests."""

    def __init__(
        self,
        *,
        fail_embed: bool = False,
        fail_chat: bool = False,
        chat_response: str | None = None,
        dim: int = 32,
    ) -> None:
        self.fail_embed = fail_embed
        self.fail_chat = fail_chat
        self.chat_response = chat_response
        self.dim = dim
        self.embed_calls: List[str] = []
        self.chat_calls: List[Dict[str, Any]] = []

    def embed(self, text: str, *, model: str | None = None, keep_alive: str | None = None) -> List[float]:
        self.embed_calls.append(text)
        if self.fail_embed:
            raise ConnectionError("Ollama unavailable (mock)")
        return deterministic_embed(text, dim=self.dim)

    def embed_batch(
        self, texts: List[str], *, model: str | None = None, keep_alive: str | None = None
    ) -> List[List[float]]:
        return [self.embed(t, model=model, keep_alive=keep_alive) for t in texts]

    def chat(
        self,
        messages: List[Dict[str, str]],
        *,
        model: str | None = None,
        keep_alive: str | None = None,
        timeout_s: float | None = None,
        json_mode: bool = False,
    ) -> str:
        self.chat_calls.append(
            {
                "messages": messages,
                "model": model,
                "keep_alive": keep_alive,
                "json_mode": json_mode,
            }
        )
        if self.fail_chat:
            raise TimeoutError("Ollama chat timed out (mock)")
        if self.chat_response is not None:
            return self.chat_response
        return '{"evaluations": [], "pick": null, "reason": "No skill fits"}'


def write_skill(root: Path, folder_name: str, content: str, extra_files: Dict[str, str] | None = None) -> Path:
    d = root / folder_name
    d.mkdir(parents=True, exist_ok=True)
    skill_md = d / "SKILL.md"
    skill_md.write_text(content, encoding="utf-8")
    for rel, body in (extra_files or {}).items():
        p = d / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(body, encoding="utf-8")
    return skill_md


@pytest.fixture(autouse=True)
def _legacy_unit_test_approval_opt_out(monkeypatch: pytest.MonkeyPatch) -> None:
    """Allow legacy unit tests predating default-on HMAC approval tokens to exercise unrelated logic.

    Tests in test_rev5_recovery_and_evidence.py explicitly delete/enable this env var to verify default-on behavior.
    """
    monkeypatch.setenv("SKILLFOUNDRY_REQUIRE_APPROVAL_TOKEN", "0")


@pytest.fixture
def tmp_foundry(tmp_path: Path) -> FoundryConfig:
    """Isolated SkillFoundry config backed by a temp directory."""
    claude_dir = tmp_path / "claude_skills"
    agents_dir = tmp_path / "agents_skills"
    home = tmp_path / "foundry_home"
    claude_dir.mkdir()
    agents_dir.mkdir()
    return FoundryConfig(
        home_dir=str(home),
        skill_roots=[str(claude_dir), str(agents_dir)],
        vault_dir=str(home / "vault"),
        pre_archive_dir=str(home / "pre-archive"),
        staging_dir=str(home / "staging"),
        backups_dir=str(home / "backups"),
        db_path=str(home / "foundry.db"),
        pinned_core_dir=str(home / "pinned"),
    )
