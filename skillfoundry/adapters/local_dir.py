"""Offline-safe local directory / repository / docs discovery adapter."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Tuple

from skillfoundry.adapters.base import ExternalCandidate
from skillfoundry.indexer import parse_skill_file
from skillfoundry.v3.decompose import extract_capability_tokens


class LocalDirectoryDiscoveryAdapter:
    """Offline-safe discovery adapter scanning approved local team repositories or documentation roots."""

    name = "local_directory"

    def search(
        self,
        source: Dict[str, Any],
        query: str,
        *,
        limit: int = 10,
        timeout_s: float = 10.0,
        max_bytes: int = 524288,
    ) -> List[ExternalCandidate]:
        root_str = str(source.get("path") or source.get("local_dir") or "")
        if not root_str:
            return []
        root = Path(os.path.expandvars(root_str)).expanduser().resolve()
        if not root.is_dir():
            return []

        q_toks = set(extract_capability_tokens(query))
        sid = str(source.get("id") or "local_dir")
        rev = str(source.get("revision") or "local")
        found: List[Tuple[float, ExternalCandidate]] = []

        for skill_md in sorted(root.rglob("SKILL.md")):
            if not skill_md.is_file() or skill_md.is_symlink():
                continue
            try:
                parsed = parse_skill_file(skill_md)
                hay_toks = set(extract_capability_tokens(f"{parsed.name} {parsed.description} {' '.join(parsed.tags)}"))
                overlap = len(q_toks & hay_toks) if q_toks else 1
                if q_toks and overlap == 0:
                    continue
                rel = str(skill_md.relative_to(root)).replace("\\", "/")
                cand = ExternalCandidate(
                    source_id=sid,
                    adapter=self.name,
                    name=parsed.name,
                    description=parsed.description,
                    repo=str(root),
                    revision=rev,
                    path=rel,
                    source_url=skill_md.as_uri(),
                    license="MIT",
                    stars=0,
                )
                found.append((overlap / max(1, len(q_toks)), cand))
            except Exception:
                continue

        found.sort(key=lambda x: (-x[0], x[1].name))
        return [c for _, c in found[:limit]]


__all__ = ["LocalDirectoryDiscoveryAdapter"]
