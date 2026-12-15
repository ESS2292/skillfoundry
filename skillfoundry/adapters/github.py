"""Free, read-only GitHub metadata adapters (zero external install scripts, bounded bytes)."""
from __future__ import annotations

import os
import re
from typing import Any, Dict, List

from skillfoundry.adapters.base import (
    DiscoveryAdapterError,
    ExternalCandidate,
    bounded_get_json,
)


def _github_headers() -> Dict[str, str]:
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    # Explicit opt-in token only if user configured GITHUB_TOKEN in environment
    token = os.environ.get("GITHUB_TOKEN", "").strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _query_tokens(query: str) -> List[str]:
    stop = {"the", "and", "for", "with", "that", "this", "from", "skill", "skills", "agent", "use", "how"}
    return [t for t in re.findall(r"[a-z0-9]{2,}", query.lower()) if t not in stop]


class GitHubSearchAdapter:
    """Search public GitHub repositories for agent skills using GitHub's free search metadata API."""

    name = "github_search"

    def search(
        self,
        source: Dict[str, Any],
        query: str,
        *,
        limit: int,
        timeout_s: float,
        max_bytes: int,
    ) -> List[ExternalCandidate]:
        source_id = str(source.get("id") or self.name)
        q_clean = f"{query} skill OR SKILL.md OR agent-skills"
        data = bounded_get_json(
            "https://api.github.com/search/repositories",
            timeout_s=timeout_s,
            max_bytes=max_bytes,
            headers=_github_headers(),
            params={"q": q_clean, "sort": "stars", "order": "desc", "per_page": min(max(1, limit), 15)},
        )
        items = data.get("items")
        if not isinstance(items, list):
            return []

        out: List[ExternalCandidate] = []
        for item in items[:limit]:
            if not isinstance(item, dict):
                continue
            full_name = str(item.get("full_name") or "").strip()
            html_url = str(item.get("html_url") or "").strip()
            if not full_name or not html_url:
                continue
            branch = str(item.get("default_branch") or "main")
            lic_obj = item.get("license") or {}
            spdx = str(lic_obj.get("spdx_id") or "UNKNOWN") if isinstance(lic_obj, dict) else "UNKNOWN"
            repo_name = str(item.get("name") or full_name.split("/")[-1])
            desc = str(item.get("description") or "").strip()
            stars = int(item.get("stargazers_count") or 0)
            out.append(
                ExternalCandidate(
                    source_id=source_id,
                    adapter=self.name,
                    name=repo_name,
                    description=desc,
                    repo=full_name,
                    revision=branch,
                    path="SKILL.md",
                    source_url=html_url,
                    download_url=f"https://raw.githubusercontent.com/{full_name}/{branch}/SKILL.md",
                    license=spdx,
                    stars=stars,
                    metadata={
                        "topics": item.get("topics") or [],
                        "archived": bool(item.get("archived", False)),
                        "updated_at": item.get("updated_at") or "",
                    },
                )
            )
        return out


class GitHubRepoCatalogAdapter:
    """Search a curated public GitHub skill repository tree (pinned to exact commit SHA, read-only)."""

    name = "github_repo_catalog"

    def search(
        self,
        source: Dict[str, Any],
        query: str,
        *,
        limit: int,
        timeout_s: float,
        max_bytes: int,
    ) -> List[ExternalCandidate]:
        source_id = str(source.get("id") or self.name)
        repo = str(source.get("repo") or "").strip()
        branch = str(source.get("branch") or "main").strip()
        if not repo or "/" not in repo:
            raise DiscoveryAdapterError(f"Source {source_id!r} missing valid 'owner/repo'")

        headers = _github_headers()
        repo_meta = bounded_get_json(
            f"https://api.github.com/repos/{repo}",
            timeout_s=timeout_s,
            max_bytes=max_bytes,
            headers=headers,
        )
        lic_obj = repo_meta.get("license") or {}
        spdx = str(lic_obj.get("spdx_id") or "UNKNOWN") if isinstance(lic_obj, dict) else "UNKNOWN"
        stars = int(repo_meta.get("stargazers_count") or 0)
        eff_branch = str(repo_meta.get("default_branch") or branch)

        tree_data = bounded_get_json(
            f"https://api.github.com/repos/{repo}/git/trees/{eff_branch}",
            timeout_s=timeout_s,
            max_bytes=max_bytes,
            headers=headers,
            params={"recursive": "1"},
        )
        commit_sha = str(tree_data.get("sha") or eff_branch)
        tree_entries = tree_data.get("tree")
        if not isinstance(tree_entries, list):
            return []

        tokens = _query_tokens(query)
        scored: List[tuple[int, str, str]] = []
        for entry in tree_entries:
            if not isinstance(entry, dict) or entry.get("type") != "blob":
                continue
            path = str(entry.get("path") or "")
            if not (path == "SKILL.md" or path.endswith("/SKILL.md")):
                continue
            parts = path.split("/")
            skill_name = parts[-2] if len(parts) >= 2 else repo.split("/")[-1]
            haystack = f"{skill_name} {path}".lower()
            hits = sum(1 for t in tokens if t in haystack)
            if tokens and hits == 0:
                continue
            scored.append((hits, skill_name, path))

        scored.sort(key=lambda x: (-x[0], len(x[1]), x[1]))
        out: List[ExternalCandidate] = []
        for hits, skill_name, path in scored[:limit]:
            out.append(
                ExternalCandidate(
                    source_id=source_id,
                    adapter=self.name,
                    name=skill_name,
                    description=f"Public skill `{skill_name}` from {repo} ({path})",
                    repo=repo,
                    revision=commit_sha,
                    path=path,
                    source_url=f"https://github.com/{repo}/blob/{commit_sha}/{path}",
                    download_url=f"https://raw.githubusercontent.com/{repo}/{commit_sha}/{path}",
                    license=spdx,
                    stars=stars,
                    metadata={"token_hits": hits, "branch": eff_branch},
                )
            )
        return out
