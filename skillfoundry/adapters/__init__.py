"""Code-owned discovery adapter registry."""
from __future__ import annotations

from typing import Dict

from skillfoundry.adapters.base import DiscoveryAdapter
from skillfoundry.adapters.github import GitHubRepoCatalogAdapter, GitHubSearchAdapter
from skillfoundry.adapters.local_dir import LocalDirectoryDiscoveryAdapter

ADAPTER_REGISTRY: Dict[str, DiscoveryAdapter] = {
    GitHubSearchAdapter.name: GitHubSearchAdapter(),
    GitHubRepoCatalogAdapter.name: GitHubRepoCatalogAdapter(),
    LocalDirectoryDiscoveryAdapter.name: LocalDirectoryDiscoveryAdapter(),
}

__all__ = [
    "ADAPTER_REGISTRY",
    "DiscoveryAdapter",
    "GitHubSearchAdapter",
    "GitHubRepoCatalogAdapter",
    "LocalDirectoryDiscoveryAdapter",
]
