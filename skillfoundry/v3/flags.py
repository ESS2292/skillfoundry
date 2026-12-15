"""Opt-in v3 feature flags, policy digest, and active catalog digest."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

from skillfoundry.config import FoundryConfig
from skillfoundry.v3.identity import canonical_sha256

_DEFAULTS_PATH = Path(__file__).resolve().parent / "contracts" / "v3.defaults.json"
DEFAULT_V3_FLAGS: Dict[str, Any] = json.loads(_DEFAULTS_PATH.read_text(encoding="utf-8"))


def get_v3_flags(cfg: Optional[FoundryConfig] = None, overrides: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Return effective v3 flags, defaulting strictly to mode='off' and every boolean False."""
    flags = dict(DEFAULT_V3_FLAGS)
    if cfg is not None:
        cfg_v3 = getattr(cfg, "v3", None)
        if isinstance(cfg_v3, dict):
            for k, v in cfg_v3.items():
                if k in flags:
                    flags[k] = v
    env_mode = os.environ.get("SKILLFOUNDRY_V3_MODE", "").strip().lower()
    if env_mode in ("off", "shadow", "active"):
        flags["mode"] = env_mode
        if env_mode != "off":
            flags["enabled"] = True
    if overrides:
        for k, v in overrides.items():
            if k in flags:
                flags[k] = v
    # Hard safety invariant: automatic promotion remains disabled
    flags["auto_promote"] = False
    return flags


def compute_policy_sha(cfg: FoundryConfig, flags: Optional[Dict[str, Any]] = None) -> str:
    """Compute canonical 64-hex SHA-256 over effective trust, routing, and evaluation policy."""
    eff = get_v3_flags(cfg, flags)
    policy_doc = {
        "policy_version": eff.get("policy_version", "sf3.1"),
        "route_min": float(eff.get("route_min", 0.64)),
        "judge_skip_cosine": float(eff.get("judge_skip_cosine", 0.80)),
        "judge_skip_margin": float(eff.get("judge_skip_margin", 0.14)),
        "judge_min_fit": int(eff.get("judge_min_fit", 7)),
        "default_budget_tokens": int(eff.get("default_budget_tokens", 8000)),
        "max_skills": int(eff.get("max_skills", 3)),
        "max_search_states": int(eff.get("max_search_states", 512)),
        "auto_promote": False,
        "allow_paid": bool(eff.get("allow_paid", False)),
        "allowed_licenses": sorted(x.upper() for x in cfg.acquisition_allowed_licenses),
        "blocked_licenses": sorted(x.upper() for x in cfg.acquisition_blocked_licenses),
        "allow_scripts_without_review": bool(cfg.acquisition_allow_scripts_without_review),
        "protected_skills": sorted(x.lower() for x in cfg.protected_skills),
    }
    return canonical_sha256(policy_doc)


def compute_catalog_sha(active_rows: Sequence[Dict[str, Any]]) -> str:
    """Compute canonical 64-hex SHA-256 over sorted active (skill, version, package_sha/content_hash)."""
    normalized = sorted(
        (
            {
                "skill": str(r.get("skill") or r.get("name")),
                "version": int(r.get("version") or 1),
                "package_sha": str(r.get("package_sha") or r.get("content_hash") or ""),
            }
            for r in active_rows
        ),
        key=lambda item: item["skill"],
    )
    return canonical_sha256(normalized)
