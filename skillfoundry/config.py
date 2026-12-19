"""Configuration management for SkillFoundry."""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List


def _expand(path_str: str) -> Path:
    return Path(os.path.expandvars(path_str)).expanduser().resolve()


@dataclass
class FoundryConfig:
    """All runtime paths, model selections, and safety thresholds for SkillFoundry."""

    home_dir: str = "~/.skillfoundry"
    # Original source of truth (.claude/skills) wins exact-name ties over secondary roots.
    skill_roots: List[str] = field(
        default_factory=lambda: [
            "~/.claude/skills",
            "~/.agents/skills",
        ]
    )
    vault_dir: str = "~/.skillfoundry/vault"
    pre_archive_dir: str = "~/.skillfoundry/pre-archive"
    quarantine_dir: str = "~/.skillfoundry/quarantine"
    staging_dir: str = "~/.skillfoundry/staging"
    backups_dir: str = "~/.skillfoundry/backups"
    db_path: str = "~/.skillfoundry/foundry.db"
    pinned_core_dir: str = "~/.skillfoundry/pinned"

    # Local Ollama stack ($0 default, tuned for 16 GB RAM multitasking)
    ollama_host: str = "http://localhost:11434"
    embed_model: str = "nomic-embed-text"
    embed_keep_alive: str = "60s"
    embed_timeout_s: float = 30.0

    # Daytime reasoning judge (confidence-gated + immediate RAM release)
    judge_enabled: bool = True
    judge_provider: str = "ollama"  # "ollama" | "openai_compatible"
    judge_model: str = "gemma4:e2b"
    judge_keep_alive: str = "0"
    judge_timeout_s: float = 60.0
    judge_top_n: int = 5
    # Skip LLM judge when hybrid top-1 score AND margin over #2 exceed thresholds
    judge_skip_min_cosine: float = 0.80
    judge_skip_min_margin: float = 0.14
    judge_suggest_threshold: float = 6.5  # 1-10 scale from judge

    # Retrieval & anti-monotony knobs
    mmr_lambda_find: float = 0.72
    mmr_lambda_brainstorm: float = 0.45
    recency_window: int = 12
    recency_penalty: float = 0.14
    bayesian_max_boost: float = 0.05
    bayesian_min_samples: int = 3
    room_match_threshold: float = 0.58
    max_get_chars: int = 60000

    # Audit & two-tier evolution thresholds
    duplicate_cosine_threshold: float = 0.86
    garbage_near_dupe_cosine: float = 0.94
    garbage_score_threshold: int = 39
    cold_skill_days: int = 30
    wrong_match_min_count: int = 3
    wrong_match_min_rate: float = 0.45
    min_failures_for_sleep: int = 3
    golden_anchors_per_skill: int = 15
    # "all_evolvable" evolves succeeding & untested skills too (with synthetic stress tests);
    # "failures_only" restricts sleep strictly to skills with >= min_failures_for_sleep.
    evolve_policy: str = "all_evolvable"
    synthetic_tasks_per_skill: int = 6

    # Tier 2 SkillOpt-Sleep defaults ($0 local overnight via Ollama OpenAI-compatible API)
    sleep_backend: str = "ollama"  # "ollama" | "mock" | "claude" | "codex" | "openai_compatible"
    sleep_model: str = "qwen2.5-coder:7b"
    sleep_base_url: str = "http://localhost:11434/v1"
    sleep_api_key_env: str = "OLLAMA_API_KEY"
    sleep_max_skills_per_night: int = 3
    sleep_max_tokens_per_night: int = 60000
    sleep_edit_budget: int = 4
    sleep_gate_no_regression: bool = True
    # Phase F (SkillFoundry 2.0): Optional gated auto-promotion (off by default; human adopt is default)
    auto_promote_low_risk: bool = False
    protected_skills: List[str] = field(
        default_factory=lambda: [
            "skillfoundry",
            "brainstorming",
            "writing-plans",
            "principal-architect",
            "karpathy-guidelines",
            "test-driven-development",
            "systematic-debugging",
            "verification-before-completion",
            "code-review",
            "git-workflow-and-versioning",
            "security-discipline",
            "impeccable",
            "research",
        ]
    )

    exclude_dirs: List[str] = field(
        default_factory=lambda: [".trash", ".git", "node_modules", "__pycache__", ".venv"]
    )

    # Phase A (SkillFoundry 2.0): Bounded, free, read-only external discovery
    discovery_enabled: bool = True
    discovery_offline: bool = False
    discovery_cache_ttl_s: int = 3600
    discovery_timeout_s: float = 10.0
    discovery_max_candidates_per_source: int = 10
    discovery_max_total_candidates: int = 15
    discovery_max_response_bytes: int = 524288
    discovery_local_hit_threshold: float = 0.65
    # Phase B (SkillFoundry 2.0): Quarantine, package inspection & trust policy limits
    acquisition_max_files: int = 40
    acquisition_max_total_bytes: int = 1048576  # 1 MiB
    acquisition_max_file_bytes: int = 262144    # 256 KiB
    acquisition_max_depth: int = 5
    acquisition_allow_scripts_without_review: bool = False
    acquisition_allowed_licenses: List[str] = field(
        default_factory=lambda: [
            "MIT",
            "APACHE-2.0",
            "BSD-2-CLAUSE",
            "BSD-3-CLAUSE",
            "ISC",
            "MPL-2.0",
            "UNLICENSE",
            "CC0-1.0",
        ]
    )
    acquisition_blocked_licenses: List[str] = field(
        default_factory=lambda: ["AGPL-3.0", "GPL-3.0", "GPL-2.0", "PROPRIETARY", "NOASSERTION-RESTRICTED"]
    )
    discovery_sources: List[Dict[str, Any]] = field(
        default_factory=lambda: [
            {
                "id": "anthropic-skills",
                "adapter": "github_repo_catalog",
                "repo": "anthropics/skills",
                "branch": "main",
                "enabled": True,
                "label": "Anthropic Public Skills",
            },
            {
                "id": "akakika-skills",
                "adapter": "github_repo_catalog",
                "repo": "aka-kika/akakika-skills",
                "branch": "main",
                "enabled": True,
                "label": "Kika Curated Skills",
            },
            {
                "id": "github-skill-repos",
                "adapter": "github_search",
                "enabled": True,
                "label": "GitHub Public Agent Skills",
            },
        ]
    )
    # SkillFoundry 3.0 opt-in configuration block (all flags default off; auto_promote always false)
    v3: Dict[str, Any] = field(default_factory=dict)

    # Resolved Path helpers
    @property
    def home_path(self) -> Path:
        return _expand(self.home_dir)

    @property
    def resolved_skill_roots(self) -> List[Path]:
        return [_expand(r) for r in self.skill_roots]

    @property
    def vault_path(self) -> Path:
        return _expand(self.vault_dir)

    @property
    def pre_archive_path(self) -> Path:
        return _expand(self.pre_archive_dir)

    @property
    def quarantine_path(self) -> Path:
        return _expand(self.quarantine_dir)

    @property
    def staging_path(self) -> Path:
        return _expand(self.staging_dir)

    @property
    def backups_path(self) -> Path:
        return _expand(self.backups_dir)

    @property
    def db_file(self) -> Path:
        return _expand(self.db_path)

    @property
    def pinned_core_path(self) -> Path:
        return _expand(self.pinned_core_dir)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def save(self, path: Path | None = None) -> Path:
        target = path or (self.home_path / "config.json")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: Path | None = None) -> "FoundryConfig":
        cfg_path = path
        if cfg_path is None:
            env_cfg = os.environ.get("SKILLFOUNDRY_CONFIG")
            if env_cfg:
                cfg_path = _expand(env_cfg)
            else:
                env_home = os.environ.get("SKILLFOUNDRY_HOME", "~/.skillfoundry")
                cfg_path = _expand(env_home) / "config.json"

        data: Dict[str, Any] = {}
        if cfg_path.exists():
            raw = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
            if isinstance(raw, dict):
                valid = set(cls.__dataclass_fields__.keys())
                data = {k: v for k, v in raw.items() if k in valid}

        # Environment overrides (handy for MCP env blocks & tests)
        if os.environ.get("SKILLFOUNDRY_HOME"):
            home = os.environ["SKILLFOUNDRY_HOME"]
            data["home_dir"] = home
            data.setdefault("vault_dir", str(Path(home) / "vault"))
            data.setdefault("pre_archive_dir", str(Path(home) / "pre-archive"))
            data.setdefault("quarantine_dir", str(Path(home) / "quarantine"))
            data.setdefault("staging_dir", str(Path(home) / "staging"))
            data.setdefault("backups_dir", str(Path(home) / "backups"))
            data.setdefault("db_path", str(Path(home) / "foundry.db"))
            data.setdefault("pinned_core_dir", str(Path(home) / "pinned"))
        if os.environ.get("SKILLFOUNDRY_SKILLS_DIRS"):
            sep = ";" if ";" in os.environ["SKILLFOUNDRY_SKILLS_DIRS"] else ","
            roots = [p.strip() for p in os.environ["SKILLFOUNDRY_SKILLS_DIRS"].split(sep) if p.strip()]
            if roots:
                data["skill_roots"] = roots
        if os.environ.get("SKILLFOUNDRY_DB"):
            data["db_path"] = os.environ["SKILLFOUNDRY_DB"]
        if os.environ.get("OLLAMA_HOST"):
            data["ollama_host"] = os.environ["OLLAMA_HOST"]
        if os.environ.get("SKILLFOUNDRY_EMBED_MODEL"):
            data["embed_model"] = os.environ["SKILLFOUNDRY_EMBED_MODEL"]
        if os.environ.get("SKILLFOUNDRY_JUDGE_MODEL"):
            data["judge_model"] = os.environ["SKILLFOUNDRY_JUDGE_MODEL"]
        if os.environ.get("SKILLFOUNDRY_JUDGE_ENABLED"):
            data["judge_enabled"] = os.environ["SKILLFOUNDRY_JUDGE_ENABLED"].lower() not in (
                "0",
                "false",
                "off",
                "no",
            )
        if os.environ.get("SKILLFOUNDRY_SLEEP_MODEL"):
            data["sleep_model"] = os.environ["SKILLFOUNDRY_SLEEP_MODEL"]
        if os.environ.get("SKILLFOUNDRY_SLEEP_BACKEND"):
            data["sleep_backend"] = os.environ["SKILLFOUNDRY_SLEEP_BACKEND"]
        if os.environ.get("SKILLFOUNDRY_DISCOVERY_OFFLINE"):
            data["discovery_offline"] = os.environ["SKILLFOUNDRY_DISCOVERY_OFFLINE"].lower() in (
                "1",
                "true",
                "on",
                "yes",
            )
        if os.environ.get("SKILLFOUNDRY_DISCOVERY_ENABLED"):
            data["discovery_enabled"] = os.environ["SKILLFOUNDRY_DISCOVERY_ENABLED"].lower() not in (
                "0",
                "false",
                "off",
                "no",
            )

        return cls(**data)
