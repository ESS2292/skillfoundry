"""Skill quality scoring and garbage classification (KEEP / EVOLVE / GARBAGE)."""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from skillfoundry.config import FoundryConfig
from skillfoundry.db import FoundryDB

_ACTION_RE = re.compile(
    r"(?im)(^\s*[-*]\s+|^\s*\d+\.\s+|```|^\s*#{2,3}\s+|\b(?:must|never|always|verify|check|run|avoid|step)\b)"
)
_STRICT_BOILERPLATE_RE = re.compile(
    r"(?i)(?:coming soon|lorem ipsum|fill this in|write instructions here|todo:\s*(?:add|write|fill|finish))"
)
_SHORT_STUB_TODO_RE = re.compile(r"(?i)\b(?:todo|tbd|placeholder)\b")


@dataclass
class SkillQualityScore:
    skill: str
    path: str
    score: int  # 0-100
    tier: str  # "keep" | "evolve" | "garbage"
    word_count: int
    token_est: int
    action_density: float
    reasons: List[str] = field(default_factory=list)
    duplicate_of: str | None = None
    duplicate_cosine: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class QualityReport:
    total_scored: int
    keep_count: int
    evolve_count: int
    garbage_count: int
    items: List[SkillQualityScore] = field(default_factory=list)

    def by_tier(self, tier: str) -> List[SkillQualityScore]:
        return [i for i in self.items if i.tier == tier]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_scored": self.total_scored,
            "keep_count": self.keep_count,
            "evolve_count": self.evolve_count,
            "garbage_count": self.garbage_count,
            "items": [i.to_dict() for i in self.items],
        }


def _score_single_skill(skill_row: Dict[str, Any], outcomes: Dict[str, int]) -> Tuple[int, int, float, List[str]]:
    path = Path(skill_row["canonical_path"])
    reasons: List[str] = []

    if not path.exists():
        return 0, 0, 0.0, ["missing SKILL.md on disk"]

    raw = path.read_text(encoding="utf-8", errors="replace").lstrip("\ufeff")
    # Split body after YAML frontmatter
    body = raw
    if raw.startswith("---"):
        parts = raw.split("---", 2)
        if len(parts) >= 3:
            body = parts[2]
    body_clean = body.strip()
    words = re.findall(r"\b\w+\b", body_clean)
    word_count = len(words)
    lines = [ln for ln in body_clean.splitlines() if ln.strip()]
    action_hits = len(_ACTION_RE.findall(body_clean))
    action_density = round(action_hits / max(1, len(lines)), 3)

    score = 60  # neutral baseline

    # 1. Substance / length check
    if word_count < 35:
        score -= 45
        reasons.append(f"stub body ({word_count} words)")
    elif word_count < 80:
        score -= 22
        reasons.append(f"very thin body ({word_count} words)")
    elif 150 <= word_count <= 2200:
        score += 15
    elif word_count > 4500:
        score -= 10
        reasons.append(f"bloated/oversized ({word_count} words — candidate to distill)")

    # 2. Actionability (concrete rules, steps, code blocks, headings)
    has_headings = bool(re.search(r"(?m)^#{1,3}\s+", body_clean))
    has_lists_or_code = bool(re.search(r"(?m)(^\s*[-*]\s+|^\s*\d+\.\s+|```)", body_clean))
    if not has_lists_or_code and word_count < 250:
        score -= 20
        reasons.append("no concrete steps, lists, or code examples")
    elif has_headings and has_lists_or_code and action_density >= 0.20:
        score += 15
    elif action_density < 0.08:
        score -= 12
        reasons.append(f"low actionable rule density ({action_density})")

    # 3. Boilerplate / placeholder / lint penalties (avoid false positives on rich skills warning against TODOs)
    if _STRICT_BOILERPLATE_RE.search(body_clean) or (word_count < 150 and _SHORT_STUB_TODO_RE.search(body_clean)):
        score -= 30
        reasons.append("contains unfinished placeholder/TODO boilerplate")

    desc = (skill_row.get("description") or "").strip()
    if len(desc) < 20:
        score -= 15
        reasons.append("missing or trivial description")
    elif len(desc) >= 45:
        score += 8

    lint_findings = skill_row.get("lint_findings") or []
    for f in lint_findings:
        sev = f.get("severity")
        if sev == "high":
            score -= 35
            reasons.append(f"security/lint alert: {f.get('code')}")
        elif sev == "warning":
            score -= 8
            reasons.append(f"lint warning: {f.get('code')}")

    # 4. Behavioral evidence (if present)
    worked = outcomes.get("worked", 0)
    wrong = outcomes.get("wrong_match", 0)
    failed = outcomes.get("used_and_failed", 0)
    if worked >= 3 and failed == 0:
        score += 10
    if wrong >= 4 and worked == 0:
        score -= 25
        reasons.append(f"chronic wrong_match spam ({wrong}x, 0 wins)")
    if failed >= 4 and worked == 0:
        score -= 15
        reasons.append(f"chronic failures ({failed}x, 0 wins)")

    score = max(0, min(100, score))
    return score, word_count, action_density, reasons


def build_protected_skill_set(
    cfg: FoundryConfig,
    outcomes_by_skill: Dict[str, Dict[str, int]],
    extra_protected: set[str] | None = None,
) -> set[str]:
    """Single canonical lowercase protection set shared by quality scoring, cull preview, and cull execution."""
    prot = {p.strip().lower() for p in (cfg.protected_skills or []) if p and p.strip()}
    if extra_protected:
        prot |= {p.strip().lower() for p in extra_protected if p and p.strip()}
    prot.add("skillfoundry")
    for sname, oc in (outcomes_by_skill or {}).items():
        if int(oc.get("worked", 0)) >= 1 and int(oc.get("used_and_failed", 0)) == 0:
            prot.add(sname.strip().lower())
    return prot


def _mark_inferior_near_duplicates(
    items: List[SkillQualityScore],
    skills_by_name: Dict[str, Dict[str, Any]],
    *,
    near_dupe_cosine: float = 0.94,
    protected_lower: set[str] | None = None,
) -> None:
    """Flag inferior twins in >=0.94 cosine pairs as redundant garbage (keeps the stronger canonical skill)."""
    prot = protected_lower or set()
    embedded_items = [it for it in items if skills_by_name[it.skill].get("embedding_vec")]
    if len(embedded_items) < 2:
        return

    dim = len(skills_by_name[embedded_items[0].skill]["embedding_vec"])
    embedded_items = [
        it for it in embedded_items if len(skills_by_name[it.skill]["embedding_vec"]) == dim
    ]
    if len(embedded_items) < 2:
        return

    mat = np.asarray(
        [skills_by_name[it.skill]["embedding_vec"] for it in embedded_items], dtype=np.float32
    )
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    mat = mat / norms
    sim = mat @ mat.T
    np.fill_diagonal(sim, 0.0)

    pairs = np.argwhere(np.triu(sim, k=1) >= near_dupe_cosine)
    scored_pairs = sorted(
        ((float(sim[int(i), int(j)]), int(i), int(j)) for i, j in pairs),
        reverse=True,
    )

    for cos_val, i, j in scored_pairs:
        a = embedded_items[i]
        b = embedded_items[j]
        if a.duplicate_of or b.duplicate_of:
            continue

        def _rank(it: SkillQualityScore) -> Tuple[int, int, int, int, int]:
            is_prot = 1 if it.skill.lower() in prot else 0
            parts = it.skill.split("-")
            has_doubled_prefix = 1 if (len(parts) >= 2 and parts[0] == parts[1]) else 0
            return (is_prot, -has_doubled_prefix, it.score, -len(it.skill), it.word_count)

        winner, loser = (a, b) if _rank(a) >= _rank(b) else (b, a)
        if loser.skill.lower() in prot:
            continue
        loser.duplicate_of = winner.skill
        loser.duplicate_cosine = round(cos_val, 4)
        loser.score = min(loser.score, 25)
        loser.tier = "garbage"
        loser.reasons.append(f"redundant near-duplicate of `{winner.skill}` (cos={cos_val:.4f})")


def score_all_skills(
    db: FoundryDB,
    cfg: FoundryConfig,
    *,
    protected_skills: set[str] | None = None,
    near_dupe_cosine: float = 0.94,
    garbage_threshold: int = 39,
    keep_threshold: int = 75,
) -> QualityReport:
    """Score every indexed skill into KEEP (75+), EVOLVE (40-74), or GARBAGE (<=39 or redundant duplicate)."""
    skills = db.list_all_skills(include_embeddings=True)
    skills_by_name = {s["name"]: s for s in skills}
    outcomes = db.get_current_version_outcomes()
    prot_lower = build_protected_skill_set(cfg, outcomes, extra_protected=protected_skills)

    items: List[SkillQualityScore] = []
    for s in skills:
        name = s["name"]
        oc = outcomes.get(name, {"worked": 0, "wrong_match": 0, "used_and_failed": 0})
        sc, wc, ad, reasons = _score_single_skill(s, oc)
        if name.lower() in prot_lower:
            tier = "keep" if sc >= keep_threshold else "evolve"
        elif sc <= garbage_threshold:
            tier = "garbage"
        elif sc >= keep_threshold:
            tier = "keep"
        else:
            tier = "evolve"

        items.append(
            SkillQualityScore(
                skill=name,
                path=s["canonical_path"],
                score=sc,
                tier=tier,
                word_count=wc,
                token_est=int(s["token_est"]),
                action_density=ad,
                reasons=reasons,
            )
        )

    _mark_inferior_near_duplicates(
        items,
        skills_by_name,
        near_dupe_cosine=near_dupe_cosine,
        protected_lower=prot_lower,
    )

    items.sort(key=lambda x: ({"garbage": 0, "evolve": 1, "keep": 2}[x.tier], x.score, x.skill))
    return QualityReport(
        total_scored=len(items),
        keep_count=sum(1 for i in items if i.tier == "keep"),
        evolve_count=sum(1 for i in items if i.tier == "evolve"),
        garbage_count=sum(1 for i in items if i.tier == "garbage"),
        items=items,
    )


def render_quality_markdown(report: QualityReport, *, max_per_tier: int = 35) -> str:
    garbage = report.by_tier("garbage")
    evolve = report.by_tier("evolve")
    keep = report.by_tier("keep")

    lines = [
        "# SkillFoundry Quality & Garbage Audit",
        "",
        f"- **Total scored:** {report.total_scored}",
        f"- **KEEP (75–100, strong — still eligible for proactive sharpening):** {report.keep_count}",
        f"- **EVOLVE (40–74, prime proactive SkillOpt-Sleep candidates):** {report.evolve_count}",
        f"- **GARBAGE (<=39 or redundant near-duplicate — purge candidates):** {report.garbage_count}",
        "",
        "## GARBAGE Candidates (`skillfoundry cull --delete` to purge with git checkpoint)",
    ]
    if not garbage:
        lines.append("- None detected!")
    else:
        for item in garbage[:max_per_tier]:
            why = "; ".join(item.reasons) or "low quality score"
            lines.append(f"- `{item.skill}` (score={item.score}, {item.word_count}w) — {why}")
        if len(garbage) > max_per_tier:
            lines.append(f"- *...and {len(garbage) - max_per_tier} more garbage candidates*")

    lines.append("")
    lines.append("## Top Proactive EVOLVE Candidates (Whether Succeeding or Failing)")
    for item in evolve[:max_per_tier]:
        why = "; ".join(item.reasons) or "room to sharpen & distill"
        lines.append(f"- `{item.skill}` (score={item.score}, {item.word_count}w) — {why}")
    if len(evolve) > max_per_tier:
        lines.append(f"- *...and {len(evolve) - max_per_tier} more evolvable skills*")

    return "\n".join(lines) + "\n"
