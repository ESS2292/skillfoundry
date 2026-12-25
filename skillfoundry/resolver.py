"""Phase D Unified Resolution Pipeline: Analyze -> Recall -> Compose -> Discover -> Acquire -> Create."""
from __future__ import annotations

import hashlib
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from skillfoundry.acquisition import acquire_candidate
from skillfoundry.adapters.base import DiscoveryAdapter
from skillfoundry.composition import compose_skills, skill_allowed_by_tools
from skillfoundry.config import FoundryConfig
from skillfoundry.creator import create_skill
from skillfoundry.db import FoundryDB
from skillfoundry.discovery import discover_skills
from skillfoundry.retrieval import find_skills

_TRIVIAL_TASK_RE = re.compile(
    r"(?i)^(?:what\s+time|hello|hi|hey|thanks|thank\s+you|ping|status|echo|pwd|ls|dir|date)\b"
)


@dataclass
class ResolutionResult:
    status: str  # LOCAL | COMPOSED | ACQUIRED | CREATED | PENDING_REVIEW | NO_SKILL_NEEDED | NO_MATCH | BLOCKED
    job_id: str
    intent: str
    skill_ids: List[str] = field(default_factory=list)
    versions: Dict[str, int] = field(default_factory=dict)
    reason: str = ""
    coverage: float = 0.0
    confidence: float = 0.0
    evidence: Dict[str, Any] = field(default_factory=dict)
    missing_requirements: List[str] = field(default_factory=list)
    policy_decisions: List[Dict[str, Any]] = field(default_factory=list)
    provenance: Dict[str, Any] = field(default_factory=dict)
    staged_candidate_id: Optional[str] = None
    staging_dir: Optional[str] = None
    run_id: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _analyze_intent(intent: str, constraints: Dict[str, Any]) -> Dict[str, Any]:
    text = (intent or "").strip()
    reqs = list(constraints.get("requirements") or [])
    words = re.findall(r"\b\w+\b", text)
    trivial = bool(_TRIVIAL_TASK_RE.match(text)) and len(words) <= 6 and not reqs
    return {
        "trivial_no_skill": trivial,
        "requirements": reqs,
        "offline": bool(constraints.get("offline", False)),
        "allow_discover": bool(constraints.get("allow_discover", True)),
        "allow_acquire": bool(constraints.get("allow_acquire", True)),
        "allow_create": bool(constraints.get("allow_create", True)),
        "promote": bool(constraints.get("promote", False)),
        "allow_review_override": bool(constraints.get("allow_review_override", False)),
        "token_budget": int(constraints.get("token_budget", 8000)),
        "min_local_confidence": float(constraints.get("min_local_confidence", 0.58)),
        "allowed_tools": [str(t).strip().lower() for t in (constraints.get("allowed_tools") or []) if str(t).strip()],
        "denied_tools": [str(t).strip().lower() for t in (constraints.get("denied_tools") or []) if str(t).strip()],
        "allowed_restricted": bool(constraints.get("allowed_tools_restricted", False)),
    }


def _calibrated_local_confidence(top: Dict[str, Any], retrieval_mode: str, judged: bool) -> float:
    """Calibrate confidence from retrieval evidence + post-version outcomes (never judge 1-10 alone)."""
    cos = float(top.get("cosine_score") or 0.0)
    bm25 = float(top.get("bm25_score") or 0.0)
    oc = top.get("outcomes") or {}
    worked = int(oc.get("worked", 0))
    wrong = int(oc.get("wrong_match", 0))
    failed = int(oc.get("used_and_failed", 0))

    base = cos if retrieval_mode == "hybrid_rrf" else min(0.85, bm25 / 5.0)
    if judged and "judge_fit" in top:
        j_norm = float(top["judge_fit"]) / 10.0
        base = 0.65 * base + 0.35 * j_norm
    # Outcome calibration
    total = worked + wrong + failed
    if total >= 2:
        win_ratio = worked / total
        base = base * (0.85 + 0.25 * win_ratio) - (wrong / total) * 0.15
    return round(max(0.0, min(1.0, base)), 4)


def _skill_fits_budget(row: Dict[str, Any], token_budget: int) -> tuple[bool, int]:
    """Verify whether full skill (or self-contained mandatory sections of a multi-section skill) fits token_budget."""
    full_tokens = int(row.get("token_est") or 0)
    if full_tokens <= token_budget:
        return True, full_tokens
    cpath = row.get("canonical_path")
    if not cpath or not Path(cpath).is_file():
        return False, full_tokens
    raw = Path(cpath).read_text(encoding="utf-8", errors="replace").lstrip("\ufeff")
    body = raw
    fm_tokens = 0
    if raw.startswith("---"):
        parts = raw.split("---", 2)
        if len(parts) >= 3:
            fm_tokens = max(1, len(f"---{parts[1]}---\n") // 4)
            body = parts[2]
    # Split into level-2/level-3 sections; an unsectioned skill with only one top heading cannot be partially loaded safely
    sections: List[tuple[str, str]] = []
    cur_title = ""
    cur_lines: List[str] = []
    for line in body.splitlines():
        m = re.match(r"^(#{2,3})\s+(.*)$", line.strip())
        if m:
            if cur_title or cur_lines:
                sections.append((cur_title, "\n".join(cur_lines)))
            cur_title = m.group(2).strip().lower()
            cur_lines = [line]
        else:
            cur_lines.append(line)
    if cur_title or cur_lines:
        sections.append((cur_title, "\n".join(cur_lines)))
    named_sections = [s for s in sections if s[0]]
    if len(named_sections) < 2:
        return False, full_tokens
    mandatory_kw = ("when to use", "rule", "guardrail", "verify", "verification", "policy", "constraint", "step", "workflow")
    mand_cost = fm_tokens
    included = 0
    for title, sec_body in sections:
        if not title or any(k in title for k in mandatory_kw):
            mand_cost += max(1, len(sec_body) // 4)
            if title:
                included += 1
    if included == 0 or mand_cost > token_budget:
        return False, full_tokens
    return True, mand_cost


def resolve_task(
    db: FoundryDB,
    client: Any,
    cfg: FoundryConfig,
    intent: str,
    *,
    project_signals: Optional[List[str]] = None,
    constraints: Optional[Dict[str, Any]] = None,
    use_judge: bool = True,
    adapters: Optional[Dict[str, DiscoveryAdapter]] = None,
    local_fixture_dir: Optional[Path] = None,
) -> ResolutionResult:
    """Unified 8-step resolution: Analyze -> Recall -> Compose -> Discover -> Acquire -> Create."""
    c_dict = dict(constraints or {})
    job_id = hashlib.sha256(f"{intent}|{time.time():.6f}".encode("utf-8")).hexdigest()[:12]
    analysis = _analyze_intent(intent, c_dict)
    signals = list(project_signals or [])

    # Step 1: Analyze — trivial queries need no skill
    if analysis["trivial_no_skill"]:
        return ResolutionResult(
            status="NO_SKILL_NEEDED",
            job_id=job_id,
            intent=intent,
            reason="Trivial/conversational request; no skill adds value.",
            confidence=1.0,
        )

    # Step 2: Recall — local Vault search + calibrated confidence check
    local_candidates: List[Dict[str, Any]] = []
    retrieval_mode = "empty_vault"
    judged = False
    suggested_skill: Optional[str] = None
    judge_error: Optional[str] = None
    if db.count_skills() > 0:
        try:
            fres = find_skills(db, client, cfg, intent, k=5, project_signals=signals, use_judge=use_judge)
            local_candidates = fres.candidates
            retrieval_mode = fres.retrieval_mode
            judged = fres.judged
            suggested_skill = fres.suggested_skill
            judge_error = fres.judge_error
        except Exception:
            local_candidates = []

    reqs = analysis["requirements"]
    budget_note = ""
    blocked_decisions: List[Dict[str, Any]] = []
    explicit_judge_rejection = bool(judged and suggested_skill is None)

    if local_candidates and not reqs and not explicit_judge_rejection:
        # Honor explicit judge pick if judged; otherwise check ranked candidates in order
        ordered_cands = list(local_candidates)
        if judged and suggested_skill:
            picked = [c for c in local_candidates if c["name"] == suggested_skill]
            ordered_cands = picked if picked else []

        for cand in ordered_cands:
            conf = _calibrated_local_confidence(cand, retrieval_mode, judged)
            if conf < analysis["min_local_confidence"]:
                continue
            row = db.get_skill(cand["name"]) or {}
            tool_ok, tool_reason = skill_allowed_by_tools(
                row,
                allowed_tools=analysis["allowed_tools"],
                denied_tools=analysis["denied_tools"],
                allowed_restricted=analysis["allowed_restricted"],
            )
            if not tool_ok:
                blocked_decisions.append(
                    {"skill": cand["name"], "verdict": "DENIED_TOOL", "reason": tool_reason}
                )
                continue
            fits_budget, eff_cost = _skill_fits_budget(row, analysis["token_budget"])
            if not fits_budget:
                budget_note = (
                    f"Local candidate '{cand['name']}' (~{eff_cost} tokens) exceeds token_budget={analysis['token_budget']}."
                )
                continue
            return ResolutionResult(
                status="LOCAL",
                job_id=job_id,
                intent=intent,
                skill_ids=[cand["name"]],
                versions={cand["name"]: int(row.get("version") or 1)},
                reason=f"Strong local Vault match ({retrieval_mode}, calibrated confidence={conf}).",
                coverage=1.0,
                confidence=conf,
                evidence={
                    "retrieval_mode": retrieval_mode,
                    "judged": judged,
                    "judge_error": judge_error,
                    "effective_tokens": eff_cost,
                    "top_candidate": cand,
                },
            )

    # Step 3: Compose — test compatible multi-skill set if requirements are specified
    comp_missing: List[str] = list(reqs)
    comp_coverage = 0.0
    if reqs and db.count_skills() > 0 and not explicit_judge_rejection:
        comp = compose_skills(
            db,
            client,
            cfg,
            intent=intent,
            requirements=reqs,
            project_signals=signals,
            token_budget=analysis["token_budget"],
            allowed_tools=analysis["allowed_tools"],
            denied_tools=analysis["denied_tools"],
            allowed_restricted=analysis["allowed_restricted"],
        )
        comp_missing = list(comp.missing_requirements)
        comp_coverage = float(comp.coverage_ratio)
        if comp.status == "COMPOSED" and not comp.missing_requirements and comp.coverage_ratio >= 1.0 and comp.skills:
            return ResolutionResult(
                status="COMPOSED",
                job_id=job_id,
                intent=intent,
                skill_ids=comp.ordered_names,
                versions={s["name"]: s["version"] for s in comp.skills},
                reason=comp.reason,
                coverage=comp.coverage_ratio,
                confidence=comp.coverage_ratio,
                evidence={"composition": comp.to_dict()},
                missing_requirements=comp.missing_requirements,
            )
        if comp.status == "OVER_BUDGET":
            budget_note = comp.reason

    # Step 4 & 5: Discover + Acquire (only if allowed and not blocked by offline constraints)
    discovery_note = ""
    if analysis["allow_discover"]:
        dres = discover_skills(
            db,
            client,
            cfg,
            intent,
            limit=5,
            offline=analysis["offline"],
            skip_if_local_hit=False,
            adapters=adapters,
        )
        if dres.status == "ok" and dres.candidates and analysis["allow_acquire"]:
            # Inspect & acquire top eligible candidate (skipping those already in Vault)
            eligible = [c for c in dres.candidates if not c.get("already_in_vault")]
            for cand in eligible[:2]:
                acq = acquire_candidate(
                    db,
                    cfg,
                    cand["id"],
                    local_dir=local_fixture_dir,
                    promote=analysis["promote"],
                    allow_review_override=analysis["allow_review_override"],
                    ollama_client=client,
                )
                blocked_decisions.append(
                    {"candidate_id": cand["id"], "skill": acq.skill_name, "verdict": acq.verdict, "status": acq.status}
                )
                if acq.status == "ACQUIRED":
                    return ResolutionResult(
                        status="ACQUIRED",
                        job_id=job_id,
                        intent=intent,
                        skill_ids=[acq.skill_name],
                        versions={acq.skill_name: 1},
                        reason=f"Discovered and acquired external skill `{acq.skill_name}` ({acq.license_detected}).",
                        coverage=1.0,
                        confidence=float(cand.get("score") or 0.75),
                        evidence={"discovery_status": dres.status, "acquisition": acq.to_dict()},
                        policy_decisions=blocked_decisions,
                        provenance={"package_sha256": acq.package_sha256, "license": acq.license_detected, "source_url": cand.get("source_url", "")},
                        staging_dir=acq.staging_dir,
                        run_id=acq.run_id,
                    )
                if acq.status in ("STAGED", "PENDING_REVIEW"):
                    return ResolutionResult(
                        status="PENDING_REVIEW",
                        job_id=job_id,
                        intent=intent,
                        skill_ids=[acq.skill_name],
                        reason=f"External skill `{acq.skill_name}` inspected and staged for approval ({acq.verdict}).",
                        coverage=1.0,
                        confidence=float(cand.get("score") or 0.70),
                        evidence={"discovery_status": dres.status, "acquisition": acq.to_dict()},
                        policy_decisions=blocked_decisions,
                        provenance={"package_sha256": acq.package_sha256, "license": acq.license_detected},
                        staged_candidate_id=acq.candidate_id,
                        staging_dir=acq.staging_dir,
                        run_id=acq.run_id,
                    )
            acq_decisions = [d for d in blocked_decisions if "status" in d]
            if acq_decisions and all(d.get("status") == "BLOCKED" for d in acq_decisions):
                return ResolutionResult(
                    status="BLOCKED",
                    job_id=job_id,
                    intent=intent,
                    reason="Discovered external candidate(s) failed trust/security policy and were blocked.",
                    policy_decisions=blocked_decisions,
                )
        else:
            discovery_note = f"Discovery status={dres.status}"

    # Step 6: Create — synthesize & validate a new skill when discovery is exhausted/offline/empty
    if analysis["allow_create"]:
        cr = create_skill(
            db,
            cfg,
            intent,
            requirements=reqs or None,
            client=None if analysis["offline"] else client,
            promote=analysis["promote"],
            ollama_client=client,
        )
        if cr.status == "CREATED":
            return ResolutionResult(
                status="CREATED",
                job_id=job_id,
                intent=intent,
                skill_ids=[cr.skill_name],
                versions={cr.skill_name: 1},
                reason=f"Created, validated, and promoted new skill `{cr.skill_name}` (delta=+{cr.delta_score:.2f}).",
                coverage=1.0,
                confidence=cr.candidate_score,
                evidence={"creation": cr.to_dict(), "discovery_note": discovery_note},
                policy_decisions=blocked_decisions,
                provenance={"origin_type": "locally_created"},
                staging_dir=cr.staging_dir,
                run_id=cr.run_id,
            )
        if cr.status in ("STAGED", "PENDING_REVIEW"):
            return ResolutionResult(
                status="PENDING_REVIEW",
                job_id=job_id,
                intent=intent,
                skill_ids=[cr.skill_name],
                reason=f"Created and validated `{cr.skill_name}` in staging (awaiting human approval).",
                coverage=1.0,
                confidence=cr.candidate_score,
                evidence={"creation": cr.to_dict(), "discovery_note": discovery_note},
                policy_decisions=blocked_decisions,
                staged_candidate_id=cr.skill_name,
                staging_dir=cr.staging_dir,
                run_id=cr.run_id,
            )

    final_status = "OVER_BUDGET" if (budget_note and not analysis["allow_discover"] and not analysis["allow_create"]) else "NO_MATCH"
    extra_notes = " ".join(x for x in (budget_note, discovery_note) if x).strip()
    return ResolutionResult(
        status=final_status,
        job_id=job_id,
        intent=intent,
        reason=f"No local, external, or validated created skill matched. {extra_notes}".strip(),
        coverage=comp_coverage if reqs else 0.0,
        missing_requirements=comp_missing if reqs else [],
        policy_decisions=blocked_decisions,
        evidence={"judged": judged, "explicit_judge_rejection": explicit_judge_rejection, "judge_error": judge_error},
    )
