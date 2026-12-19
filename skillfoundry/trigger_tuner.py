"""Tier 1 Local Contrastive Trigger Optimizer (gemma4:e2b + embedding confusion-matrix gate)."""
from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol

import yaml

from skillfoundry.config import FoundryConfig
from skillfoundry.db import FoundryDB
from skillfoundry.indexer import parse_skill_file
from skillfoundry.judge import _extract_json_object
from skillfoundry.retrieval import cosine_similarity
from skillfoundry.semver_docs import (
    compute_semver_transition,
    generate_skill_card_md,
    render_changelog_entry,
)

_FM_RE = re.compile(r"\A(---[ \t]*\r?\n)(.*?)(\r?\n---[ \t]*(?:\r?\n|\Z))", re.DOTALL)
_STOPWORDS = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "when", "use", "using",
        "your", "you", "are", "into", "about", "will", "should", "must", "can", "all",
        "not", "but", "have", "has", "how", "what", "why", "any", "more", "than",
        "task", "tasks", "help", "need", "want", "please", "file", "files", "skill",
    }
)


def _content_tokens(text: str) -> set[str]:
    return {
        t
        for t in re.findall(r"[a-z0-9_]{3,}", (text or "").lower())
        if t not in _STOPWORDS and not t.isdigit()
    }


def _lexical_jaccard(a: str, b: str) -> float:
    ta, tb = _content_tokens(a), _content_tokens(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / max(1, len(ta | tb))


def build_contrastive_description(
    skill_name: str,
    old_description: str,
    neg_intents: List[str],
    pos_intents: Optional[List[str]] = None,
) -> str:
    """Deterministically construct a surgical 'Use when ... Do NOT use when ...' boundary description."""
    base = re.sub(r"[\r\n]+", " ", (old_description or "").strip()).rstrip(".")
    # Strip any trailing prior 'Do NOT use...' clause so repeated tuning stays crisp and concise
    base_core = re.split(r"(?i)\.\s*Do\s+NOT\s+use\b", base, maxsplit=1)[0].strip().rstrip(".")
    if not base_core:
        base_core = f"Handle {skill_name.replace('-', ' ')} tasks"
    if not re.match(r"(?i)^use\s+when\b", base_core):
        use_clause = f"Use when {base_core[0].lower() + base_core[1:] if len(base_core) > 1 else base_core}"
    else:
        use_clause = base_core

    # Extract concise distinctive phrases/tokens from negative intents not belonging to positive intents
    pos_toks = _content_tokens(" ".join([skill_name.replace("-", " "), base_core, *(pos_intents or [])]))
    neg_terms: List[str] = []
    for neg in neg_intents:
        for tok in re.findall(r"[a-z0-9_]{3,}", neg.lower()):
            if tok not in _STOPWORDS and tok not in pos_toks and not tok.isdigit() and tok not in neg_terms:
                neg_terms.append(tok)
            if len(neg_terms) >= 6:
                break
        if len(neg_terms) >= 6:
            break

    if neg_terms:
        anti_clause = f"Do NOT use when the request is about {', '.join(neg_terms[:5])}."
    elif neg_intents:
        snippet = re.sub(r"[\r\n]+", " ", neg_intents[0]).strip()[:70].rstrip(".")
        anti_clause = f"Do NOT use when asked for: {snippet}."
    else:
        anti_clause = "Do NOT use when the task is outside this domain."

    combined = f"{use_clause}. {anti_clause}"
    if len(combined) > 240:
        max_use = max(60, 236 - len(anti_clause))
        trimmed_use = use_clause[:max_use].rsplit(" ", 1)[0].rstrip(".,;:")
        combined = f"{trimmed_use}. {anti_clause}"
    return combined[:240]


def check_full_catalog_regression(
    db: FoundryDB,
    cfg: FoundryConfig,
    *,
    skill_name: str,
    old_description: str,
    new_description: str,
    pos_intents: List[str],
    neg_intents: List[str],
    client: Optional[Any] = None,
) -> Dict[str, Any]:
    """Verify a proposed trigger boundary patch does not collide with or hijack other catalog skills."""
    issues: List[str] = []
    all_skills = db.list_all_skills(include_embeddings=(client is not None))
    new_norm = new_description.strip().lower()

    # 1. Exact duplicate description check across full catalog
    for other in all_skills:
        oname = str(other["name"])
        if oname == skill_name:
            continue
        if new_norm and str(other.get("description") or "").strip().lower() == new_norm:
            issues.append(f"Exact description collision with catalog skill '{oname}'")

    # 2. Embedding-based margin & cross-catalog collision check when client is available
    pos_before = 0.0
    pos_after = 0.0
    neg_before = 0.0
    neg_after = 0.0
    nearest_peer: Optional[str] = None
    nearest_peer_cos = 0.0
    used_embeddings = False

    if client is not None and hasattr(client, "embed"):
        try:
            old_vec = client.embed(
                f"Skill: {skill_name}\nDescription: {old_description}",
                model=cfg.embed_model,
                keep_alive=cfg.embed_keep_alive,
            )
            new_vec = client.embed(
                f"Skill: {skill_name}\nDescription: {new_description}",
                model=cfg.embed_model,
                keep_alive=cfg.embed_keep_alive,
            )
            pos_vecs = [
                client.embed(p, model=cfg.embed_model, keep_alive=cfg.embed_keep_alive)
                for p in (pos_intents or [old_description])
            ]
            neg_vecs = [
                client.embed(n, model=cfg.embed_model, keep_alive=cfg.embed_keep_alive)
                for n in neg_intents
            ]
            pos_before = _mean_sim(old_vec, pos_vecs)
            pos_after = _mean_sim(new_vec, pos_vecs)
            neg_before = _mean_sim(old_vec, neg_vecs)
            neg_after = _mean_sim(new_vec, neg_vecs)
            used_embeddings = True

            for other in all_skills:
                oname = str(other["name"])
                if oname == skill_name:
                    continue
                ovec = other.get("embedding_vec") or []
                if not ovec:
                    continue
                cos = cosine_similarity(new_vec, ovec)
                if cos > nearest_peer_cos:
                    nearest_peer_cos = cos
                    nearest_peer = oname
                if cos >= 0.96:
                    old_cos = cosine_similarity(old_vec, ovec)
                    if cos > old_cos + 0.02:
                        issues.append(
                            f"Cross-catalog collision regression with '{oname}' (cos {old_cos:.3f} -> {cos:.3f})"
                        )
        except Exception:
            used_embeddings = False

    if not used_embeddings:
        # Deterministic lexical boundary verification fallback (works offline without Ollama)
        # Positive portion = clause before "Do NOT use"
        old_pos_clause = re.split(r"(?i)do\s+not\s+use\b", old_description, maxsplit=1)[0]
        new_pos_clause = re.split(r"(?i)do\s+not\s+use\b", new_description, maxsplit=1)[0]
        has_explicit_boundary = bool(re.search(r"(?i)\bdo\s+not\s+use\b", new_description))
        pos_list = pos_intents or [old_description]
        pos_before = sum(_lexical_jaccard(old_pos_clause, p) for p in pos_list) / max(1, len(pos_list))
        pos_after = sum(_lexical_jaccard(new_pos_clause, p) for p in pos_list) / max(1, len(pos_list))
        neg_before = sum(_lexical_jaccard(old_pos_clause, n) for n in neg_intents) / max(1, len(neg_intents)) if neg_intents else 0.0
        # Explicit negative boundary clause reduces false-activation risk on neg_intents
        neg_after = (
            max(0.0, (sum(_lexical_jaccard(new_pos_clause, n) for n in neg_intents) / max(1, len(neg_intents))) - (0.15 if has_explicit_boundary else 0.0))
            if neg_intents
            else 0.0
        )

    margin_before = round(pos_before - neg_before, 4)
    margin_after = round(pos_after - neg_after, 4)

    # Guard against positive recall collapse or failure to improve boundary
    if pos_after < pos_before - 0.05:
        issues.append(f"Positive anchor recall regressed ({pos_before:.3f} -> {pos_after:.3f})")
    if neg_intents and margin_after <= margin_before + 0.005:
        issues.append(f"Contrastive margin did not improve ({margin_before:.3f} -> {margin_after:.3f})")

    return {
        "passed": len(issues) == 0,
        "used_embeddings": used_embeddings,
        "catalog_skills_checked": max(0, len(all_skills) - 1),
        "pos_sim_before": round(pos_before, 4),
        "pos_sim_after": round(pos_after, 4),
        "neg_sim_before": round(neg_before, 4),
        "neg_sim_after": round(neg_after, 4),
        "margin_before": margin_before,
        "margin_after": margin_after,
        "nearest_peer": nearest_peer,
        "nearest_peer_cosine": round(nearest_peer_cos, 4),
        "issues": issues,
    }


def queue_surgical_trigger_patch(
    db: FoundryDB,
    cfg: FoundryConfig,
    *,
    skill_name: str,
    wrong_intent: str,
    note: str = "",
    client: Optional[Any] = None,
) -> Dict[str, Any]:
    """Queue a surgical 'Use when / Do NOT use when' boundary patch into staging after full-catalog regression checks."""
    row = db.get_skill(skill_name)
    if not row:
        return {"staged": False, "skill": skill_name, "reason": "skill_not_found"}
    live_path = Path(row["canonical_path"])
    if not live_path.is_file():
        return {"staged": False, "skill": skill_name, "reason": "live_file_missing"}

    raw_bytes = live_path.read_bytes()
    live_sha = hashlib.sha256(raw_bytes).hexdigest()
    raw_text = raw_bytes.decode("utf-8", errors="replace").lstrip("\ufeff")
    parsed = parse_skill_file(live_path)

    skill_outcomes = db.get_outcomes_for_skill(skill_name, current_version_only=True)
    neg_intents = [
        str(o["intent"])
        for o in skill_outcomes
        if o["outcome"] == "wrong_match" and o.get("intent")
    ]
    if wrong_intent and wrong_intent not in neg_intents:
        neg_intents.insert(0, wrong_intent)
    neg_intents = neg_intents[:10]
    pos_intents = [a["intent"] for a in db.get_golden_anchors(skill_name)][:10] or [parsed.description]

    new_desc = ""
    llm_reason = ""
    if client is not None and hasattr(client, "chat"):
        prompt = (
            "Rewrite ONLY the YAML frontmatter `description` (<= 240 chars) with an explicit "
            "'Use when ... Do NOT use when ...' boundary so positive intents match and false-trigger intents are excluded.\n"
            'Return ONLY JSON: {"description": "<new description>", "reason": "<one line>"}\n\n'
            f"Skill: {skill_name}\nCurrent description: {parsed.description}\n"
            f"Positive intents: {json.dumps(pos_intents)}\n"
            f"False-trigger intents: {json.dumps(neg_intents)}\n"
            f"Diagnostic note: {note[:200]}"
        )
        try:
            raw_reply = client.chat(
                [
                    {"role": "system", "content": "You tighten skill trigger boundaries. Output strict JSON only."},
                    {"role": "user", "content": prompt},
                ],
                model=cfg.judge_model,
                keep_alive=cfg.judge_keep_alive,
                timeout_s=cfg.judge_timeout_s,
                json_mode=True,
            )
            obj = _extract_json_object(raw_reply)
            new_desc = str(obj.get("description") or "").strip()
            llm_reason = str(obj.get("reason") or "").strip()
        except Exception:
            new_desc = ""

    if not new_desc or new_desc == parsed.description:
        new_desc = build_contrastive_description(skill_name, parsed.description, neg_intents, pos_intents)
        llm_reason = llm_reason or f"Surgical hard-negative boundary patch excluding: {wrong_intent[:120]}"

    reg = check_full_catalog_regression(
        db,
        cfg,
        skill_name=skill_name,
        old_description=parsed.description,
        new_description=new_desc,
        pos_intents=pos_intents,
        neg_intents=neg_intents,
        client=client,
    )
    if not reg["passed"]:
        return {
            "staged": False,
            "skill": skill_name,
            "old_description": parsed.description,
            "new_description": new_desc,
            "regression_check": reg,
            "reason": "; ".join(reg["issues"]),
        }

    updated_text = _replace_frontmatter_description(raw_text, new_desc)
    uniq = hashlib.sha256(f"{skill_name}|{live_sha}|{time.time_ns()}".encode("utf-8")).hexdigest()[:8]
    run_id = time.strftime("trigger-heal-%Y%m%d-%H%M%S") + f"-{uniq}"
    stage_dir = cfg.staging_path / run_id
    stage_dir.mkdir(parents=True, exist_ok=True)
    prop_file_name = f"proposed_SKILL.{skill_name}.md"
    prop_bytes = updated_text.encode("utf-8")
    prop_sha = hashlib.sha256(prop_bytes).hexdigest()
    (stage_dir / prop_file_name).write_bytes(prop_bytes)

    sv = compute_semver_transition(
        raw_text,
        updated_text,
        current_int_version=int(row.get("version") or 1),
        change_type="trigger_tune",
    )
    card_file = f"SKILL_CARD.{skill_name}.md"
    (stage_dir / card_file).write_text(
        generate_skill_card_md(updated_text, skill_name=skill_name, semver=sv["semver_after"]),
        encoding="utf-8",
    )
    cl_entry = render_changelog_entry(
        semver_after=sv["semver_after"],
        semver_before=sv["semver_before"],
        bump_type=sv["bump_type"],
        change_type="trigger_tune",
        summary=llm_reason,
        sha256=prop_sha,
    )

    manifest = {
        "schema": "skillfoundry-staging",
        "schema_version": 2,
        "kind": "trigger_tune",
        "run_id": run_id,
        "created_at": time.time(),
        "skills": [
            {
                "skill_name": skill_name,
                "change_type": "trigger_tune",
                "proposed_file": prop_file_name,
                "skill_card_file": card_file,
                "live_skill_path": str(live_path),
                "sha256": prop_sha,
                "live_sha256": live_sha,
                "semver_before": sv["semver_before"],
                "semver_after": sv["semver_after"],
                "bump_type": sv["bump_type"],
                "changelog_entry": cl_entry,
                "margin_before": reg["margin_before"],
                "margin_after": reg["margin_after"],
                "regression_check": reg,
                "requires_review": True,
                "reason": llm_reason,
            }
        ],
    }
    (stage_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    return {
        "staged": True,
        "skill": skill_name,
        "run_id": run_id,
        "staging_dir": str(stage_dir),
        "old_description": parsed.description,
        "new_description": new_desc,
        "semver_before": sv["semver_before"],
        "semver_after": sv["semver_after"],
        "regression_check": reg,
        "requires_review": True,
    }


class TunerClient(Protocol):
    def embed(
        self, text: str, *, model: Optional[str] = None, keep_alive: Optional[str] = None
    ) -> List[float]: ...

    def chat(
        self,
        messages: List[Dict[str, str]],
        *,
        model: Optional[str] = None,
        keep_alive: Optional[str] = None,
        timeout_s: Optional[float] = None,
        json_mode: bool = False,
    ) -> str: ...


@dataclass
class TriggerProposal:
    skill_name: str
    live_path: str
    live_sha256: str
    old_description: str
    new_description: str
    accepted: bool
    pos_sim_before: float
    pos_sim_after: float
    neg_sim_before: float
    neg_sim_after: float
    margin_before: float
    margin_after: float
    proposed_file: Optional[str] = None
    reason: str = ""


@dataclass
class TriggerTuneRun:
    run_id: str
    staging_dir: str
    proposals: List[TriggerProposal] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "run_id": self.run_id,
            "staging_dir": self.staging_dir,
            "proposals": [asdict(p) for p in self.proposals],
        }


def _replace_frontmatter_description(raw_text: str, new_description: str) -> str:
    clean_desc = re.sub(r"[\r\n]+", " ", new_description).strip()
    quoted = json.dumps(clean_desc, ensure_ascii=False)
    m = _FM_RE.match(raw_text)
    if not m:
        return f"---\ndescription: {quoted}\n---\n\n{raw_text}"
    fm_body = m.group(2)
    lines = fm_body.splitlines()
    replaced = False
    new_lines: List[str] = []
    for line in lines:
        if re.match(r"^\s*description\s*:", line):
            new_lines.append(f"description: {quoted}")
            replaced = True
        else:
            new_lines.append(line)
    if not replaced:
        new_lines.append(f"description: {quoted}")
    # Validate strict YAML
    rebuilt_fm = "\n".join(new_lines)
    yaml.safe_load(rebuilt_fm)
    return m.group(1) + rebuilt_fm + m.group(3) + raw_text[m.end() :]


def _mean_sim(target_vec: List[float], query_vecs: List[List[float]]) -> float:
    if not query_vecs:
        return 0.0
    return sum(cosine_similarity(target_vec, q) for q in query_vecs) / len(query_vecs)


def tune_triggers(
    db: FoundryDB,
    client: TunerClient,
    cfg: FoundryConfig,
    *,
    skill_names: Optional[List[str]] = None,
) -> TriggerTuneRun:
    """Sharpen noisy skill descriptions via gemma4:e2b and gate mathematically via embedding margin."""
    run_id = time.strftime("trigger-%Y%m%d-%H%M%S")
    stage_dir = cfg.staging_path / run_id

    if skill_names:
        targets = list(skill_names)
    else:
        outcomes = db.get_current_version_outcomes()
        targets = [
            name
            for name, c in outcomes.items()
            if c.get("wrong_match", 0) >= cfg.wrong_match_min_count
        ]

    proposals: List[TriggerProposal] = []
    manifest_rows: List[Dict[str, Any]] = []

    for name in targets:
        row = db.get_skill(name)
        if not row:
            continue
        live_path = Path(row["canonical_path"])
        if not live_path.exists():
            continue

        raw_bytes = live_path.read_bytes()
        live_sha = hashlib.sha256(raw_bytes).hexdigest()
        raw_text = raw_bytes.decode("utf-8", errors="replace").lstrip("\ufeff")
        parsed = parse_skill_file(live_path)

        skill_outcomes = db.get_outcomes_for_skill(name, current_version_only=True)
        neg_intents = [
            str(o["intent"])
            for o in skill_outcomes
            if o["outcome"] == "wrong_match" and o.get("intent")
        ][:10]
        pos_intents = [a["intent"] for a in db.get_golden_anchors(name)][:10]
        if not pos_intents:
            pos_intents = [parsed.description]

        if not neg_intents:
            proposals.append(
                TriggerProposal(
                    skill_name=name,
                    live_path=str(live_path),
                    live_sha256=live_sha,
                    old_description=parsed.description,
                    new_description=parsed.description,
                    accepted=False,
                    pos_sim_before=0.0,
                    pos_sim_after=0.0,
                    neg_sim_before=0.0,
                    neg_sim_after=0.0,
                    margin_before=0.0,
                    margin_after=0.0,
                    reason="Skipped: no logged wrong_match intents to contrast against.",
                )
            )
            continue

        # Ask gemma4:e2b (keep_alive=0) to sharpen ONLY the frontmatter description
        prompt = (
            "Rewrite ONLY the skill's YAML frontmatter `description` (1-2 sharp sentences, <= 240 chars) "
            "so it matches the positive intents and explicitly excludes the false-trigger intents "
            '(include a concise "Do NOT use for ..." boundary).\n'
            'Return ONLY JSON: {"description": "<new description>", "reason": "<one line>"}\n\n'
            f"Skill name: {name}\n"
            f"Current description: {parsed.description}\n"
            f"Positive intents (MUST match): {json.dumps(pos_intents)}\n"
            f"False-trigger intents (MUST NOT match): {json.dumps(neg_intents)}"
        )
        try:
            raw_reply = client.chat(
                [
                    {"role": "system", "content": "You tighten skill trigger descriptions. Output strict JSON only."},
                    {"role": "user", "content": prompt},
                ],
                model=cfg.judge_model,
                keep_alive=cfg.judge_keep_alive,
                timeout_s=cfg.judge_timeout_s,
                json_mode=True,
            )
            obj = _extract_json_object(raw_reply)
            new_desc = str(obj.get("description") or "").strip()
            llm_reason = str(obj.get("reason") or "").strip()
        except Exception as exc:
            proposals.append(
                TriggerProposal(
                    skill_name=name,
                    live_path=str(live_path),
                    live_sha256=live_sha,
                    old_description=parsed.description,
                    new_description=parsed.description,
                    accepted=False,
                    pos_sim_before=0.0,
                    pos_sim_after=0.0,
                    neg_sim_before=0.0,
                    neg_sim_after=0.0,
                    margin_before=0.0,
                    margin_after=0.0,
                    reason=f"LLM error: {exc}",
                )
            )
            continue

        if not new_desc or new_desc == parsed.description:
            proposals.append(
                TriggerProposal(
                    skill_name=name,
                    live_path=str(live_path),
                    live_sha256=live_sha,
                    old_description=parsed.description,
                    new_description=parsed.description,
                    accepted=False,
                    pos_sim_before=0.0,
                    pos_sim_after=0.0,
                    neg_sim_before=0.0,
                    neg_sim_after=0.0,
                    margin_before=0.0,
                    margin_after=0.0,
                    reason="No meaningful description change proposed.",
                )
            )
            continue

        # Full-catalog regression + mathematical confusion-matrix gate using local embeddings
        reg = check_full_catalog_regression(
            db,
            cfg,
            skill_name=name,
            old_description=parsed.description,
            new_description=new_desc,
            pos_intents=pos_intents,
            neg_intents=neg_intents,
            client=client,
        )
        pos_before = reg["pos_sim_before"]
        pos_after = reg["pos_sim_after"]
        neg_before = reg["neg_sim_before"]
        neg_after = reg["neg_sim_after"]
        margin_before = reg["margin_before"]
        margin_after = reg["margin_after"]

        # Accept strictly if full-catalog regression & contrastive margin gate pass
        accepted = bool(reg["passed"])
        prop_file_name: Optional[str] = None

        if accepted:
            updated_text = _replace_frontmatter_description(raw_text, new_desc)
            stage_dir.mkdir(parents=True, exist_ok=True)
            prop_file_name = f"proposed_SKILL.{name}.md"
            prop_path = stage_dir / prop_file_name
            prop_bytes = updated_text.encode("utf-8")
            prop_path.write_bytes(prop_bytes)
            prop_sha = hashlib.sha256(prop_bytes).hexdigest()
            sv = compute_semver_transition(
                raw_text,
                updated_text,
                current_int_version=int(row.get("version") or 1),
                change_type="trigger_tune",
            )
            card_name = f"SKILL_CARD.{name}.md"
            (stage_dir / card_name).write_text(
                generate_skill_card_md(updated_text, skill_name=name, semver=sv["semver_after"]),
                encoding="utf-8",
            )
            manifest_rows.append(
                {
                    "skill_name": name,
                    "change_type": "trigger_tune",
                    "proposed_file": prop_file_name,
                    "skill_card_file": card_name,
                    "live_skill_path": str(live_path),
                    "sha256": prop_sha,
                    "live_sha256": live_sha,
                    "semver_before": sv["semver_before"],
                    "semver_after": sv["semver_after"],
                    "bump_type": sv["bump_type"],
                    "changelog_entry": render_changelog_entry(
                        semver_after=sv["semver_after"],
                        semver_before=sv["semver_before"],
                        bump_type=sv["bump_type"],
                        change_type="trigger_tune",
                        summary=llm_reason or "Contrastive trigger boundary tuning",
                        sha256=prop_sha,
                    ),
                    "margin_before": round(margin_before, 4),
                    "margin_after": round(margin_after, 4),
                    "regression_check": reg,
                    "requires_review": True,
                    "reason": llm_reason,
                }
            )

        proposals.append(
            TriggerProposal(
                skill_name=name,
                live_path=str(live_path),
                live_sha256=live_sha,
                old_description=parsed.description,
                new_description=new_desc,
                accepted=accepted,
                pos_sim_before=round(pos_before, 4),
                pos_sim_after=round(pos_after, 4),
                neg_sim_before=round(neg_before, 4),
                neg_sim_after=round(neg_after, 4),
                margin_before=round(margin_before, 4),
                margin_after=round(margin_after, 4),
                proposed_file=prop_file_name,
                reason=llm_reason if accepted else f"Gate rejected (margin {margin_before:.3f} -> {margin_after:.3f})",
            )
        )

    if manifest_rows:
        stage_dir.mkdir(parents=True, exist_ok=True)
        manifest = {
            "schema": "skillfoundry-staging",
            "schema_version": 1,
            "kind": "trigger_tune",
            "run_id": run_id,
            "created_at": time.time(),
            "skills": manifest_rows,
        }
        (stage_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    return TriggerTuneRun(run_id=run_id, staging_dir=str(stage_dir), proposals=proposals)
