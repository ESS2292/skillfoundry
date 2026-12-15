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

_FM_RE = re.compile(r"\A(---[ \t]*\r?\n)(.*?)(\r?\n---[ \t]*(?:\r?\n|\Z))", re.DOTALL)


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

        # Mathematical confusion-matrix gate using local embeddings
        old_vec = client.embed(f"Skill: {name}\nDescription: {parsed.description}", model=cfg.embed_model, keep_alive=cfg.embed_keep_alive)
        new_vec = client.embed(f"Skill: {name}\nDescription: {new_desc}", model=cfg.embed_model, keep_alive=cfg.embed_keep_alive)
        pos_vecs = [client.embed(p, model=cfg.embed_model, keep_alive=cfg.embed_keep_alive) for p in pos_intents]
        neg_vecs = [client.embed(n, model=cfg.embed_model, keep_alive=cfg.embed_keep_alive) for n in neg_intents]

        pos_before = _mean_sim(old_vec, pos_vecs)
        pos_after = _mean_sim(new_vec, pos_vecs)
        neg_before = _mean_sim(old_vec, neg_vecs)
        neg_after = _mean_sim(new_vec, neg_vecs)
        margin_before = pos_before - neg_before
        margin_after = pos_after - neg_after

        # Accept strictly if contrastive margin improves AND positive similarity does not collapse (> -0.05)
        accepted = (margin_after > margin_before + 0.005) and (pos_after >= pos_before - 0.05)
        prop_file_name: Optional[str] = None

        if accepted:
            updated_text = _replace_frontmatter_description(raw_text, new_desc)
            stage_dir.mkdir(parents=True, exist_ok=True)
            prop_file_name = f"proposed_SKILL.{name}.md"
            prop_path = stage_dir / prop_file_name
            prop_bytes = updated_text.encode("utf-8")
            prop_path.write_bytes(prop_bytes)
            manifest_rows.append(
                {
                    "skill_name": name,
                    "change_type": "trigger_tune",
                    "proposed_file": prop_file_name,
                    "live_skill_path": str(live_path),
                    "sha256": hashlib.sha256(prop_bytes).hexdigest(),
                    "live_sha256": live_sha,
                    "margin_before": round(margin_before, 4),
                    "margin_after": round(margin_after, 4),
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
