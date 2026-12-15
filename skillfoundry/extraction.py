"""Phase E Experience Extraction: redacted outcome/workflow distillation, deduplication, and validation reuse."""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from skillfoundry.config import FoundryConfig
from skillfoundry.creator import create_skill
from skillfoundry.db import FoundryDB
from skillfoundry.judge import _extract_json_object
from skillfoundry.retrieval import cosine_similarity

# Comprehensive secret & PII redaction before storing or authoring any extracted lesson
_REDACTION_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [
    ("api_key", re.compile(r"\b(?:sk|pk|ob_sk|ghp|gho|ghu|github_pat|xox[baprs]|AIza)[-_A-Za-z0-9]{10,}\b")),
    ("bearer_token", re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]{8,}")),
    ("kv_secret", re.compile(r"(?i)\b(?:api[_-]?key|token|secret|password|passwd|auth)\s*[:=]\s*\S+")),
    ("windows_path", re.compile(r"(?i)\b[A-Z]:\\[^\s\"']+")),
    ("unix_home_path", re.compile(r"(?:^|\s)(?:/Users/|/home/|/root/|/etc/|/var/)[^\s\"']+")),
    ("email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("private_ip", re.compile(r"\b(?:127\.\d+\.\d+\.\d+|10\.\d+\.\d+\.\d+|192\.168\.\d+\.\d+|172\.(?:1[6-9]|2\d|3[0-1])\.\d+\.\d+)\b")),
    ("long_hex", re.compile(r"\b[0-9a-fA-F]{32,}\b")),
]


@dataclass
class ExtractionResult:
    status: str  # "STAGED_NEW" | "MERGED_EXISTING" | "DEDUPED_LESSON" | "NO_REUSABLE_WORKFLOW"
    lesson_id: str
    is_new_lesson: bool
    occurrences: int
    title: str
    summary: str
    workflow_steps: List[str] = field(default_factory=list)
    redactions: List[str] = field(default_factory=list)
    matched_skill: Optional[str] = None
    matched_cosine: float = 0.0
    staged_skill: Optional[str] = None
    staging_dir: Optional[str] = None
    run_id: Optional[str] = None
    validation_passed: Optional[bool] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def redact_sensitive_text(text: str) -> Tuple[str, List[str]]:
    """Strip secrets, credentials, personal emails, private IPs, and user home paths."""
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]+", " ", text or "")
    redactions: List[str] = []
    for label, pat in _REDACTION_PATTERNS:
        if pat.search(cleaned):
            cleaned = pat.sub(f"[REDACTED_{label.upper()}]", cleaned)
            if label not in redactions:
                redactions.append(label)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned, redactions


def _extract_steps_deterministically(title: str, summary: str, transcript: str) -> List[str]:
    # Pull numbered or bulleted lines from transcript if present
    steps: List[str] = []
    for line in transcript.splitlines():
        m = re.match(r"^\s*(?:\d+\.|[-*])\s+(.+)$", line.strip())
        if m:
            step = m.group(1).strip()
            if len(step) >= 12 and step not in steps:
                steps.append(step[:220])
        if len(steps) >= 5:
            break
    if not steps:
        steps = [
            f"Analyze inputs and preconditions for: {summary[:120]}",
            f"Execute the verified workflow cleanly without hardcoding machine paths.",
            "Run concrete checks/tests to verify the final output.",
        ]
    return steps


def extract_lesson(
    db: FoundryDB,
    client: Any,
    cfg: FoundryConfig,
    *,
    intent: str,
    transcript_or_notes: str,
    harness: str = "",
    skill_name: Optional[str] = None,
    use_llm: bool = False,
) -> ExtractionResult:
    """Extract a redacted, deduplicated reusable workflow lesson and stage or merge it safely."""
    clean_intent, r1 = redact_sensitive_text(intent)
    clean_body, r2 = redact_sensitive_text(transcript_or_notes)
    redactions = sorted(set(r1 + r2))

    if len(clean_intent) < 4 and len(clean_body) < 15:
        return ExtractionResult(
            status="NO_REUSABLE_WORKFLOW",
            lesson_id="",
            is_new_lesson=False,
            occurrences=0,
            title="",
            summary="",
            redactions=redactions,
        )

    title = skill_name or "-".join(re.findall(r"[a-z0-9]+", clean_intent.lower())[:4]) or "extracted-workflow"
    summary = clean_intent or clean_body[:160]
    steps = _extract_steps_deterministically(title, summary, transcript_or_notes)
    # Redact every extracted step individually as well
    redacted_steps: List[str] = []
    for st in steps:
        rs, sr = redact_sensitive_text(st)
        redacted_steps.append(rs)
        for item in sr:
            if item not in redactions:
                redactions.append(item)

    if use_llm and client is not None:
        prompt = (
            "Distill a reusable, generalizable workflow lesson from this redacted execution note.\n"
            'Return ONLY JSON: {"title": "<kebab-case-name>", "summary": "<1 sentence>", "steps": ["<step 1>", "<step 2>", "<step 3>"]}\n\n'
            f"Goal: {clean_intent[:300]}\nNotes: {clean_body[:1500]}"
        )
        try:
            raw = client.chat(
                [
                    {"role": "system", "content": "Extract concise, secret-free reusable skill steps. Output strict JSON."},
                    {"role": "user", "content": prompt},
                ],
                model=cfg.judge_model,
                keep_alive="0",
                timeout_s=cfg.judge_timeout_s,
                json_mode=True,
            )
            obj = _extract_json_object(raw)
            if obj.get("title"):
                title = re.sub(r"[^a-z0-9-]", "-", str(obj["title"]).lower()).strip("-") or title
            if obj.get("summary"):
                s_clean, sr = redact_sensitive_text(str(obj["summary"]))
                summary = s_clean or summary
                redactions = sorted(set(redactions) | set(sr))
            if isinstance(obj.get("steps"), list) and obj["steps"]:
                new_steps: List[str] = []
                for item in obj["steps"][:5]:
                    sc, sr = redact_sensitive_text(str(item))
                    if sc:
                        new_steps.append(sc)
                    redactions = sorted(set(redactions) | set(sr))
                if new_steps:
                    redacted_steps = new_steps
        except Exception:
            pass

    # 1. Deduplicate against existing extracted lessons
    norm_key = re.sub(r"\s+", " ", f"{summary.lower()}|{'|'.join(s.lower() for s in redacted_steps)}")
    lesson_hash = hashlib.sha256(norm_key.encode("utf-8")).hexdigest()

    # 2. Check similarity against existing Vault skills (merge rather than creating a duplicate!)
    matched_skill: Optional[str] = None
    matched_cos = 0.0
    existing = db.list_all_skills(include_embeddings=(client is not None))
    for s in existing:
        if s["name"].lower() == title.lower():
            matched_skill = s["name"]
            matched_cos = 1.0
            break
    if matched_skill is None and client is not None and hasattr(client, "embed"):
        try:
            lvec = client.embed(f"{title} {summary} {' '.join(redacted_steps)}", model=cfg.embed_model, keep_alive=cfg.embed_keep_alive)
            for s in existing:
                svec = s.get("embedding_vec") or []
                if svec:
                    cos = cosine_similarity(lvec, svec)
                    if cos > matched_cos:
                        matched_cos = cos
                        if cos >= 0.88:
                            matched_skill = s["name"]
        except Exception:
            pass

    if matched_skill is not None:
        lid, is_new, occ = db.upsert_extracted_lesson(
            lesson_hash=lesson_hash,
            harness=harness,
            title=title,
            summary=summary,
            workflow_steps=redacted_steps,
            redactions=redactions,
            matched_skill=matched_skill,
            action_taken="merged_evidence",
        )
        # Attach redacted positive evidence to existing skill's Golden Anchor Pool
        db.log_outcome(
            skill_name=matched_skill,
            outcome="worked",
            intent=summary[:300],
            note=f"Extracted lesson ({lid}): {'; '.join(redacted_steps[:2])[:300]}",
            harness=harness,
            max_anchors=cfg.golden_anchors_per_skill,
        )
        return ExtractionResult(
            status="MERGED_EXISTING",
            lesson_id=lid,
            is_new_lesson=is_new,
            occurrences=occ,
            title=title,
            summary=summary,
            workflow_steps=redacted_steps,
            redactions=redactions,
            matched_skill=matched_skill,
            matched_cosine=round(matched_cos, 4),
        )

    # 3. Record lesson; if already extracted before, do NOT create a duplicate staged skill!
    lid, is_new, occ = db.upsert_extracted_lesson(
        lesson_hash=lesson_hash,
        harness=harness,
        title=title,
        summary=summary,
        workflow_steps=redacted_steps,
        redactions=redactions,
        matched_skill=None,
        action_taken="staged_new",
    )
    if not is_new:
        return ExtractionResult(
            status="DEDUPED_LESSON",
            lesson_id=lid,
            is_new_lesson=False,
            occurrences=occ,
            title=title,
            summary=summary,
            workflow_steps=redacted_steps,
            redactions=redactions,
        )

    # 4. Stage new skill through Phase C's create_skill + validate_skill_package (never bypasses validation!)
    cr = create_skill(
        db,
        cfg,
        summary,
        skill_name=title,
        requirements=redacted_steps,
        constraints=["Never include hardcoded user paths or secrets."],
        client=None,  # deterministic authoring guarantees zero re-injection of unredacted text
        promote=False,
    )
    return ExtractionResult(
        status="STAGED_NEW" if cr.passed else "NO_REUSABLE_WORKFLOW",
        lesson_id=lid,
        is_new_lesson=True,
        occurrences=occ,
        title=title,
        summary=summary,
        workflow_steps=redacted_steps,
        redactions=redactions,
        staged_skill=cr.skill_name,
        staging_dir=cr.staging_dir,
        run_id=cr.run_id,
        validation_passed=cr.passed,
    )
