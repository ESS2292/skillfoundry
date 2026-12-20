"""SQLite WAL + FTS5 storage for SkillFoundry (append-only telemetry, Golden Anchors, versions)."""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import struct
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

VALID_OUTCOMES = ("worked", "wrong_match", "used_and_failed")
VALID_FAILURE_TYPES = ("stale_api", "missing_step", "too_rigid", "ambiguous", "other")


def pack_vector(vec: Sequence[float]) -> bytes:
    return struct.pack(f"<{len(vec)}f", *vec)


def unpack_vector(blob: bytes | None, dim: int) -> List[float]:
    if not blob or dim <= 0:
        return []
    return list(struct.unpack(f"<{dim}f", blob))


def _sanitize_fts_query(text: str) -> str:
    tokens = re.findall(r"[A-Za-z0-9_]{2,}", text.lower())
    if not tokens:
        return ""
    # Deduplicate preserving order, limit to 24 terms for rich BM25 matching with synonyms
    seen: set[str] = set()
    uniq: List[str] = []
    for tok in tokens:
        if tok not in seen:
            seen.add(tok)
            uniq.append(f'"{tok}"')
        if len(uniq) >= 24:
            break
    return " OR ".join(uniq)


class FoundryDB:
    """Thread-safe-per-call SQLite wrapper for SkillFoundry."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()
        self._run_migrations()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS skills (
                    name TEXT PRIMARY KEY,
                    canonical_path TEXT NOT NULL,
                    root_index INTEGER NOT NULL DEFAULT 0,
                    content_hash TEXT NOT NULL,
                    description TEXT NOT NULL,
                    skill_card TEXT NOT NULL,
                    role TEXT NOT NULL DEFAULT 'domain',
                    tags TEXT NOT NULL DEFAULT '',
                    token_est INTEGER NOT NULL DEFAULT 0,
                    embedding BLOB,
                    dim INTEGER NOT NULL DEFAULT 0,
                    version INTEGER NOT NULL DEFAULT 1,
                    lint_json TEXT NOT NULL DEFAULT '[]',
                    updated_at REAL NOT NULL
                );

                CREATE VIRTUAL TABLE IF NOT EXISTS skills_fts USING fts5(
                    name,
                    description,
                    skill_card,
                    tags,
                    tokenize='porter unicode61'
                );

                CREATE TABLE IF NOT EXISTS pre_archive_skills (
                    name TEXT PRIMARY KEY,
                    path TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    description TEXT NOT NULL,
                    skill_card TEXT NOT NULL,
                    embedding BLOB,
                    dim INTEGER NOT NULL DEFAULT 0,
                    archived_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS duplicates_snapshot (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    skill_name TEXT NOT NULL,
                    canonical_path TEXT NOT NULL,
                    duplicate_path TEXT NOT NULL,
                    updated_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS query_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    mode TEXT NOT NULL,
                    intent TEXT NOT NULL,
                    project_signals TEXT NOT NULL DEFAULT '[]',
                    top_score REAL NOT NULL DEFAULT 0.0,
                    judged INTEGER NOT NULL DEFAULT 0,
                    suggested_skill TEXT,
                    no_fit INTEGER NOT NULL DEFAULT 0,
                    room_match TEXT
                );

                CREATE TABLE IF NOT EXISTS suggest_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    query_id INTEGER NOT NULL,
                    ts REAL NOT NULL,
                    skill_name TEXT NOT NULL,
                    rank INTEGER NOT NULL,
                    rrf_score REAL NOT NULL,
                    cosine_score REAL NOT NULL,
                    judge_fit REAL
                );

                CREATE TABLE IF NOT EXISTS fetch_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    skill_name TEXT NOT NULL,
                    mode TEXT NOT NULL DEFAULT 'full',
                    query_id INTEGER
                );

                CREATE TABLE IF NOT EXISTS outcome_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    skill_name TEXT NOT NULL,
                    outcome TEXT NOT NULL,
                    failure_type TEXT,
                    intent TEXT,
                    note TEXT,
                    skill_version INTEGER NOT NULL DEFAULT 1
                );

                CREATE TABLE IF NOT EXISTS golden_anchors (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    skill_name TEXT NOT NULL,
                    intent TEXT NOT NULL,
                    intent_hash TEXT NOT NULL,
                    context_note TEXT NOT NULL DEFAULT '',
                    ts REAL NOT NULL,
                    UNIQUE(skill_name, intent_hash)
                );

                CREATE TABLE IF NOT EXISTS skill_versions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    skill_name TEXT NOT NULL,
                    version INTEGER NOT NULL,
                    change_type TEXT NOT NULL,
                    baseline_sha256 TEXT NOT NULL,
                    new_sha256 TEXT NOT NULL,
                    summary TEXT NOT NULL DEFAULT '',
                    ts REAL NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_suggest_skill ON suggest_log(skill_name, ts);
                CREATE INDEX IF NOT EXISTS idx_outcome_skill ON outcome_log(skill_name, skill_version, outcome);
                CREATE INDEX IF NOT EXISTS idx_fetch_skill ON fetch_log(skill_name, ts);
                CREATE INDEX IF NOT EXISTS idx_query_ts ON query_log(ts);

                CREATE TABLE IF NOT EXISTS schema_migrations (
                    version TEXT PRIMARY KEY,
                    description TEXT NOT NULL,
                    applied_at REAL NOT NULL
                );
                """
            )

    def _run_migrations(self) -> None:
        """Apply transactional, idempotent schema migrations (preserving all v1 tables)."""
        migrations: List[Tuple[str, str, str]] = [
            (
                "v2_phase_a_discovery",
                "Add discovery_cache and external_candidates tables for Phase A federated discovery",
                """
                CREATE TABLE IF NOT EXISTS discovery_cache (
                    cache_key TEXT PRIMARY KEY,
                    source_id TEXT NOT NULL,
                    query_text TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    expires_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS external_candidates (
                    id TEXT PRIMARY KEY,
                    source_id TEXT NOT NULL,
                    adapter TEXT NOT NULL,
                    name TEXT NOT NULL,
                    description TEXT NOT NULL,
                    repo TEXT NOT NULL DEFAULT '',
                    revision TEXT NOT NULL DEFAULT '',
                    path TEXT NOT NULL DEFAULT '',
                    source_url TEXT NOT NULL,
                    download_url TEXT NOT NULL DEFAULT '',
                    license TEXT NOT NULL DEFAULT 'UNKNOWN',
                    stars INTEGER NOT NULL DEFAULT 0,
                    content_fingerprint TEXT NOT NULL DEFAULT '',
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    status TEXT NOT NULL DEFAULT 'discovered',
                    discovered_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    UNIQUE(source_id, source_url, revision)
                );

                CREATE INDEX IF NOT EXISTS idx_disc_cache_exp ON discovery_cache(expires_at);
                CREATE INDEX IF NOT EXISTS idx_ext_cand_status ON external_candidates(status, updated_at);
                CREATE INDEX IF NOT EXISTS idx_ext_cand_name ON external_candidates(name);
                """,
            ),
            (
                "v2_phase_b_acquisition",
                "Add skill_provenance and inspection_reports tables for Phase B quarantine & acquisition",
                """
                CREATE TABLE IF NOT EXISTS skill_provenance (
                    skill_name TEXT PRIMARY KEY,
                    origin_type TEXT NOT NULL,
                    source_id TEXT NOT NULL DEFAULT '',
                    source_url TEXT NOT NULL DEFAULT '',
                    repo TEXT NOT NULL DEFAULT '',
                    revision TEXT NOT NULL DEFAULT '',
                    path TEXT NOT NULL DEFAULT '',
                    license TEXT NOT NULL DEFAULT 'UNKNOWN',
                    package_sha256 TEXT NOT NULL,
                    candidate_id TEXT NOT NULL DEFAULT '',
                    imported_at REAL NOT NULL,
                    metadata_json TEXT NOT NULL DEFAULT '{}'
                );

                CREATE TABLE IF NOT EXISTS inspection_reports (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    candidate_id TEXT NOT NULL,
                    package_sha256 TEXT NOT NULL,
                    verdict TEXT NOT NULL,
                    risk_level TEXT NOT NULL,
                    findings_json TEXT NOT NULL,
                    files_json TEXT NOT NULL,
                    license_detected TEXT NOT NULL,
                    created_at REAL NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_prov_sha ON skill_provenance(package_sha256);
                CREATE INDEX IF NOT EXISTS idx_insp_cand ON inspection_reports(candidate_id, created_at);
                """,
            ),
            (
                "v2_phase_c_validation",
                "Add validation_evidence table for Phase C deterministic & behavioral skill validation",
                """
                CREATE TABLE IF NOT EXISTS validation_evidence (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    target_name TEXT NOT NULL,
                    target_type TEXT NOT NULL,
                    package_sha256 TEXT NOT NULL DEFAULT '',
                    passed INTEGER NOT NULL,
                    schema_ok INTEGER NOT NULL,
                    security_ok INTEGER NOT NULL,
                    portability_ok INTEGER NOT NULL,
                    redundancy_ok INTEGER NOT NULL,
                    baseline_score REAL NOT NULL DEFAULT 0.0,
                    candidate_score REAL NOT NULL DEFAULT 0.0,
                    delta_score REAL NOT NULL DEFAULT 0.0,
                    details_json TEXT NOT NULL DEFAULT '{}',
                    created_at REAL NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_val_target ON validation_evidence(target_name, created_at);
                """,
            ),
            (
                "v2_phase_e_extraction",
                "Add extracted_lessons table and harness column on outcome_log for Phase E",
                """
                ALTER TABLE outcome_log ADD COLUMN harness TEXT NOT NULL DEFAULT '';

                CREATE TABLE IF NOT EXISTS extracted_lessons (
                    id TEXT PRIMARY KEY,
                    lesson_hash TEXT UNIQUE NOT NULL,
                    harness TEXT NOT NULL DEFAULT '',
                    title TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    workflow_steps_json TEXT NOT NULL DEFAULT '[]',
                    redactions_json TEXT NOT NULL DEFAULT '[]',
                    matched_skill TEXT,
                    action_taken TEXT NOT NULL DEFAULT 'staged_new',
                    occurrences INTEGER NOT NULL DEFAULT 1,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_ext_lesson_hash ON extracted_lessons(lesson_hash);
                """,
            ),
        ]
        with self._connect() as conn:
            applied = {
                str(r["version"])
                for r in conn.execute("SELECT version FROM schema_migrations").fetchall()
            }
            for version, desc, ddl in migrations:
                if version in applied:
                    continue
                conn.executescript(ddl)
                conn.execute(
                    "INSERT INTO schema_migrations (version, description, applied_at) VALUES (?, ?, ?)",
                    (version, desc, time.time()),
                )

    def get_schema_migrations(self) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT version, description, applied_at FROM schema_migrations ORDER BY applied_at ASC"
            ).fetchall()
            return [dict(r) for r in rows]

    # ── Phase A: Discovery cache & external candidates ───────────────────────

    def get_discovery_cache(self, cache_key: str, *, now: Optional[float] = None) -> Optional[Dict[str, Any]]:
        ts = time.time() if now is None else now
        with self._connect() as conn:
            row = conn.execute(
                "SELECT source_id, query_text, payload_json, created_at, expires_at FROM discovery_cache WHERE cache_key = ?",
                (cache_key,),
            ).fetchone()
            if not row:
                return None
            if float(row["expires_at"]) < ts:
                return None
            return {
                "source_id": str(row["source_id"]),
                "query_text": str(row["query_text"]),
                "payload": json.loads(row["payload_json"]),
                "created_at": float(row["created_at"]),
                "expires_at": float(row["expires_at"]),
            }

    def set_discovery_cache(
        self,
        *,
        cache_key: str,
        source_id: str,
        query_text: str,
        payload: Any,
        ttl_s: int,
        now: Optional[float] = None,
    ) -> None:
        ts = time.time() if now is None else now
        expires = ts + max(1, int(ttl_s))
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO discovery_cache (cache_key, source_id, query_text, payload_json, created_at, expires_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(cache_key) DO UPDATE SET
                    payload_json=excluded.payload_json,
                    created_at=excluded.created_at,
                    expires_at=excluded.expires_at
                """,
                (cache_key, source_id, query_text, json.dumps(payload), ts, expires),
            )

    def purge_expired_discovery_cache(self, *, now: Optional[float] = None) -> int:
        ts = time.time() if now is None else now
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM discovery_cache WHERE expires_at < ?", (ts,))
            return int(cur.rowcount)

    def upsert_external_candidate(self, cand: Dict[str, Any]) -> str:
        now = time.time()
        source_id = str(cand["source_id"])
        source_url = str(cand["source_url"])
        revision = str(cand.get("revision") or "")
        cand_id = str(
            cand.get("id")
            or hashlib.sha256(f"{source_id}|{source_url}|{revision}".encode("utf-8")).hexdigest()[:16]
        )
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO external_candidates (
                    id, source_id, adapter, name, description, repo, revision, path,
                    source_url, download_url, license, stars, content_fingerprint,
                    metadata_json, status, discovered_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(source_id, source_url, revision) DO UPDATE SET
                    name=excluded.name,
                    description=excluded.description,
                    download_url=excluded.download_url,
                    license=excluded.license,
                    stars=excluded.stars,
                    metadata_json=excluded.metadata_json,
                    updated_at=excluded.updated_at
                """,
                (
                    cand_id,
                    source_id,
                    str(cand.get("adapter") or "unknown"),
                    str(cand["name"]),
                    str(cand.get("description") or ""),
                    str(cand.get("repo") or ""),
                    revision,
                    str(cand.get("path") or ""),
                    source_url,
                    str(cand.get("download_url") or ""),
                    str(cand.get("license") or "UNKNOWN"),
                    int(cand.get("stars") or 0),
                    str(cand.get("content_fingerprint") or ""),
                    json.dumps(cand.get("metadata") or {}),
                    str(cand.get("status") or "discovered"),
                    now,
                    now,
                ),
            )
            row = conn.execute(
                "SELECT id FROM external_candidates WHERE source_id = ? AND source_url = ? AND revision = ?",
                (source_id, source_url, revision),
            ).fetchone()
            return str(row["id"]) if row else cand_id

    def get_external_candidate(self, candidate_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM external_candidates WHERE id = ?", (candidate_id,)).fetchone()
            if not row:
                return None
            d = dict(row)
            d["metadata"] = json.loads(d.pop("metadata_json", "{}") or "{}")
            return d

    # ── Phase C: Validation evidence ──────────────────────────────────────────

    def record_validation_evidence(
        self,
        *,
        target_name: str,
        target_type: str,
        package_sha256: str,
        passed: bool,
        schema_ok: bool,
        security_ok: bool,
        portability_ok: bool,
        redundancy_ok: bool,
        baseline_score: float,
        candidate_score: float,
        details: Dict[str, Any],
    ) -> int:
        now = time.time()
        delta = round(float(candidate_score) - float(baseline_score), 4)
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO validation_evidence (
                    target_name, target_type, package_sha256, passed,
                    schema_ok, security_ok, portability_ok, redundancy_ok,
                    baseline_score, candidate_score, delta_score, details_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    target_name,
                    target_type,
                    package_sha256,
                    1 if passed else 0,
                    1 if schema_ok else 0,
                    1 if security_ok else 0,
                    1 if portability_ok else 0,
                    1 if redundancy_ok else 0,
                    float(baseline_score),
                    float(candidate_score),
                    delta,
                    json.dumps(details),
                    now,
                ),
            )
            return int(cur.lastrowid)

    def get_latest_validation(self, target_name: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM validation_evidence WHERE target_name = ? ORDER BY created_at DESC, id DESC LIMIT 1",
                (target_name,),
            ).fetchone()
            if not row:
                return None
            d = dict(row)
            d["details"] = json.loads(d.pop("details_json", "{}") or "{}")
            return d

    def get_latest_validation_for_sha(self, target_name: str, package_sha256: str) -> Optional[Dict[str, Any]]:
        if not package_sha256:
            return None
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT * FROM validation_evidence
                WHERE target_name = ? AND package_sha256 = ?
                ORDER BY created_at DESC, id DESC LIMIT 1
                """,
                (target_name, package_sha256),
            ).fetchone()
            if not row:
                return None
            d = dict(row)
            d["details"] = json.loads(d.pop("details_json", "{}") or "{}")
            return d

    # ── Phase E: Extracted lessons ────────────────────────────────────────────

    def upsert_extracted_lesson(
        self,
        *,
        lesson_hash: str,
        harness: str,
        title: str,
        summary: str,
        workflow_steps: List[str],
        redactions: List[str],
        matched_skill: Optional[str],
        action_taken: str,
    ) -> Tuple[str, bool, int]:
        """Insert or increment an extracted lesson. Returns (id, is_new, occurrences)."""
        now = time.time()
        lid = lesson_hash[:16]
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT id, occurrences FROM extracted_lessons WHERE lesson_hash = ?",
                (lesson_hash,),
            ).fetchone()
            if existing:
                occ = int(existing["occurrences"]) + 1
                conn.execute(
                    "UPDATE extracted_lessons SET occurrences = ?, updated_at = ? WHERE lesson_hash = ?",
                    (occ, now, lesson_hash),
                )
                return str(existing["id"]), False, occ
            conn.execute(
                """
                INSERT INTO extracted_lessons (
                    id, lesson_hash, harness, title, summary, workflow_steps_json,
                    redactions_json, matched_skill, action_taken, occurrences, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?)
                """,
                (
                    lid,
                    lesson_hash,
                    harness,
                    title,
                    summary,
                    json.dumps(workflow_steps),
                    json.dumps(redactions),
                    matched_skill,
                    action_taken,
                    now,
                    now,
                ),
            )
            return lid, True, 1

    def list_extracted_lessons(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM extracted_lessons ORDER BY updated_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
            out: List[Dict[str, Any]] = []
            for r in rows:
                d = dict(r)
                d["workflow_steps"] = json.loads(d.pop("workflow_steps_json", "[]") or "[]")
                d["redactions"] = json.loads(d.pop("redactions_json", "[]") or "[]")
                out.append(d)
            return out

    def list_external_candidates(
        self,
        *,
        status: Optional[str] = None,
        limit: int = 50,
    ) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            if status:
                rows = conn.execute(
                    "SELECT * FROM external_candidates WHERE status = ? ORDER BY updated_at DESC LIMIT ?",
                    (status, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM external_candidates ORDER BY updated_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            out: List[Dict[str, Any]] = []
            for r in rows:
                d = dict(r)
                d["metadata"] = json.loads(d.pop("metadata_json", "{}") or "{}")
                out.append(d)
            return out

    # ── Phase B: Inspection reports & provenance ─────────────────────────────

    def update_external_candidate_status(
        self,
        candidate_id: str,
        status: str,
        *,
        content_fingerprint: Optional[str] = None,
        license_detected: Optional[str] = None,
    ) -> None:
        now = time.time()
        with self._connect() as conn:
            if content_fingerprint is not None and license_detected is not None:
                conn.execute(
                    "UPDATE external_candidates SET status=?, content_fingerprint=?, license=?, updated_at=? WHERE id=?",
                    (status, content_fingerprint, license_detected, now, candidate_id),
                )
            elif content_fingerprint is not None:
                conn.execute(
                    "UPDATE external_candidates SET status=?, content_fingerprint=?, updated_at=? WHERE id=?",
                    (status, content_fingerprint, now, candidate_id),
                )
            else:
                conn.execute(
                    "UPDATE external_candidates SET status=?, updated_at=? WHERE id=?",
                    (status, now, candidate_id),
                )

    def record_inspection_report(
        self,
        *,
        candidate_id: str,
        package_sha256: str,
        verdict: str,
        risk_level: str,
        findings: List[Dict[str, Any]],
        files: List[Dict[str, Any]],
        license_detected: str,
    ) -> int:
        now = time.time()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO inspection_reports (
                    candidate_id, package_sha256, verdict, risk_level,
                    findings_json, files_json, license_detected, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    candidate_id,
                    package_sha256,
                    verdict,
                    risk_level,
                    json.dumps(findings),
                    json.dumps(files),
                    license_detected,
                    now,
                ),
            )
            return int(cur.lastrowid)

    def get_latest_inspection(self, candidate_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM inspection_reports WHERE candidate_id = ? ORDER BY created_at DESC LIMIT 1",
                (candidate_id,),
            ).fetchone()
            if not row:
                return None
            d = dict(row)
            d["findings"] = json.loads(d.pop("findings_json", "[]") or "[]")
            d["files"] = json.loads(d.pop("files_json", "[]") or "[]")
            return d

    def upsert_skill_provenance(
        self,
        *,
        skill_name: str,
        origin_type: str,
        package_sha256: str,
        source_id: str = "",
        source_url: str = "",
        repo: str = "",
        revision: str = "",
        path: str = "",
        license_name: str = "UNKNOWN",
        candidate_id: str = "",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        now = time.time()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO skill_provenance (
                    skill_name, origin_type, source_id, source_url, repo, revision, path,
                    license, package_sha256, candidate_id, imported_at, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(skill_name) DO UPDATE SET
                    origin_type=excluded.origin_type,
                    source_id=excluded.source_id,
                    source_url=excluded.source_url,
                    repo=excluded.repo,
                    revision=excluded.revision,
                    path=excluded.path,
                    license=excluded.license,
                    package_sha256=excluded.package_sha256,
                    candidate_id=excluded.candidate_id,
                    imported_at=excluded.imported_at,
                    metadata_json=excluded.metadata_json
                """,
                (
                    skill_name,
                    origin_type,
                    source_id,
                    source_url,
                    repo,
                    revision,
                    path,
                    license_name,
                    package_sha256,
                    candidate_id,
                    now,
                    json.dumps(metadata or {}),
                ),
            )

    def get_skill_provenance(self, skill_name: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM skill_provenance WHERE skill_name = ?",
                (skill_name,),
            ).fetchone()
            if not row:
                return None
            d = dict(row)
            d["metadata"] = json.loads(d.pop("metadata_json", "{}") or "{}")
            return d

    # ── Phase C: Validation evidence ──────────────────────────────────────────

    def record_validation_evidence(
        self,
        *,
        target_name: str,
        target_type: str,
        package_sha256: str,
        passed: bool,
        schema_ok: bool,
        security_ok: bool,
        portability_ok: bool,
        redundancy_ok: bool,
        baseline_score: float,
        candidate_score: float,
        details: Dict[str, Any],
    ) -> int:
        now = time.time()
        delta = round(float(candidate_score) - float(baseline_score), 4)
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO validation_evidence (
                    target_name, target_type, package_sha256, passed,
                    schema_ok, security_ok, portability_ok, redundancy_ok,
                    baseline_score, candidate_score, delta_score, details_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    target_name,
                    target_type,
                    package_sha256,
                    1 if passed else 0,
                    1 if schema_ok else 0,
                    1 if security_ok else 0,
                    1 if portability_ok else 0,
                    1 if redundancy_ok else 0,
                    float(baseline_score),
                    float(candidate_score),
                    delta,
                    json.dumps(details),
                    now,
                ),
            )
            return int(cur.lastrowid)

    def get_latest_validation(self, target_name: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM validation_evidence WHERE target_name = ? ORDER BY created_at DESC, id DESC LIMIT 1",
                (target_name,),
            ).fetchone()
            if not row:
                return None
            d = dict(row)
            d["details"] = json.loads(d.pop("details_json", "{}") or "{}")
            return d

    def get_latest_validation_for_sha(self, target_name: str, package_sha256: str) -> Optional[Dict[str, Any]]:
        if not package_sha256:
            return None
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT * FROM validation_evidence
                WHERE target_name = ? AND package_sha256 = ?
                ORDER BY created_at DESC, id DESC LIMIT 1
                """,
                (target_name, package_sha256),
            ).fetchone()
            if not row:
                return None
            d = dict(row)
            d["details"] = json.loads(d.pop("details_json", "{}") or "{}")
            return d

    # ── Phase E: Extracted lessons ────────────────────────────────────────────

    def upsert_extracted_lesson(
        self,
        *,
        lesson_hash: str,
        harness: str,
        title: str,
        summary: str,
        workflow_steps: List[str],
        redactions: List[str],
        matched_skill: Optional[str],
        action_taken: str,
    ) -> Tuple[str, bool, int]:
        """Insert or increment an extracted lesson. Returns (id, is_new, occurrences)."""
        now = time.time()
        lid = lesson_hash[:16]
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT id, occurrences FROM extracted_lessons WHERE lesson_hash = ?",
                (lesson_hash,),
            ).fetchone()
            if existing:
                occ = int(existing["occurrences"]) + 1
                conn.execute(
                    "UPDATE extracted_lessons SET occurrences = ?, updated_at = ? WHERE lesson_hash = ?",
                    (occ, now, lesson_hash),
                )
                return str(existing["id"]), False, occ
            conn.execute(
                """
                INSERT INTO extracted_lessons (
                    id, lesson_hash, harness, title, summary, workflow_steps_json,
                    redactions_json, matched_skill, action_taken, occurrences, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?)
                """,
                (
                    lid,
                    lesson_hash,
                    harness,
                    title,
                    summary,
                    json.dumps(workflow_steps),
                    json.dumps(redactions),
                    matched_skill,
                    action_taken,
                    now,
                    now,
                ),
            )
            return lid, True, 1

    def list_extracted_lessons(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM extracted_lessons ORDER BY updated_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
            out: List[Dict[str, Any]] = []
            for r in rows:
                d = dict(r)
                d["workflow_steps"] = json.loads(d.pop("workflow_steps_json", "[]") or "[]")
                d["redactions"] = json.loads(d.pop("redactions_json", "[]") or "[]")
                out.append(d)
            return out

    def find_provenance_by_hash(self, package_sha256: str) -> Optional[Dict[str, Any]]:
        if not package_sha256:
            return None
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM skill_provenance WHERE package_sha256 = ? LIMIT 1",
                (package_sha256,),
            ).fetchone()
            if not row:
                return None
            d = dict(row)
            d["metadata"] = json.loads(d.pop("metadata_json", "{}") or "{}")
            return d

    def resolve_restored_skill_version(self, skill_name: str, content_hash: str) -> int:
        """Preserve historical version identity when an archived skill is restored to active roots."""
        with self._connect() as conn:
            has_sf3 = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='sf3_revisions'"
            ).fetchone()
            if has_sf3:
                r3 = conn.execute(
                    "SELECT version FROM sf3_revisions WHERE skill = ? AND entry_sha = ? ORDER BY version DESC LIMIT 1",
                    (skill_name, content_hash),
                ).fetchone()
                if r3:
                    return int(r3["version"])
            rows = conn.execute(
                "SELECT version, baseline_sha256, new_sha256 FROM skill_versions WHERE skill_name = ? ORDER BY id DESC",
                (skill_name,),
            ).fetchall()
            if not rows:
                return 1
            for r in rows:
                if str(r["new_sha256"]) == content_hash:
                    return int(r["version"])
            oldest = rows[-1]
            if int(oldest["version"]) == 2 and str(oldest["baseline_sha256"]) == content_hash:
                return 1
            max_v = max(int(r["version"]) for r in rows)
            return max_v + 1

    def get_skill_raw(self, name: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM skills WHERE name = ?", (name,)).fetchone()
            if not row:
                return None
            d = dict(row)
            emb = d.get("embedding")
            d["embedding"] = emb.hex() if isinstance(emb, (bytes, bytearray, memoryview)) else None
            return d

    def restore_skill_row_snapshot(self, name: str, snapshot: Optional[Dict[str, Any]]) -> None:
        """Deterministically restore or delete a skill row and FTS entry during interrupted-operation compensation."""
        with self._connect() as conn:
            conn.execute("DELETE FROM skills WHERE name = ?", (name,))
            conn.execute("DELETE FROM skills_fts WHERE name = ?", (name,))
            if snapshot is not None:
                raw_emb = snapshot.get("embedding")
                if isinstance(raw_emb, str):
                    emb_blob: Optional[bytes] = bytes.fromhex(raw_emb) if raw_emb else None
                elif isinstance(raw_emb, (bytes, bytearray, memoryview)):
                    emb_blob = bytes(raw_emb)
                else:
                    emb_blob = None
                conn.execute(
                    """
                    INSERT INTO skills (
                        name, canonical_path, root_index, content_hash, description,
                        skill_card, role, tags, token_est, embedding, dim, version, lint_json, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        snapshot["name"],
                        snapshot["canonical_path"],
                        int(snapshot["root_index"]),
                        snapshot["content_hash"],
                        snapshot["description"],
                        snapshot["skill_card"],
                        snapshot["role"],
                        snapshot["tags"],
                        int(snapshot["token_est"]),
                        emb_blob,
                        int(snapshot["dim"]),
                        int(snapshot["version"]),
                        snapshot["lint_json"],
                        float(snapshot["updated_at"]),
                    ),
                )
                conn.execute(
                    "INSERT INTO skills_fts (name, description, skill_card, tags) VALUES (?, ?, ?, ?)",
                    (
                        snapshot["name"],
                        snapshot["description"],
                        snapshot["skill_card"],
                        snapshot["tags"],
                    ),
                )

    # ── Phase C: Validation evidence ──────────────────────────────────────────

    def record_validation_evidence(
        self,
        *,
        target_name: str,
        target_type: str,
        package_sha256: str,
        passed: bool,
        schema_ok: bool,
        security_ok: bool,
        portability_ok: bool,
        redundancy_ok: bool,
        baseline_score: float,
        candidate_score: float,
        details: Dict[str, Any],
    ) -> int:
        now = time.time()
        delta = round(float(candidate_score) - float(baseline_score), 4)
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO validation_evidence (
                    target_name, target_type, package_sha256, passed,
                    schema_ok, security_ok, portability_ok, redundancy_ok,
                    baseline_score, candidate_score, delta_score, details_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    target_name,
                    target_type,
                    package_sha256,
                    1 if passed else 0,
                    1 if schema_ok else 0,
                    1 if security_ok else 0,
                    1 if portability_ok else 0,
                    1 if redundancy_ok else 0,
                    float(baseline_score),
                    float(candidate_score),
                    delta,
                    json.dumps(details),
                    now,
                ),
            )
            return int(cur.lastrowid)

    def get_latest_validation(self, target_name: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM validation_evidence WHERE target_name = ? ORDER BY created_at DESC, id DESC LIMIT 1",
                (target_name,),
            ).fetchone()
            if not row:
                return None
            d = dict(row)
            d["details"] = json.loads(d.pop("details_json", "{}") or "{}")
            return d

    def get_latest_validation_for_sha(self, target_name: str, package_sha256: str) -> Optional[Dict[str, Any]]:
        if not package_sha256:
            return None
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT * FROM validation_evidence
                WHERE target_name = ? AND package_sha256 = ?
                ORDER BY created_at DESC, id DESC LIMIT 1
                """,
                (target_name, package_sha256),
            ).fetchone()
            if not row:
                return None
            d = dict(row)
            d["details"] = json.loads(d.pop("details_json", "{}") or "{}")
            return d

    # ── Phase E: Extracted lessons ────────────────────────────────────────────

    def upsert_extracted_lesson(
        self,
        *,
        lesson_hash: str,
        harness: str,
        title: str,
        summary: str,
        workflow_steps: List[str],
        redactions: List[str],
        matched_skill: Optional[str],
        action_taken: str,
    ) -> Tuple[str, bool, int]:
        """Insert or increment an extracted lesson. Returns (id, is_new, occurrences)."""
        now = time.time()
        lid = lesson_hash[:16]
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT id, occurrences FROM extracted_lessons WHERE lesson_hash = ?",
                (lesson_hash,),
            ).fetchone()
            if existing:
                occ = int(existing["occurrences"]) + 1
                conn.execute(
                    "UPDATE extracted_lessons SET occurrences = ?, updated_at = ? WHERE lesson_hash = ?",
                    (occ, now, lesson_hash),
                )
                return str(existing["id"]), False, occ
            conn.execute(
                """
                INSERT INTO extracted_lessons (
                    id, lesson_hash, harness, title, summary, workflow_steps_json,
                    redactions_json, matched_skill, action_taken, occurrences, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?)
                """,
                (
                    lid,
                    lesson_hash,
                    harness,
                    title,
                    summary,
                    json.dumps(workflow_steps),
                    json.dumps(redactions),
                    matched_skill,
                    action_taken,
                    now,
                    now,
                ),
            )
            return lid, True, 1

    def list_extracted_lessons(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM extracted_lessons ORDER BY updated_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
            out: List[Dict[str, Any]] = []
            for r in rows:
                d = dict(r)
                d["workflow_steps"] = json.loads(d.pop("workflow_steps_json", "[]") or "[]")
                d["redactions"] = json.loads(d.pop("redactions_json", "[]") or "[]")
                out.append(d)
            return out

    # ── Skill index operations ────────────────────────────────────────────────

    def get_existing_hashes(self) -> Dict[str, Tuple[str, int, str]]:
        """Return {skill_name: (content_hash, version, canonical_path)} for incremental reindexing."""
        with self._connect() as conn:
            rows = conn.execute("SELECT name, content_hash, version, canonical_path FROM skills").fetchall()
            return {r["name"]: (r["content_hash"], int(r["version"]), str(r["canonical_path"])) for r in rows}

    def update_skill_path(self, name: str, canonical_path: str, root_index: int) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE skills SET canonical_path = ?, root_index = ?, updated_at = ? WHERE name = ?",
                (canonical_path, root_index, time.time(), name),
            )

    def upsert_skill(
        self,
        *,
        name: str,
        canonical_path: str,
        root_index: int,
        content_hash: str,
        description: str,
        skill_card: str,
        role: str,
        tags: str,
        token_est: int,
        embedding: Sequence[float] | None,
        lint_findings: List[Dict[str, Any]],
        version: int = 1,
    ) -> None:
        now = time.time()
        blob = pack_vector(embedding) if embedding else None
        dim = len(embedding) if embedding else 0
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO skills (
                    name, canonical_path, root_index, content_hash, description,
                    skill_card, role, tags, token_est, embedding, dim, version, lint_json, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(name) DO UPDATE SET
                    canonical_path=excluded.canonical_path,
                    root_index=excluded.root_index,
                    content_hash=excluded.content_hash,
                    description=excluded.description,
                    skill_card=excluded.skill_card,
                    role=excluded.role,
                    tags=excluded.tags,
                    token_est=excluded.token_est,
                    embedding=excluded.embedding,
                    dim=excluded.dim,
                    lint_json=excluded.lint_json,
                    updated_at=excluded.updated_at
                """,
                (
                    name,
                    canonical_path,
                    root_index,
                    content_hash,
                    description,
                    skill_card,
                    role,
                    tags,
                    token_est,
                    blob,
                    dim,
                    version,
                    json.dumps(lint_findings),
                    now,
                ),
            )
            conn.execute("DELETE FROM skills_fts WHERE name = ?", (name,))
            conn.execute(
                "INSERT INTO skills_fts (name, description, skill_card, tags) VALUES (?, ?, ?, ?)",
                (name, description, skill_card, tags),
            )

    def prune_missing_skills(self, active_names: set[str]) -> int:
        with self._connect() as conn:
            existing = {r["name"] for r in conn.execute("SELECT name FROM skills").fetchall()}
            stale = existing - active_names
            for name in stale:
                conn.execute("DELETE FROM skills WHERE name = ?", (name,))
                conn.execute("DELETE FROM skills_fts WHERE name = ?", (name,))
            return len(stale)

    def replace_duplicates_snapshot(self, rows: List[Tuple[str, str, str]]) -> None:
        now = time.time()
        with self._connect() as conn:
            conn.execute("DELETE FROM duplicates_snapshot")
            conn.executemany(
                "INSERT INTO duplicates_snapshot (skill_name, canonical_path, duplicate_path, updated_at) VALUES (?, ?, ?, ?)",
                [(n, c, d, now) for n, c, d in rows],
            )

    def get_duplicates_snapshot(self) -> List[Dict[str, str]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT skill_name, canonical_path, duplicate_path FROM duplicates_snapshot ORDER BY skill_name"
            ).fetchall()
            return [dict(r) for r in rows]

    def get_skill(self, name: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM skills WHERE name = ?", (name,)).fetchone()
            if not row:
                return None
            d = dict(row)
            d["lint_findings"] = json.loads(d.get("lint_json") or "[]")
            d["embedding_vec"] = unpack_vector(d.get("embedding"), int(d.get("dim") or 0))
            return d

    def list_all_skills(self, include_embeddings: bool = True) -> List[Dict[str, Any]]:
        cols = (
            "name, canonical_path, root_index, content_hash, description, skill_card, "
            "role, tags, token_est, version, lint_json, updated_at"
        )
        if include_embeddings:
            cols += ", embedding, dim"
        with self._connect() as conn:
            rows = conn.execute(f"SELECT {cols} FROM skills ORDER BY name").fetchall()
            out: List[Dict[str, Any]] = []
            for r in rows:
                d = dict(r)
                d["lint_findings"] = json.loads(d.get("lint_json") or "[]")
                if include_embeddings:
                    d["embedding_vec"] = unpack_vector(d.get("embedding"), int(d.get("dim") or 0))
                out.append(d)
            return out

    def count_skills(self) -> int:
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS n FROM skills").fetchone()
            return int(row["n"]) if row else 0

    def fts_search(self, query: str, limit: int = 30) -> List[Tuple[str, float]]:
        fts_q = _sanitize_fts_query(query)
        if not fts_q:
            return []
        with self._connect() as conn:
            try:
                rows = conn.execute(
                    """
                    SELECT name, bm25(skills_fts, 4.0, 2.5, 1.5, 2.0) AS score
                    FROM skills_fts
                    WHERE skills_fts MATCH ?
                    ORDER BY score ASC
                    LIMIT ?
                    """,
                    (fts_q, limit),
                ).fetchall()
            except sqlite3.OperationalError:
                return []
            # SQLite bm25 returns negative numbers where more negative = better match
            return [(r["name"], float(-r["score"])) for r in rows]

    # ── Pre-archive room ──────────────────────────────────────────────────────

    def upsert_pre_archive_skill(
        self,
        *,
        name: str,
        path: str,
        content_hash: str,
        description: str,
        skill_card: str,
        embedding: Sequence[float] | None,
    ) -> None:
        now = time.time()
        blob = pack_vector(embedding) if embedding else None
        dim = len(embedding) if embedding else 0
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO pre_archive_skills (
                    name, path, content_hash, description, skill_card, embedding, dim, archived_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(name) DO UPDATE SET
                    path=excluded.path,
                    content_hash=excluded.content_hash,
                    description=excluded.description,
                    skill_card=excluded.skill_card,
                    embedding=excluded.embedding,
                    dim=excluded.dim
                """,
                (name, path, content_hash, description, skill_card, blob, dim, now),
            )

    def prune_pre_archive(self, active_room_names: set[str]) -> int:
        with self._connect() as conn:
            existing = {r["name"] for r in conn.execute("SELECT name FROM pre_archive_skills").fetchall()}
            stale = existing - active_room_names
            for name in stale:
                conn.execute("DELETE FROM pre_archive_skills WHERE name = ?", (name,))
            return len(stale)

    def list_pre_archive_skills(self) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM pre_archive_skills ORDER BY name").fetchall()
            out: List[Dict[str, Any]] = []
            for r in rows:
                d = dict(r)
                d["embedding_vec"] = unpack_vector(d.get("embedding"), int(d.get("dim") or 0))
                out.append(d)
            return out

    # ── Append-only telemetry ─────────────────────────────────────────────────

    def log_query_and_suggestions(
        self,
        *,
        mode: str,
        intent: str,
        project_signals: List[str],
        top_score: float,
        judged: bool,
        suggested_skill: Optional[str],
        no_fit: bool,
        room_match: Optional[str],
        suggestions: List[Dict[str, Any]],
    ) -> int:
        now = time.time()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO query_log (
                    ts, mode, intent, project_signals, top_score, judged,
                    suggested_skill, no_fit, room_match
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now,
                    mode,
                    intent,
                    json.dumps(project_signals),
                    float(top_score),
                    1 if judged else 0,
                    suggested_skill,
                    1 if no_fit else 0,
                    room_match,
                ),
            )
            qid = int(cur.lastrowid)
            for idx, item in enumerate(suggestions, start=1):
                if item.get("wildcard"):
                    continue
                conn.execute(
                    """
                    INSERT INTO suggest_log (
                        query_id, ts, skill_name, rank, rrf_score, cosine_score, judge_fit
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        qid,
                        now,
                        item["name"],
                        idx,
                        float(item.get("rrf_score", 0.0)),
                        float(item.get("cosine_score", 0.0)),
                        item.get("judge_fit"),
                    ),
                )
            return qid

    def log_fetch(self, *, skill_name: str, mode: str = "full", query_id: Optional[int] = None) -> int:
        now = time.time()
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO fetch_log (ts, skill_name, mode, query_id) VALUES (?, ?, ?, ?)",
                (now, skill_name, mode, query_id),
            )
            return int(cur.lastrowid)

    def log_outcome(
        self,
        *,
        skill_name: str,
        outcome: str,
        note: Optional[str] = None,
        failure_type: Optional[str] = None,
        intent: Optional[str] = None,
        harness: str = "",
        query_id: Optional[int] = None,
        max_anchors: int = 15,
    ) -> int:
        if outcome not in VALID_OUTCOMES:
            raise ValueError(f"outcome must be one of {VALID_OUTCOMES}, got {outcome!r}")
        if failure_type is not None and failure_type not in VALID_FAILURE_TYPES:
            raise ValueError(f"failure_type must be one of {VALID_FAILURE_TYPES}, got {failure_type!r}")
        now = time.time()
        with self._connect() as conn:
            row = conn.execute("SELECT version FROM skills WHERE name = ?", (skill_name,)).fetchone()
            version = int(row["version"]) if row else 1
            # Never guess intent from latest suggest_log on unlinked legacy reports (prevents attribution races).
            # Only attribute intent when explicitly provided or bound to an explicit query_id.
            effective_intent = (intent or "").strip()
            if not effective_intent and query_id is not None:
                qrow = conn.execute(
                    """
                    SELECT q.intent
                    FROM suggest_log s
                    JOIN query_log q ON q.id = s.query_id
                    WHERE s.query_id = ? AND s.skill_name = ?
                    LIMIT 1
                    """,
                    (int(query_id), skill_name),
                ).fetchone()
                if qrow:
                    effective_intent = str(qrow["intent"])

            cur = conn.execute(
                """
                INSERT INTO outcome_log (
                    ts, skill_name, outcome, failure_type, intent, note, skill_version, harness
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (now, skill_name, outcome, failure_type, effective_intent or None, note, version, harness),
            )
            oid = int(cur.lastrowid)

            # Update per-skill Golden Anchor Pool on confirmed wins
            if outcome == "worked" and effective_intent:
                ihash = hashlib.sha256(effective_intent.lower().encode("utf-8")).hexdigest()[:16]
                conn.execute(
                    """
                    INSERT INTO golden_anchors (skill_name, intent, intent_hash, context_note, ts)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(skill_name, intent_hash) DO UPDATE SET
                        ts=excluded.ts,
                        context_note=CASE WHEN excluded.context_note != '' THEN excluded.context_note ELSE golden_anchors.context_note END
                    """,
                    (skill_name, effective_intent, ihash, (note or "").strip(), now),
                )
                # Cap pool to newest N entries
                conn.execute(
                    """
                    DELETE FROM golden_anchors
                    WHERE skill_name = ? AND id NOT IN (
                        SELECT id FROM golden_anchors
                        WHERE skill_name = ?
                        ORDER BY ts DESC LIMIT ?
                    )
                    """,
                    (skill_name, skill_name, max_anchors),
                )
            return oid

    def get_golden_anchors(self, skill_name: str) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT skill_name, intent, context_note, ts FROM golden_anchors WHERE skill_name = ? ORDER BY ts DESC",
                (skill_name,),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_unreported_fetches(self, limit: int = 3) -> List[str]:
        """Return recently fetched skills that have no subsequent outcome_log entry."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT f.skill_name, MAX(f.ts) AS last_fetch
                FROM fetch_log f
                WHERE NOT EXISTS (
                    SELECT 1 FROM outcome_log o
                    WHERE o.skill_name = f.skill_name AND o.ts >= f.ts
                )
                GROUP BY f.skill_name
                ORDER BY last_fetch DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            return [str(r["skill_name"]) for r in rows]

    def get_recent_recency_penalties(self, window: int = 12) -> Dict[str, int]:
        """Count recent appearances in the last `window` find queries, EXCLUDING skills that just worked."""
        with self._connect() as conn:
            qids = [
                int(r["id"])
                for r in conn.execute(
                    "SELECT id FROM query_log WHERE mode = 'find' ORDER BY id DESC LIMIT ?",
                    (window,),
                ).fetchall()
            ]
            if not qids:
                return {}
            placeholders = ",".join("?" for _ in qids)
            rows = conn.execute(
                f"""
                SELECT s.skill_name, MAX(s.ts) AS last_s_ts, COUNT(*) AS cnt
                FROM suggest_log s
                WHERE s.query_id IN ({placeholders})
                GROUP BY s.skill_name
                """,
                qids,
            ).fetchall()
            penalties: Dict[str, int] = {}
            for r in rows:
                sname = str(r["skill_name"])
                last_s_ts = float(r["last_s_ts"])
                # Smart recency: a confirmed 'worked' outcome after or during the window clears penalty!
                win_row = conn.execute(
                    """
                    SELECT 1 FROM outcome_log
                    WHERE skill_name = ? AND outcome = 'worked' AND ts >= ?
                    LIMIT 1
                    """,
                    (sname, last_s_ts - 3600.0),
                ).fetchone()
                if not win_row:
                    penalties[sname] = int(r["cnt"])
            return penalties

    def get_current_version_outcomes(self) -> Dict[str, Dict[str, int]]:
        """Return {skill_name: {worked, wrong_match, used_and_failed}} scoped to each skill's current version."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT o.skill_name, o.outcome, COUNT(*) AS cnt
                FROM outcome_log o
                JOIN skills s ON s.name = o.skill_name AND o.skill_version = s.version
                GROUP BY o.skill_name, o.outcome
                """
            ).fetchall()
            out: Dict[str, Dict[str, int]] = {}
            for r in rows:
                bucket = out.setdefault(
                    str(r["skill_name"]),
                    {"worked": 0, "wrong_match": 0, "used_and_failed": 0},
                )
                bucket[str(r["outcome"])] = int(r["cnt"])
            return out

    def bump_skill_version(
        self,
        *,
        skill_name: str,
        change_type: str,
        baseline_sha256: str,
        new_sha256: str,
        summary: str = "",
        backup_path: str = "",
    ) -> int:
        now = time.time()
        with self._connect() as conn:
            row = conn.execute("SELECT version FROM skills WHERE name = ?", (skill_name,)).fetchone()
            max_hist_row = conn.execute(
                "SELECT COALESCE(MAX(version), 0) AS mv FROM skill_versions WHERE skill_name = ?",
                (skill_name,),
            ).fetchone()
            max_hist = int(max_hist_row["mv"]) if max_hist_row else 0
            has_sf3 = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='sf3_revisions'"
            ).fetchone()
            if has_sf3:
                r3 = conn.execute(
                    "SELECT COALESCE(MAX(version), 0) AS mv FROM sf3_revisions WHERE skill = ?",
                    (skill_name,),
                ).fetchone()
                if r3:
                    max_hist = max(max_hist, int(r3["mv"]))
            cur_ver = int(row["version"]) if row else 1
            new_ver = max(cur_ver, max_hist) + 1
            conn.execute("UPDATE skills SET version = ? WHERE name = ?", (new_ver, skill_name))
            conn.execute(
                """
                INSERT INTO skill_versions (
                    skill_name, version, change_type, baseline_sha256, new_sha256, summary, ts
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    skill_name,
                    new_ver,
                    change_type,
                    baseline_sha256,
                    new_sha256,
                    f"{summary}|backup={backup_path}" if backup_path else summary,
                    now,
                ),
            )
            return new_ver

    def get_skill_versions(self, skill_name: str) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM skill_versions WHERE skill_name = ? ORDER BY version DESC",
                (skill_name,),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_outcomes_for_skill(self, skill_name: str, *, current_version_only: bool = True) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            if current_version_only:
                rows = conn.execute(
                    """
                    SELECT o.*
                    FROM outcome_log o
                    JOIN skills s ON s.name = o.skill_name AND o.skill_version = s.version
                    WHERE o.skill_name = ?
                    ORDER BY o.ts DESC
                    """,
                    (skill_name,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM outcome_log WHERE skill_name = ? ORDER BY ts DESC",
                    (skill_name,),
                ).fetchall()
            return [dict(r) for r in rows]

    def get_summary_stats(self) -> Dict[str, Any]:
        with self._connect() as conn:
            total_skills = int(conn.execute("SELECT COUNT(*) FROM skills").fetchone()[0])
            room_skills = int(conn.execute("SELECT COUNT(*) FROM pre_archive_skills").fetchone()[0])
            total_queries = int(conn.execute("SELECT COUNT(*) FROM query_log").fetchone()[0])
            find_queries = int(conn.execute("SELECT COUNT(*) FROM query_log WHERE mode='find'").fetchone()[0])
            total_fetches = int(conn.execute("SELECT COUNT(*) FROM fetch_log").fetchone()[0])
            outcomes = {
                r["outcome"]: int(r["cnt"])
                for r in conn.execute("SELECT outcome, COUNT(*) AS cnt FROM outcome_log GROUP BY outcome").fetchall()
            }
            surfaced = int(
                conn.execute(
                    "SELECT COUNT(DISTINCT s.skill_name) FROM suggest_log s JOIN skills k ON k.name = s.skill_name"
                ).fetchone()[0]
            )
            return {
                "skills_indexed": total_skills,
                "pre_archive_skills": room_skills,
                "queries_total": total_queries,
                "find_queries": find_queries,
                "fetches_total": total_fetches,
                "outcomes": {
                    "worked": outcomes.get("worked", 0),
                    "wrong_match": outcomes.get("wrong_match", 0),
                    "used_and_failed": outcomes.get("used_and_failed", 0),
                },
                "skills_surfaced_ever": surfaced,
                "skills_never_surfaced": max(0, total_skills - surfaced),
                "unreported_fetches": self.get_unreported_fetches(limit=5),
            }
