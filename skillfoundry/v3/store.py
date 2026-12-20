"""Typed SQLite v3 store over sf3_revisions, sf3_heads, sf3_edges, sf3_decisions, sf3_evaluations, sf3_operations, sf3_cache, and sf3_events."""
from __future__ import annotations

import json
import math
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

from skillfoundry.v3.identity import canonical_sha256, sanitize_identifier
from skillfoundry.v3.migrate import ensure_v3_migrated


class V3Error(Exception):
    def __init__(self, code: str, message: str, *, retryable: bool = False) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.retryable = retryable

    def to_envelope(self, request_id: str) -> Dict[str, Any]:
        return {
            "ok": False,
            "request_id": request_id,
            "error": {
                "code": self.code,
                "message": self.message[:1000],
                "retryable": bool(self.retryable),
            },
        }


class V3ConflictError(V3Error):
    def __init__(self, message: str = "Request ID reused with different content") -> None:
        super().__init__("CONFLICT", message, retryable=False)


class V3Store:
    """Transactional persistence wrapper over the 14 additive sf3_* tables."""

    def __init__(self, db_path: Path, *, auto_migrate: bool = True) -> None:
        self.db_path = Path(db_path)
        if auto_migrate:
            ensure_v3_migrated(self.db_path)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.execute("PRAGMA busy_timeout=15000;")
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    # ── Registry (sf3_revisions, sf3_heads, sf3_edges) ────────────────────────

    def upsert_revision_and_head(
        self,
        *,
        skill: str,
        version: int,
        package_sha: str,
        entry_sha: str,
        manifest: Dict[str, Any],
        state: str = "active",
        git_oid: str = "local",
        object_ref: str = "vault",
        source_revision: Optional[str] = None,
        now_ms: Optional[int] = None,
    ) -> int:
        ts_ms = int(now_ms if now_ms is not None else time.time() * 1000)
        manifest_str = json.dumps(manifest, sort_keys=True, separators=(",", ":"))
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT package_sha FROM sf3_revisions WHERE skill = ? AND version = ?",
                (skill, version),
            ).fetchone()
            if existing is None:
                conn.execute(
                    """
                    INSERT INTO sf3_revisions(
                        skill, version, package_sha, entry_sha, git_oid, object_ref,
                        source_revision, manifest_json, created_ms
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        skill,
                        int(version),
                        package_sha,
                        entry_sha,
                        git_oid,
                        object_ref,
                        source_revision,
                        manifest_str,
                        ts_ms,
                    ),
                )
            elif str(existing["package_sha"]) != package_sha:
                raise V3Error("INTEGRITY", f"Immutable revision ({skill}@{version}) already bound to a different package_sha.")

            head = conn.execute("SELECT generation, version, package_sha, state FROM sf3_heads WHERE skill = ?", (skill,)).fetchone()
            if head is None:
                gen = 1
                conn.execute(
                    "INSERT INTO sf3_heads(skill, version, package_sha, state, generation, updated_ms) VALUES (?, ?, ?, ?, ?, ?)",
                    (skill, int(version), package_sha, state, gen, ts_ms),
                )
            else:
                gen = int(head["generation"])
                if (int(head["version"]), str(head["package_sha"]), str(head["state"])) != (int(version), package_sha, state):
                    gen += 1
                    conn.execute(
                        """
                        UPDATE sf3_heads
                        SET version = ?, package_sha = ?, state = ?, generation = ?, updated_ms = ?
                        WHERE skill = ?
                        """,
                        (int(version), package_sha, state, gen, ts_ms, skill),
                    )
            return gen

    def upsert_edge(
        self,
        *,
        skill: str,
        version: int,
        relation: str,
        peer: str,
        peer_version: int,
        contract: Optional[Dict[str, Any]] = None,
    ) -> None:
        if skill == peer:
            raise V3Error("INVALID", f"Self-edge forbidden on skill '{skill}'.")
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO sf3_edges(skill, version, relation, peer, peer_version, contract_json)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(skill, version, relation, peer, peer_version) DO UPDATE SET
                    contract_json = excluded.contract_json
                """,
                (
                    skill,
                    int(version),
                    relation,
                    peer,
                    int(peer_version),
                    json.dumps(contract or {}, sort_keys=True, separators=(",", ":")),
                ),
            )

    def get_active_catalog(self) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT h.skill, h.version, h.package_sha, h.state, h.generation, h.updated_ms,
                       r.entry_sha, r.git_oid, r.object_ref, r.source_revision, r.manifest_json
                FROM sf3_heads h
                JOIN sf3_revisions r ON r.skill = h.skill AND r.version = h.version AND r.package_sha = h.package_sha
                WHERE h.state = 'active'
                ORDER BY h.skill ASC
                """
            ).fetchall()
            out: List[Dict[str, Any]] = []
            for r in rows:
                d = dict(r)
                d["manifest"] = json.loads(d.pop("manifest_json"))
                out.append(d)
            return out

    def get_head(self, skill: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT h.skill, h.version, h.package_sha, h.state, h.generation, h.updated_ms,
                       r.entry_sha, r.git_oid, r.object_ref, r.source_revision, r.manifest_json
                FROM sf3_heads h
                JOIN sf3_revisions r ON r.skill = h.skill AND r.version = h.version AND r.package_sha = h.package_sha
                WHERE h.skill = ?
                """,
                (skill,),
            ).fetchone()
            if not row:
                return None
            d = dict(row)
            d["manifest"] = json.loads(d.pop("manifest_json"))
            return d

    def get_revision(self, skill: str, version: int) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM sf3_revisions WHERE skill = ? AND version = ?",
                (skill, int(version)),
            ).fetchone()
            if not row:
                return None
            d = dict(row)
            d["manifest"] = json.loads(d.pop("manifest_json"))
            return d

    def get_edges_for_catalog(self) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM sf3_edges ORDER BY skill, relation, peer").fetchall()
            out: List[Dict[str, Any]] = []
            for r in rows:
                d = dict(r)
                d["contract"] = json.loads(d.pop("contract_json"))
                out.append(d)
            return out

    def update_revision_manifest(self, *, skill: str, version: int, manifest: Dict[str, Any]) -> bool:
        """Update enriched metadata inside sf3_revisions.manifest_json without altering immutable package_sha."""
        manifest_str = json.dumps(manifest, sort_keys=True, separators=(",", ":"))
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE sf3_revisions SET manifest_json = ? WHERE skill = ? AND version = ?",
                (manifest_str, skill, int(version)),
            )
            return int(cur.rowcount) > 0

    def batch_apply_enrichment(
        self,
        *,
        edges: Sequence[Tuple[str, int, str, str, int, Optional[Dict[str, Any]]]],
        manifests: Sequence[Tuple[str, int, Dict[str, Any]]],
    ) -> int:
        """Atomically upsert enriched edges and manifests in a single SQLite transaction."""
        for skill, _, _, peer, _, _ in edges:
            if skill == peer:
                raise V3Error("INVALID", f"Self-edge forbidden on skill '{skill}'.")
        updated = 0
        with self._connect() as conn:
            if edges:
                conn.executemany(
                    """
                    INSERT INTO sf3_edges(skill, version, relation, peer, peer_version, contract_json)
                    VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(skill, version, relation, peer, peer_version) DO UPDATE SET
                        contract_json = excluded.contract_json
                    """,
                    [
                        (
                            s,
                            int(v),
                            rel,
                            peer,
                            int(pv),
                            json.dumps(contract or {}, sort_keys=True, separators=(",", ":")),
                        )
                        for s, v, rel, peer, pv, contract in edges
                    ],
                )
            for s, v, manifest in manifests:
                manifest_str = json.dumps(manifest, sort_keys=True, separators=(",", ":"))
                cur = conn.execute(
                    "UPDATE sf3_revisions SET manifest_json = ? WHERE skill = ? AND version = ?",
                    (manifest_str, s, int(v)),
                )
                if int(cur.rowcount) > 0:
                    updated += 1
        return updated

    # ── Decisions, Items, Results, Lessons (302_decisions.sql) ────────────────

    def get_existing_decision_by_request(
        self, workspace: str, actor: str, request_key: str, input_sha: str
    ) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT id, input_sha, response_json FROM sf3_decisions WHERE workspace = ? AND actor = ? AND request_key = ?",
                (workspace, actor, request_key),
            ).fetchone()
            if not row:
                return None
            if str(row["input_sha"]) != input_sha:
                raise V3ConflictError("Request ID reused with different content")
            return json.loads(row["response_json"])

    def record_decision(
        self,
        *,
        decision_id: str,
        workspace: str,
        request_key: str,
        input_sha: str,
        actor: str,
        model: str,
        policy_sha: str,
        catalog_sha: str,
        intent_clean: str,
        constraints: Dict[str, Any],
        action: str,
        reason: str,
        budget: int,
        response: Dict[str, Any],
        items: Sequence[Dict[str, Any]],
        query_id: Optional[int] = None,
        now_ms: Optional[int] = None,
    ) -> Dict[str, Any]:
        ts_ms = int(now_ms if now_ms is not None else time.time() * 1000)
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT input_sha, response_json FROM sf3_decisions WHERE workspace = ? AND actor = ? AND request_key = ?",
                (workspace, actor, request_key),
            ).fetchone()
            if existing is not None:
                if str(existing["input_sha"]) != input_sha:
                    raise V3ConflictError("Request ID reused with different content")
                return json.loads(existing["response_json"])

            conn.execute(
                """
                INSERT INTO sf3_decisions(
                    id, workspace, request_key, input_sha, actor, model, policy_sha, catalog_sha,
                    query_id, intent_clean, constraints_json, action, reason, budget, created_ms, response_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    decision_id,
                    workspace,
                    request_key,
                    input_sha,
                    actor,
                    model,
                    policy_sha,
                    catalog_sha,
                    query_id,
                    intent_clean,
                    json.dumps(constraints, sort_keys=True, separators=(",", ":")),
                    action,
                    reason[:1000],
                    max(0, int(budget)),
                    ts_ms,
                    json.dumps(response, sort_keys=True, separators=(",", ":")),
                ),
            )
            for idx, item in enumerate(items):
                conn.execute(
                    """
                    INSERT INTO sf3_items(decision, skill, version, package_sha, ordinal, chosen, cost)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        decision_id,
                        str(item["skill"]),
                        int(item["version"]),
                        str(item["package_sha"]),
                        idx,
                        1 if item.get("chosen") else 0,
                        max(0, int(item.get("cost", 0))),
                    ),
                )
        return response

    def get_decision_with_items(self, decision_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            drow = conn.execute("SELECT * FROM sf3_decisions WHERE id = ?", (decision_id,)).fetchone()
            if not drow:
                return None
            d = dict(drow)
            d["constraints"] = json.loads(d.pop("constraints_json"))
            d["response"] = json.loads(d.pop("response_json"))
            irows = conn.execute(
                "SELECT * FROM sf3_items WHERE decision = ? ORDER BY ordinal ASC",
                (decision_id,),
            ).fetchall()
            d["items"] = [dict(r) for r in irows]
            return d

    def record_result(
        self,
        *,
        result_id: str,
        decision_id: str,
        workspace: str,
        actor: str,
        skill: str,
        version: int,
        package_sha: str,
        request_key: str,
        input_sha: str,
        disposition: str,
        cause: Optional[str],
        evidence_sha: Optional[str],
        verified: bool,
        latency_ms: int,
        tokens: int,
        legacy_id: Optional[int] = None,
        now_ms: Optional[int] = None,
    ) -> Tuple[str, bool, bool]:
        """Record an attributed outcome against a chosen decision item, enforcing idempotency & conflict detection."""
        ts_ms = int(now_ms if now_ms is not None else time.time() * 1000)
        eff_verified = bool(verified and evidence_sha and len(evidence_sha) == 64)
        eff_ev_sha = evidence_sha if eff_verified else (evidence_sha if (evidence_sha and len(evidence_sha) == 64) else None)

        with self._connect() as conn:
            by_key = conn.execute(
                "SELECT id, input_sha, verified, disposition FROM sf3_results WHERE decision = ? AND key = ?",
                (decision_id, request_key),
            ).fetchone()
            if by_key is not None:
                if str(by_key["input_sha"]) != input_sha:
                    raise V3ConflictError("Request ID reused with different content")
                v_flag = bool(by_key["verified"])
                return str(by_key["id"]), v_flag, v_flag

            drow = conn.execute("SELECT workspace, actor FROM sf3_decisions WHERE id = ?", (decision_id,)).fetchone()
            if drow is None:
                raise V3Error("NOT_FOUND", f"Decision '{decision_id}' not found.")
            if str(drow["workspace"]) != workspace:
                raise V3Error("UNAUTHORIZED", f"Decision '{decision_id}' belongs to a different workspace.")

            item = conn.execute(
                "SELECT version, package_sha, chosen FROM sf3_items WHERE decision = ? AND skill = ?",
                (decision_id, skill),
            ).fetchone()
            if item is None or int(item["chosen"]) != 1:
                raise V3Error("INVALID", f"Skill '{skill}' was not chosen in decision '{decision_id}'.")
            if int(item["version"]) != int(version) or str(item["package_sha"]) != package_sha:
                raise V3Error("STALE", f"Reported version/package_sha does not match pinned decision item for '{skill}'.")

            by_skill = conn.execute(
                "SELECT id, input_sha FROM sf3_results WHERE decision = ? AND skill = ?",
                (decision_id, skill),
            ).fetchone()
            if by_skill is not None:
                if str(by_skill["input_sha"]) != input_sha:
                    raise V3ConflictError(f"Outcome already reported for ({decision_id}, {skill}).")
                return str(by_skill["id"]), eff_verified, eff_verified

            conn.execute(
                """
                INSERT INTO sf3_results(
                    id, decision, skill, key, input_sha, legacy_id, disposition, cause,
                    evidence_sha, verified, latency_ms, tokens, created_ms
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    result_id,
                    decision_id,
                    skill,
                    request_key,
                    input_sha,
                    legacy_id,
                    disposition,
                    cause,
                    eff_ev_sha,
                    1 if eff_verified else 0,
                    max(0, int(latency_ms)),
                    max(0, int(tokens)),
                    ts_ms,
                ),
            )
            learning_eligible = bool(eff_verified or disposition in ("wrong_match", "used_and_failed"))
            return result_id, eff_verified, learning_eligible

    def record_lesson(
        self,
        *,
        lesson_id: str,
        workspace: str,
        signature: str,
        redacted_payload: Dict[str, Any],
        source_result: Optional[str] = None,
        shared_scope: Optional[str] = None,
        approval_ref: Optional[str] = None,
        now_ms: Optional[int] = None,
    ) -> Tuple[str, bool]:
        """Persist a redacted workspace-scoped lesson, deduplicating on (workspace, signature)."""
        if shared_scope is not None and not approval_ref:
            raise V3Error("UNAUTHORIZED", "Cross-workspace lesson sharing requires an explicit approval_ref.")
        ts_ms = int(now_ms if now_ms is not None else time.time() * 1000)
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT id FROM sf3_lessons WHERE workspace = ? AND signature = ?",
                (workspace, signature),
            ).fetchone()
            if existing is not None:
                return str(existing["id"]), False
            conn.execute(
                """
                INSERT INTO sf3_lessons(
                    id, workspace, signature, source_result, redacted_json, shared_scope, approval_ref, created_ms
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    lesson_id,
                    workspace,
                    signature,
                    source_result,
                    json.dumps(redacted_payload, sort_keys=True, separators=(",", ":")),
                    shared_scope,
                    approval_ref,
                    ts_ms,
                ),
            )
            return lesson_id, True

    # ── Evaluations, Trials, Approvals (303_evaluation.sql) ──────────────────

    def enqueue_evaluation(
        self,
        *,
        evaluation_id: str,
        skill: str,
        scope: str,
        actor: str,
        run_id: str,
        request_key: str,
        input_sha: str,
        candidate_sha: str,
        baseline_sha: str,
        policy_sha: str,
        suite_sha: str,
        profile: str,
        judge: str,
        hard_checks: Optional[Dict[str, bool]] = None,
        status: str = "queued",
        now_ms: Optional[int] = None,
    ) -> Tuple[str, str]:
        ts_ms = int(now_ms if now_ms is not None else time.time() * 1000)
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT id, input_sha, status FROM sf3_evaluations WHERE scope = ? AND actor = ? AND request_key = ?",
                (scope, actor, request_key),
            ).fetchone()
            if existing is not None:
                if str(existing["input_sha"]) != input_sha:
                    raise V3ConflictError("Request ID reused with different content")
                return str(existing["id"]), str(existing["status"])
            conn.execute(
                """
                INSERT INTO sf3_evaluations(
                    id, skill, scope, actor, run_id, request_key, input_sha, candidate_sha, baseline_sha,
                    policy_sha, suite_sha, profile, judge, status, hard_checks_json, started_ms
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    evaluation_id,
                    skill,
                    scope,
                    actor,
                    run_id,
                    request_key,
                    input_sha,
                    candidate_sha,
                    baseline_sha,
                    policy_sha,
                    suite_sha,
                    profile,
                    judge,
                    status,
                    json.dumps(hard_checks or {}, sort_keys=True, separators=(",", ":")),
                    ts_ms,
                ),
            )
            return evaluation_id, status

    def finalize_evaluation(
        self,
        *,
        evaluation_id: str,
        status: str,
        hard_checks: Dict[str, bool],
        n_pairs: int,
        baseline: Optional[float],
        candidate: Optional[float],
        gain_low: Optional[float],
        critical: int,
        finished_ms: Optional[int] = None,
    ) -> None:
        ts_ms = int(finished_ms if finished_ms is not None else time.time() * 1000)
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE sf3_evaluations
                SET status = ?, hard_checks_json = ?, n_pairs = ?, baseline = ?, candidate = ?,
                    gain_low = ?, critical = ?, finished_ms = ?
                WHERE id = ?
                """,
                (
                    status,
                    json.dumps(hard_checks, sort_keys=True, separators=(",", ":")),
                    max(0, int(n_pairs)),
                    baseline,
                    candidate,
                    gain_low,
                    max(0, int(critical)),
                    ts_ms,
                    evaluation_id,
                ),
            )

    def record_trial(
        self,
        *,
        evaluation_id: str,
        case_id: str,
        arm: str,
        repeat: int,
        provenance: str,
        split: str,
        grade: Optional[float],
        verified: bool,
        metrics: Dict[str, Any],
        artifact_sha: Optional[str] = None,
        reviewer_ref: Optional[str] = None,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO sf3_trials(
                    evaluation, case_id, arm, repeat, provenance, split, grade, verified,
                    metrics_json, artifact_sha, reviewer_ref
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    evaluation_id,
                    case_id,
                    arm,
                    max(1, int(repeat)),
                    provenance,
                    split,
                    grade,
                    1 if verified else 0,
                    json.dumps(metrics, sort_keys=True, separators=(",", ":")),
                    artifact_sha,
                    reviewer_ref,
                ),
            )

    def issue_approval(
        self,
        *,
        approval_id: str,
        run_id: str,
        skill: str,
        package_sha: str,
        baseline_sha: str,
        scope: str,
        policy_sha: str,
        evaluation_id: str,
        reviewer: str,
        issued_ms: int,
        expires_ms: int,
    ) -> str:
        if reviewer.strip().lower() in ("optimizer", "self", "auto", "skillfoundry"):
            raise V3Error("UNAUTHORIZED", "Optimizer cannot issue its own approval records.")
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO sf3_approvals(
                    id, run_id, skill, package_sha, baseline_sha, scope, policy_sha,
                    evaluation, reviewer, issued_ms, expires_ms, revoked_ms
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL)
                """,
                (
                    approval_id,
                    run_id,
                    skill,
                    package_sha,
                    baseline_sha,
                    scope,
                    policy_sha,
                    evaluation_id,
                    reviewer,
                    int(issued_ms),
                    int(expires_ms),
                ),
            )
            return approval_id

    def get_evaluation(self, evaluation_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM sf3_evaluations WHERE id = ?", (evaluation_id,)).fetchone()
            if not row:
                return None
            d = dict(row)
            d["hard_checks"] = json.loads(d.pop("hard_checks_json") or "{}")
            return d

    def list_evaluations(
        self,
        *,
        status: Optional[str] = None,
        workspace: Optional[str] = None,
        limit: int = 50,
    ) -> List[Dict[str, Any]]:
        clauses: List[str] = []
        args: List[Any] = []
        if status:
            clauses.append("status = ?")
            args.append(status)
        if workspace:
            clauses.append("scope = ?")
            args.append(workspace)
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        args.append(max(1, int(limit)))
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM sf3_evaluations {where} ORDER BY started_ms ASC, id ASC LIMIT ?",
                tuple(args),
            ).fetchall()
            out: List[Dict[str, Any]] = []
            for r in rows:
                d = dict(r)
                d["hard_checks"] = json.loads(d.pop("hard_checks_json") or "{}")
                out.append(d)
            return out

    def claim_queued_evaluations(
        self,
        *,
        limit: int = 10,
        workspace: Optional[str] = None,
        now_ms: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Atomically claim up to `limit` queued sf3_evaluations rows, transitioning them to 'running'."""
        ts_ms = int(now_ms if now_ms is not None else time.time() * 1000)
        with self._connect() as conn:
            if workspace:
                rows = conn.execute(
                    "SELECT * FROM sf3_evaluations WHERE status = 'queued' AND scope = ? ORDER BY started_ms ASC, id ASC LIMIT ?",
                    (workspace, max(1, int(limit))),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM sf3_evaluations WHERE status = 'queued' ORDER BY started_ms ASC, id ASC LIMIT ?",
                    (max(1, int(limit)),),
                ).fetchall()
            claimed: List[Dict[str, Any]] = []
            for r in rows:
                cur = conn.execute(
                    "UPDATE sf3_evaluations SET status = 'running', started_ms = COALESCE(started_ms, ?) WHERE id = ? AND status = 'queued'",
                    (ts_ms, r["id"]),
                )
                if cur.rowcount == 1:
                    d = dict(r)
                    d["status"] = "running"
                    d["hard_checks"] = json.loads(d.pop("hard_checks_json") or "{}")
                    claimed.append(d)
            return claimed

    def list_trials(self, evaluation_id: str) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM sf3_trials WHERE evaluation = ? ORDER BY case_id ASC, arm ASC, repeat ASC",
                (evaluation_id,),
            ).fetchall()
            out: List[Dict[str, Any]] = []
            for r in rows:
                d = dict(r)
                d["metrics"] = json.loads(d.pop("metrics_json") or "{}")
                out.append(d)
            return out

    def list_approvals(
        self,
        *,
        skill: Optional[str] = None,
        scope: Optional[str] = None,
        include_revoked: bool = False,
        limit: int = 50,
    ) -> List[Dict[str, Any]]:
        clauses: List[str] = []
        args: List[Any] = []
        if skill:
            clauses.append("skill = ?")
            args.append(skill)
        if scope:
            clauses.append("scope = ?")
            args.append(scope)
        if not include_revoked:
            clauses.append("revoked_ms IS NULL")
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        args.append(max(1, int(limit)))
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM sf3_approvals {where} ORDER BY issued_ms DESC LIMIT ?",
                tuple(args),
            ).fetchall()
            return [dict(r) for r in rows]

    def revoke_approval(self, approval_id: str, *, now_ms: Optional[int] = None) -> bool:
        ts_ms = int(now_ms if now_ms is not None else time.time() * 1000)
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE sf3_approvals SET revoked_ms = ? WHERE id = ? AND revoked_ms IS NULL",
                (ts_ms, approval_id),
            )
            return int(cur.rowcount) > 0

    def list_operations(self, *, limit: int = 50) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT o.*, r.receipt_sha, r.finished_ms AS receipt_finished_ms
                FROM sf3_operations o
                LEFT JOIN sf3_receipts r ON r.operation = o.id
                ORDER BY o.updated_ms DESC
                LIMIT ?
                """,
                (max(1, int(limit)),),
            ).fetchall()
            return [dict(r) for r in rows]

    def list_events(
        self,
        *,
        scope: Optional[str] = None,
        event_type: Optional[str] = None,
        limit: int = 100,
    ) -> List[Dict[str, Any]]:
        clauses: List[str] = []
        args: List[Any] = []
        if scope:
            clauses.append("scope = ?")
            args.append(scope)
        if event_type:
            clauses.append("event_type = ?")
            args.append(event_type)
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        args.append(max(1, int(limit)))
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM sf3_events {where} ORDER BY seq DESC LIMIT ?",
                tuple(args),
            ).fetchall()
            out: List[Dict[str, Any]] = []
            for r in rows:
                d = dict(r)
                d["payload"] = json.loads(d.pop("payload_json") or "{}")
                out.append(d)
            return out

    def list_lessons(self, *, workspace: Optional[str] = None, limit: int = 50) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            if workspace:
                rows = conn.execute(
                    "SELECT * FROM sf3_lessons WHERE workspace = ? ORDER BY created_ms DESC LIMIT ?",
                    (workspace, max(1, int(limit))),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM sf3_lessons ORDER BY created_ms DESC LIMIT ?",
                    (max(1, int(limit)),),
                ).fetchall()
            out: List[Dict[str, Any]] = []
            for r in rows:
                d = dict(r)
                d["redacted"] = json.loads(d.pop("redacted_json") or "{}")
                out.append(d)
            return out

    def list_results_for_workspace(self, workspace: str, *, limit: int = 500) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT r.id, r.decision, r.skill, r.disposition, r.cause, r.verified, r.latency_ms, r.tokens,
                       r.created_ms, d.workspace, d.actor, d.model
                FROM sf3_results r
                JOIN sf3_decisions d ON d.id = r.decision
                WHERE d.workspace = ?
                ORDER BY r.created_ms DESC
                LIMIT ?
                """,
                (workspace, max(1, int(limit))),
            ).fetchall()
            return [dict(r) for r in rows]

    def list_composed_decision_chains(self, *, limit: int = 200) -> List[List[str]]:
        """Return ordered chosen skill sequences from recorded multi-skill decisions."""
        with self._connect() as conn:
            drows = conn.execute(
                "SELECT id FROM sf3_decisions WHERE action = 'compose' ORDER BY created_ms DESC LIMIT ?",
                (max(1, int(limit)),),
            ).fetchall()
            chains: List[List[str]] = []
            for dr in drows:
                irows = conn.execute(
                    "SELECT skill FROM sf3_items WHERE decision = ? AND chosen = 1 ORDER BY ordinal ASC",
                    (dr["id"],),
                ).fetchall()
                seq = [str(ir["skill"]) for ir in irows]
                if len(seq) >= 2:
                    chains.append(seq)
            return chains

    # ── Cache & Events & Status & Metrics (304_operations.sql) ────────────────

    def cache_get(
        self,
        *,
        namespace: str,
        scope: str,
        key: str,
        policy_sha: str,
        catalog_sha: str,
        now_ms: Optional[int] = None,
    ) -> Optional[Any]:
        ts_ms = int(now_ms if now_ms is not None else time.time() * 1000)
        with self._connect() as conn:
            row = conn.execute(
                "SELECT policy_sha, catalog_sha, value_json, expires_ms FROM sf3_cache WHERE namespace = ? AND scope = ? AND key = ?",
                (namespace, scope, key),
            ).fetchone()
            if not row:
                return None
            if int(row["expires_ms"]) <= ts_ms:
                conn.execute("DELETE FROM sf3_cache WHERE namespace = ? AND scope = ? AND key = ?", (namespace, scope, key))
                return None
            if str(row["policy_sha"]) != policy_sha or str(row["catalog_sha"]) != catalog_sha:
                conn.execute("DELETE FROM sf3_cache WHERE namespace = ? AND scope = ? AND key = ?", (namespace, scope, key))
                return None
            return json.loads(row["value_json"])

    def cache_put(
        self,
        *,
        namespace: str,
        scope: str,
        key: str,
        policy_sha: str,
        catalog_sha: str,
        value: Any,
        ttl_s: int = 300,
        max_entries: int = 256,
        now_ms: Optional[int] = None,
    ) -> None:
        ts_ms = int(now_ms if now_ms is not None else time.time() * 1000)
        expires_ms = ts_ms + max(1, int(ttl_s)) * 1000
        with self._connect() as conn:
            conn.execute("DELETE FROM sf3_cache WHERE expires_ms <= ?", (ts_ms,))
            conn.execute(
                """
                INSERT INTO sf3_cache(namespace, key, scope, policy_sha, catalog_sha, value_json, expires_ms)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(namespace, scope, key) DO UPDATE SET
                    policy_sha = excluded.policy_sha,
                    catalog_sha = excluded.catalog_sha,
                    value_json = excluded.value_json,
                    expires_ms = excluded.expires_ms
                """,
                (
                    namespace,
                    key,
                    scope,
                    policy_sha,
                    catalog_sha,
                    json.dumps(value, sort_keys=True, separators=(",", ":")),
                    expires_ms,
                ),
            )
            # Enforce bounded entry cap per namespace
            cnt = int(
                conn.execute("SELECT COUNT(*) FROM sf3_cache WHERE namespace = ?", (namespace,)).fetchone()[0]
            )
            if cnt > max_entries:
                excess = cnt - max_entries
                conn.execute(
                    """
                    DELETE FROM sf3_cache
                    WHERE rowid IN (
                        SELECT rowid FROM sf3_cache WHERE namespace = ? ORDER BY expires_ms ASC LIMIT ?
                    )
                    """,
                    (namespace, excess),
                )

    def append_event(
        self,
        *,
        event_id: str,
        scope: str,
        subject: str,
        event_type: str,
        payload: Dict[str, Any],
        now_ms: Optional[int] = None,
    ) -> None:
        ts_ms = int(now_ms if now_ms is not None else time.time() * 1000)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO sf3_events(event_id, scope, subject, event_type, payload_json, created_ms)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    event_id,
                    scope,
                    subject,
                    event_type,
                    json.dumps(payload, sort_keys=True, separators=(",", ":")),
                    ts_ms,
                ),
            )

    def get_status(self, *, kind: str, ref: str, workspace: str) -> Dict[str, Any]:
        with self._connect() as conn:
            if kind == "decision":
                row = conn.execute("SELECT * FROM sf3_decisions WHERE id = ?", (ref,)).fetchone()
                if not row:
                    raise V3Error("NOT_FOUND", f"Decision '{ref}' not found.")
                if str(row["workspace"]) != workspace:
                    raise V3Error("UNAUTHORIZED", f"Decision '{ref}' is outside workspace '{workspace}'.")
                ev_row = conn.execute(
                    "SELECT evidence_sha FROM sf3_results WHERE decision = ? AND evidence_sha IS NOT NULL LIMIT 1",
                    (ref,),
                ).fetchone()
                return {
                    "state": sanitize_identifier(str(row["action"]), fallback="unknown"),
                    "summary": str(row["reason"])[:1000] or "Decision recorded.",
                    "receipt_sha": None,
                    "evidence_ref": sanitize_identifier(str(ev_row["evidence_sha"])[:32]) if ev_row and ev_row["evidence_sha"] else None,
                    "updated_ms": max(0, int(row["created_ms"])),
                }
            if kind == "evaluation":
                row = conn.execute("SELECT * FROM sf3_evaluations WHERE id = ?", (ref,)).fetchone()
                if not row:
                    raise V3Error("NOT_FOUND", f"Evaluation '{ref}' not found.")
                if str(row["scope"]) != workspace:
                    raise V3Error("UNAUTHORIZED", f"Evaluation '{ref}' is outside workspace '{workspace}'.")
                st = str(row["status"])
                npairs = int(row["n_pairs"] or 0)
                if st == "unproven" and npairs < 30:
                    summary = "Fewer than thirty paired cases."
                else:
                    summary = f"Evaluation {ref} for {row['skill']} is {st} (n_pairs={npairs})."
                trow = conn.execute(
                    "SELECT artifact_sha FROM sf3_trials WHERE evaluation = ? AND artifact_sha IS NOT NULL LIMIT 1",
                    (ref,),
                ).fetchone()
                ev_ref = sanitize_identifier(str(trow["artifact_sha"])[:32]) if trow and trow["artifact_sha"] else None
                return {
                    "state": sanitize_identifier(st, fallback="queued"),
                    "summary": summary[:1000],
                    "receipt_sha": None,
                    "evidence_ref": ev_ref,
                    "updated_ms": max(0, int(row["finished_ms"] or row["started_ms"])),
                }
            if kind == "operation":
                row = conn.execute("SELECT * FROM sf3_operations WHERE id = ?", (ref,)).fetchone()
                if not row:
                    raise V3Error("NOT_FOUND", f"Operation '{ref}' not found.")
                if str(row["scope"]) != workspace:
                    raise V3Error("UNAUTHORIZED", f"Operation '{ref}' is outside workspace '{workspace}'.")
                rc = conn.execute("SELECT receipt_sha, finished_ms FROM sf3_receipts WHERE operation = ?", (ref,)).fetchone()
                st = str(row["state"])
                summary = f"Operation {row['kind']} on {row['skill']} is {st}."
                if row["failure_code"]:
                    summary += f" Failure: {row['failure_code']}."
                return {
                    "state": sanitize_identifier(st, fallback="prepared"),
                    "summary": summary[:1000],
                    "receipt_sha": str(rc["receipt_sha"]) if rc else None,
                    "evidence_ref": sanitize_identifier(str(row["approval"])) if row["approval"] else None,
                    "updated_ms": max(0, int(rc["finished_ms"] if rc else row["updated_ms"])),
                }
            raise V3Error("INVALID", f"Unknown status kind '{kind}'.")

    def query_metrics(
        self,
        *,
        workspace: str,
        from_ms: int,
        to_ms: int,
        group: str,
        cursor: Optional[str],
        limit: int,
    ) -> Dict[str, Any]:
        """Aggregate live verified/unverified results over half-open UTC [from_ms, to_ms) with stable cursor pagination."""
        if to_ms < from_ms:
            raise V3Error("INVALID", "to_ms must be >= from_ms.")
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT r.skill, r.disposition, r.cause, r.verified, r.latency_ms, r.tokens, r.created_ms,
                       d.actor, d.model
                FROM sf3_results r
                JOIN sf3_decisions d ON d.id = r.decision
                WHERE d.workspace = ? AND r.created_ms >= ? AND r.created_ms < ?
                ORDER BY r.created_ms ASC, r.id ASC
                """,
                (workspace, int(from_ms), int(to_ms)),
            ).fetchall()

        buckets: Dict[str, List[Dict[str, Any]]] = {}
        for r in rows:
            if group == "skill":
                gkey = str(r["skill"])
            elif group == "profile":
                gkey = f"{r['actor']}.{r['model']}"
            elif group == "cause":
                gkey = str(r["cause"] or "none")
            elif group == "day":
                day_num = int(r["created_ms"]) // 86_400_000
                gkey = f"day-{day_num}"
            else:
                raise V3Error("INVALID", f"Unsupported metrics group '{group}'.")
            buckets.setdefault(gkey[:128], []).append(dict(r))

        sorted_keys = sorted(buckets.keys())
        start_idx = 0
        if cursor:
            for idx, k in enumerate(sorted_keys):
                if sanitize_identifier(k) == cursor or k == cursor:
                    start_idx = idx + 1
                    break

        page_keys = sorted_keys[start_idx : start_idx + limit]
        next_cursor: Optional[str] = None
        if start_idx + limit < len(sorted_keys) and page_keys:
            next_cursor = sanitize_identifier(page_keys[-1], fallback="next")

        out_rows: List[Dict[str, Any]] = []
        for gkey in page_keys:
            items = buckets[gkey]
            cnt = len(items)
            verified_cnt = sum(1 for x in items if int(x["verified"]) == 1 and x["disposition"] == "worked")
            failures_cnt = sum(1 for x in items if x["disposition"] in ("used_and_failed", "wrong_match"))
            unknown_cnt = sum(1 for x in items if int(x["verified"]) == 0 and x["disposition"] == "worked")
            tok_sum = sum(int(x["tokens"]) for x in items)
            latencies = sorted(int(x["latency_ms"]) for x in items)
            p95 = latencies[math.ceil(cnt * 0.95) - 1] if latencies else None
            out_rows.append(
                {
                    "group_key": gkey,
                    "count": cnt,
                    "verified": verified_cnt,
                    "tokens": tok_sum,
                    "p95_ms": p95,
                    "quality_100": None,
                    "failures": failures_cnt,
                    "unknown": unknown_cnt,
                }
            )
        return {"rows": out_rows, "next": next_cursor}
