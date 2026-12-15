"""Journaled v3 registry operations (sf3_operations + sf3_receipts) with single-active-op lock & deterministic recovery."""
from __future__ import annotations

import sqlite3
import time
from typing import Any, Dict, List, Optional

from skillfoundry.v3.identity import canonical_sha256
from skillfoundry.v3.store import V3ConflictError, V3Error, V3Store


class JournaledOperationManager:
    """Enforces prepared -> saved -> swapped -> committed -> indexed -> complete (or compensated / needs_review)."""

    def __init__(self, store: V3Store) -> None:
        self.store = store

    def begin(
        self,
        *,
        op_id: str,
        skill: str,
        scope: str,
        actor: str,
        kind: str,
        key: str,
        input_sha: str,
        target_sha: str,
        base_generation: int,
        target_version: int,
        journal_ref: str,
        before_sha: Optional[str] = None,
        approval_id: Optional[str] = None,
        checkpoint_oid: Optional[str] = None,
        now_ms: Optional[int] = None,
    ) -> Dict[str, Any]:
        ts_ms = int(now_ms if now_ms is not None else time.time() * 1000)
        with self.store._connect() as conn:
            existing_by_key = conn.execute("SELECT * FROM sf3_operations WHERE key = ?", (key,)).fetchone()
            if existing_by_key is not None:
                if str(existing_by_key["input_sha"]) != input_sha:
                    raise V3ConflictError("Operation key reused with different input digest.")
                return dict(existing_by_key)

            # Verify optimistic generation against sf3_heads if present
            head = conn.execute("SELECT generation FROM sf3_heads WHERE skill = ?", (skill,)).fetchone()
            actual_gen = int(head["generation"]) if head else 0
            if actual_gen != int(base_generation):
                raise V3Error(
                    "STALE",
                    f"Base generation mismatch for '{skill}': expected {base_generation}, actual {actual_gen}.",
                )

            try:
                conn.execute(
                    """
                    INSERT INTO sf3_operations(
                        id, skill, scope, actor, kind, key, input_sha, approval,
                        before_sha, target_sha, base_generation, target_version,
                        state, journal_ref, checkpoint_oid, target_oid, failure_code, started_ms, updated_ms
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'prepared', ?, ?, NULL, NULL, ?, ?)
                    """,
                    (
                        op_id,
                        skill,
                        scope,
                        actor,
                        kind,
                        key,
                        input_sha,
                        approval_id,
                        before_sha,
                        target_sha,
                        int(base_generation),
                        int(target_version),
                        journal_ref,
                        checkpoint_oid,
                        ts_ms,
                        ts_ms,
                    ),
                )
            except sqlite3.IntegrityError as exc:
                raise V3Error("BUSY", f"Another incomplete operation is active on skill '{skill}': {exc}", retryable=True) from exc

            return dict(conn.execute("SELECT * FROM sf3_operations WHERE id = ?", (op_id,)).fetchone())

    def advance(
        self,
        op_id: str,
        state: str,
        *,
        target_oid: Optional[str] = None,
        failure_code: Optional[str] = None,
        now_ms: Optional[int] = None,
    ) -> None:
        ts_ms = int(now_ms if now_ms is not None else time.time() * 1000)
        with self.store._connect() as conn:
            if target_oid is not None:
                conn.execute(
                    "UPDATE sf3_operations SET state = ?, target_oid = ?, failure_code = ?, updated_ms = ? WHERE id = ?",
                    (state, target_oid, failure_code, ts_ms, op_id),
                )
            else:
                conn.execute(
                    "UPDATE sf3_operations SET state = ?, failure_code = ?, updated_ms = ? WHERE id = ?",
                    (state, failure_code, ts_ms, op_id),
                )

    def complete_with_receipt(
        self,
        *,
        op_id: str,
        skill: str,
        version: int,
        package_sha: str,
        oid: str,
        now_ms: Optional[int] = None,
    ) -> str:
        """Atomically mark operation 'complete' and write exactly one immutable sf3_receipts row."""
        ts_ms = int(now_ms if now_ms is not None else time.time() * 1000)
        receipt_sha = canonical_sha256(
            {
                "operation": op_id,
                "skill": skill,
                "version": int(version),
                "package_sha": package_sha,
                "oid": oid,
            }
        )
        with self.store._connect() as conn:
            existing = conn.execute("SELECT receipt_sha FROM sf3_receipts WHERE operation = ?", (op_id,)).fetchone()
            if existing is not None:
                return str(existing["receipt_sha"])
            conn.execute(
                "UPDATE sf3_operations SET state = 'complete', target_oid = ?, updated_ms = ? WHERE id = ?",
                (oid, ts_ms, op_id),
            )
            conn.execute(
                """
                INSERT INTO sf3_receipts(operation, skill, version, package_sha, oid, receipt_sha, finished_ms)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (op_id, skill, int(version), package_sha, oid, receipt_sha, ts_ms),
            )
            return receipt_sha

    def recover_unfinished(self, *, now_ms: Optional[int] = None) -> List[Dict[str, Any]]:
        """Transition interrupted pre-commit operations to 'compensated' and post-commit uncertain ones to 'needs_review'."""
        ts_ms = int(now_ms if now_ms is not None else time.time() * 1000)
        actions: List[Dict[str, Any]] = []
        with self.store._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM sf3_operations WHERE state NOT IN ('complete', 'compensated')"
            ).fetchall()
            for r in rows:
                op_id = str(r["id"])
                state = str(r["state"])
                if state == "needs_review":
                    actions.append({"operation": op_id, "skill": r["skill"], "state": "needs_review"})
                    continue
                if state in ("prepared", "saved", "swapped"):
                    conn.execute(
                        "UPDATE sf3_operations SET state = 'compensated', failure_code = 'INTERRUPTED_PRE_COMMIT', updated_ms = ? WHERE id = ?",
                        (ts_ms, op_id),
                    )
                    actions.append({"operation": op_id, "skill": r["skill"], "state": "compensated"})
                elif state == "indexed":
                    # Revision & index already committed; verify revision exists before sealing receipt
                    rev = conn.execute(
                        "SELECT 1 FROM sf3_revisions WHERE skill = ? AND version = ? AND package_sha = ?",
                        (r["skill"], int(r["target_version"]), r["target_sha"]),
                    ).fetchone()
                    if rev:
                        oid = str(r["target_oid"] or "recovered")
                        rsha = canonical_sha256(
                            {
                                "operation": op_id,
                                "skill": r["skill"],
                                "version": int(r["target_version"]),
                                "package_sha": r["target_sha"],
                                "oid": oid,
                            }
                        )
                        conn.execute(
                            "UPDATE sf3_operations SET state = 'complete', updated_ms = ? WHERE id = ?",
                            (ts_ms, op_id),
                        )
                        conn.execute(
                            """
                            INSERT OR IGNORE INTO sf3_receipts(operation, skill, version, package_sha, oid, receipt_sha, finished_ms)
                            VALUES (?, ?, ?, ?, ?, ?, ?)
                            """,
                            (op_id, r["skill"], int(r["target_version"]), r["target_sha"], oid, rsha, ts_ms),
                        )
                        actions.append({"operation": op_id, "skill": r["skill"], "state": "complete"})
                    else:
                        conn.execute(
                            "UPDATE sf3_operations SET state = 'needs_review', failure_code = 'MISSING_REVISION_AT_INDEXED', updated_ms = ? WHERE id = ?",
                            (ts_ms, op_id),
                        )
                        actions.append({"operation": op_id, "skill": r["skill"], "state": "needs_review"})
                else:
                    # 'committed' without completed index -> block further writes until reconciled
                    conn.execute(
                        "UPDATE sf3_operations SET state = 'needs_review', failure_code = 'INTERRUPTED_AT_COMMITTED', updated_ms = ? WHERE id = ?",
                        (ts_ms, op_id),
                    )
                    actions.append({"operation": op_id, "skill": r["skill"], "state": "needs_review"})
        return actions
