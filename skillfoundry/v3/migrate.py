"""Atomic v3 SQLite migration runner (301..304) and non-destructive v2-to-v3 registry backfill."""
from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from skillfoundry.config import FoundryConfig
from skillfoundry.db import FoundryDB
from skillfoundry.v3.identity import (
    build_and_validate_manifest,
    compute_dir_digests,
    compute_package_digests,
    parse_markdown_sections,
)

FILES = ("301_registry", "302_decisions", "303_evaluation", "304_operations")
SQL_DIR = Path(__file__).resolve().parent / "sql"


def apply(db: sqlite3.Connection, fault: Optional[Callable[[str], None]] = None) -> int:
    """Apply additive v3 migrations 301..304 atomically onto an existing v2 schema."""
    if db.in_transaction:
        raise RuntimeError("need a dedicated idle connection")
    db.execute("PRAGMA foreign_keys=ON")
    db.execute("PRAGMA busy_timeout=15000")
    db.execute("PRAGMA synchronous=FULL")
    db.execute("BEGIN IMMEDIATE")
    try:
        versions = dict(db.execute("SELECT version, description FROM schema_migrations"))
        expected = {
            "v2_phase_a_discovery",
            "v2_phase_b_acquisition",
            "v2_phase_c_validation",
            "v2_phase_e_extraction",
        }
        if not expected.issubset(versions):
            raise ValueError("complete v2 migration set required")
        if any(v.startswith("sf3_") and v[4:] not in FILES for v in versions):
            raise ValueError("newer schema detected")
        hits = 0
        for group in FILES:
            raw = (SQL_DIR / (group + ".sql")).read_bytes().replace(b"\r\n", b"\n")
            fingerprint = "sha256:" + hashlib.sha256(raw).hexdigest()
            key = "sf3_" + group
            if key in versions:
                if versions[key] != fingerprint or hits:
                    raise ValueError("unexpected migration checksum/order: " + key)
                continue
            buf = ""
            for line in raw.decode("utf-8").splitlines(keepends=True):
                buf += line
                if sqlite3.complete_statement(buf):
                    db.execute(buf)
                    buf = ""
            if buf.strip():
                raise ValueError("incomplete SQL statement")
            if fault:
                fault(group)
            db.execute(
                "INSERT INTO schema_migrations(version, description, applied_at) VALUES(?, ?, ?)",
                (key, fingerprint, time.time()),
            )
            hits += 1
        if (
            db.execute("PRAGMA foreign_key_check").fetchone()
            or db.execute("PRAGMA integrity_check").fetchone()[0] != "ok"
        ):
            raise ValueError("integrity error")
        db.commit()
        return hits
    except BaseException:
        db.rollback()
        raise


def ensure_v3_migrated(db_path: Path) -> int:
    """Ensure both v2 tables and v3 additive tables exist on db_path."""
    FoundryDB(db_path)
    conn = sqlite3.connect(str(db_path), timeout=15.0, isolation_level=None)
    try:
        return apply(conn)
    finally:
        conn.close()


def _infer_capabilities_from_row(row: Dict[str, Any]) -> List[str]:
    tags_raw = str(row.get("tags") or "")
    parts = [p.strip() for p in tags_raw.split(",") if p.strip()]
    name_parts = [p.strip() for p in str(row.get("name") or "").split("-") if p.strip()]
    caps: List[str] = []
    for tok in name_parts + parts:
        if tok not in caps:
            caps.append(tok)
        if len(caps) >= 24:
            break
    return caps


def backfill_v2_registry(
    db: FoundryDB,
    cfg: FoundryConfig,
    *,
    now_ms: Optional[int] = None,
) -> Dict[str, int]:
    """Idempotently backfill sf3_revisions and sf3_heads from existing v2 skills & pre-archive tables without modifying Vault."""
    applied_groups = ensure_v3_migrated(db.db_path)
    ts_ms = int(now_ms if now_ms is not None else time.time() * 1000)

    active_skills = db.list_all_skills(include_embeddings=False)
    archived_skills = db.list_pre_archive_skills()

    conn = sqlite3.connect(str(db.db_path), timeout=15.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON;")
    conn.execute("PRAGMA busy_timeout=15000;")

    revisions_added = 0
    heads_upserted = 0
    vault_path = Path(str(cfg.vault_dir)).expanduser() if getattr(cfg, "vault_dir", None) else None
    vault_root_resolved = vault_path.resolve() if (vault_path and vault_path.exists()) else vault_path
    try:
        with conn:
            prov_map = {
                str(r["skill_name"]): dict(r)
                for r in conn.execute("SELECT * FROM skill_provenance").fetchall()
            }
            existing_revs = {
                (str(r["skill"]), int(r["version"])): str(r["package_sha"])
                for r in conn.execute("SELECT skill, version, package_sha FROM sf3_revisions").fetchall()
            }
            existing_heads = {
                str(r["skill"]): (int(r["version"]), str(r["package_sha"]), str(r["state"]))
                for r in conn.execute("SELECT skill, version, package_sha, state FROM sf3_heads").fetchall()
            }

            def _backfill_one(
                name: str,
                version: int,
                content_hash: str,
                skill_path_str: str,
                card_or_desc: str,
                tags_str: str,
                token_est: int,
                state: str,
            ) -> None:
                nonlocal revisions_added, heads_upserted
                existing_pkg_sha = existing_revs.get((name, version))
                if existing_pkg_sha is not None:
                    pkg_sha = existing_pkg_sha
                    head_tuple = existing_heads.get(name)
                    if head_tuple == (version, pkg_sha, state):
                        return
                    if head_tuple is None:
                        conn.execute(
                            """
                            INSERT INTO sf3_heads(skill, version, package_sha, state, generation, updated_ms)
                            VALUES (?, ?, ?, ?, 1, ?)
                            """,
                            (name, version, pkg_sha, state, ts_ms),
                        )
                    else:
                        conn.execute(
                            """
                            UPDATE sf3_heads
                            SET version = ?, package_sha = ?, state = ?, generation = generation + 1, updated_ms = ?
                            WHERE skill = ?
                            """,
                            (version, pkg_sha, state, ts_ms, name),
                        )
                    existing_heads[name] = (version, pkg_sha, state)
                    heads_upserted += 1
                    return

                sp = Path(skill_path_str)
                if sp.is_file():
                    raw_text = sp.read_text(encoding="utf-8", errors="replace")
                    if sp.name.upper() == "SKILL.MD" and (
                        vault_root_resolved is None or sp.parent.resolve() != vault_root_resolved
                    ):
                        pkg_sha, entry_sha, files = compute_dir_digests(sp.parent)
                    else:
                        raw_bytes = sp.read_bytes()
                        pkg_sha, entry_sha, files = compute_package_digests([("SKILL.md", raw_bytes)])
                else:
                    # Pure metadata fallback (e.g., in-memory or offline catalog replay without disk files)
                    raw_text = f"---\nname: {name}\ndescription: {card_or_desc[:200]}\n---\n# {name}\n{card_or_desc}\n"
                    synthetic_bytes = raw_text.encode("utf-8")
                    _, _, files = compute_package_digests([("SKILL.md", synthetic_bytes)])
                    entry_sha = content_hash if (len(content_hash) == 64) else files[0]["sha256"]
                    pkg_sha = entry_sha
                    files = [{"path": "SKILL.md", "bytes": max(1, token_est * 4), "sha256": entry_sha}]

                sections = parse_markdown_sections(raw_text)
                if token_est > 0 and len(sections) == 1:
                    if not sp.is_file() and token_est > 1000:
                        # Metadata-only catalog entries represent multi-section SKILL.md files where
                        # the core overview/instructions section is mandatory and reference sections are progressive (U16).
                        core_tok = min(int(token_est), max(250, min(1200, int(token_est) // 5)))
                        ref_tok = max(1, int(token_est) - core_tok)
                        sections = [
                            {
                                **sections[0],
                                "token_est": core_tok,
                                "mandatory": True,
                            },
                            {
                                "id": "reference",
                                "heading": "Reference",
                                "mandatory": False,
                                "token_est": ref_tok,
                                "content": "",
                            },
                        ]
                    else:
                        sections[0]["token_est"] = max(1, int(token_est))

                prov = prov_map.get(name, {})
                lic = str(prov.get("license") or "").strip() or "UNKNOWN"
                src_rev = str(prov.get("revision") or "v2-backfill")
                origin_raw = str(prov.get("origin_type") or "")
                if "create" in origin_raw:
                    origin = "created"
                elif "acquire" in origin_raw or "import" in origin_raw:
                    origin = "import"
                else:
                    origin = "legacy"

                manifest = build_and_validate_manifest(
                    skill=name,
                    version=version,
                    entry_sha=entry_sha,
                    package_sha=pkg_sha,
                    files=files,
                    sections=sections,
                    origin=origin,
                    source_revision=src_rev,
                    license_name=lic,
                    capabilities=_infer_capabilities_from_row({"name": name, "tags": tags_str}),
                )

                conn.execute(
                    """
                    INSERT INTO sf3_revisions(
                        skill, version, package_sha, entry_sha, git_oid, object_ref,
                        source_revision, manifest_json, created_ms
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        name,
                        version,
                        pkg_sha,
                        entry_sha,
                        "v2-backfill",
                        str(sp),
                        src_rev,
                        json.dumps(manifest, sort_keys=True, separators=(",", ":")),
                        ts_ms,
                    ),
                )
                existing_revs[(name, version)] = pkg_sha
                revisions_added += 1

                head_tuple = existing_heads.get(name)
                if head_tuple is None:
                    conn.execute(
                        """
                        INSERT INTO sf3_heads(skill, version, package_sha, state, generation, updated_ms)
                        VALUES (?, ?, ?, ?, 1, ?)
                        """,
                        (name, version, pkg_sha, state, ts_ms),
                    )
                    existing_heads[name] = (version, pkg_sha, state)
                    heads_upserted += 1
                elif head_tuple != (version, pkg_sha, state):
                    conn.execute(
                        """
                        UPDATE sf3_heads
                        SET version = ?, package_sha = ?, state = ?, generation = generation + 1, updated_ms = ?
                        WHERE skill = ?
                        """,
                        (version, pkg_sha, state, ts_ms, name),
                    )
                    existing_heads[name] = (version, pkg_sha, state)
                    heads_upserted += 1

            active_names = {str(s["name"]) for s in active_skills}
            for s in active_skills:
                _backfill_one(
                    name=str(s["name"]),
                    version=int(s.get("version") or 1),
                    content_hash=str(s["content_hash"]),
                    skill_path_str=str(s["canonical_path"]),
                    card_or_desc=str(s.get("skill_card") or s.get("description") or ""),
                    tags_str=str(s.get("tags") or ""),
                    token_est=int(s.get("token_est") or 1),
                    state="active",
                )

            for a in archived_skills:
                aname = str(a["name"])
                if aname in active_names:
                    continue
                ver = db.resolve_restored_skill_version(aname, str(a["content_hash"]))
                _backfill_one(
                    name=aname,
                    version=ver,
                    content_hash=str(a["content_hash"]),
                    skill_path_str=str(a["path"]),
                    card_or_desc=str(a.get("skill_card") or a.get("description") or ""),
                    tags_str="",
                    token_est=max(1, len(str(a.get("skill_card") or "")) // 4),
                    state="archived",
                )

        fk_err = conn.execute("PRAGMA foreign_key_check").fetchall()
        ic = conn.execute("PRAGMA integrity_check").fetchone()
        if fk_err or not ic or ic[0] != "ok":
            raise RuntimeError(f"Post-backfill SQLite integrity check failed: fk={fk_err}, ic={ic}")

        return {
            "migrations_applied": applied_groups,
            "revisions_added": revisions_added,
            "heads_upserted": heads_upserted,
            "active_count": len(active_skills),
            "archived_count": len(archived_skills),
        }
    finally:
        conn.close()
