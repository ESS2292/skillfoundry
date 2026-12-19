"""Zero-dependency 127.0.0.1-only Local Governance & Evidence Dashboard (CSRF + Same-Origin + Digest-Pinned)."""
from __future__ import annotations

import difflib
import hmac
import html
import json
import secrets
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

from skillfoundry.auditor import run_audit
from skillfoundry.config import FoundryConfig
from skillfoundry.db import FoundryDB
from skillfoundry.promoter import (
    adopt_staged_skill,
    archive_skill,
    list_staged_runs,
    reject_staged_skill,
    rollback_skill,
)
from skillfoundry.v3.services import service_dashboard_evidence_v3
from skillfoundry.v3.store import V3Store

_ALLOWED_LOOPBACK_HOSTS = frozenset({"127.0.0.1"})


def _compute_staged_diff(live_path_str: str, proposed_path: Path, skill_name: str) -> str:
    live_p = Path(live_path_str) if live_path_str else None
    if not proposed_path.is_file():
        return "(proposed file missing)"
    new_lines = proposed_path.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
    if live_p and live_p.is_file():
        old_lines = live_p.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
        diff = "".join(
            difflib.unified_diff(
                old_lines,
                new_lines,
                fromfile=f"live/{skill_name}/SKILL.md",
                tofile=f"proposed/{skill_name}/SKILL.md",
                n=2,
            )
        )
        return diff[:6000] or "(no textual diff)"
    return "".join(f"+ {ln}" for ln in new_lines[:120])[:6000]


def collect_dashboard_snapshot(
    db: FoundryDB,
    store: V3Store,
    cfg: FoundryConfig,
    *,
    workspace: str = "default",
) -> Dict[str, Any]:
    """Collect live hit/wrong-match rates, overlap clusters, staged diffs, sandbox trials, graph stats, and operations."""
    summary = db.get_summary_stats()
    outcomes = summary.get("outcomes") or {"worked": 0, "wrong_match": 0, "used_and_failed": 0}
    worked = int(outcomes.get("worked", 0))
    wrong = int(outcomes.get("wrong_match", 0))
    failed = int(outcomes.get("used_and_failed", 0))
    tot_oc = worked + wrong + failed

    hit_rate = round(worked / tot_oc, 4) if tot_oc > 0 else None
    wrong_match_rate = round(wrong / tot_oc, 4) if tot_oc > 0 else None
    failure_rate = round(failed / tot_oc, 4) if tot_oc > 0 else None

    audit = run_audit(db, cfg, include_clusters=True)
    evidence_v3 = service_dashboard_evidence_v3(db, cfg, workspace=workspace)

    # Pending staged diffs with exact digest pins
    staged_items: List[Dict[str, Any]] = []
    for run in list_staged_runs(cfg):
        stage_dir = Path(run["staging_dir"])
        for row in run["pending_skills"]:
            sname = str(row["skill_name"])
            prop_path = stage_dir / str(row.get("proposed_file") or "")
            digest_pin = str(row.get("package_sha256") or row.get("sha256") or "")
            staged_items.append(
                {
                    "run_id": run["run_id"],
                    "kind": run["kind"],
                    "skill_name": sname,
                    "change_type": str(row.get("change_type") or run["kind"]),
                    "digest_pin": digest_pin,
                    "semver_before": row.get("semver_before"),
                    "semver_after": row.get("semver_after"),
                    "bump_type": row.get("bump_type"),
                    "margin_before": row.get("margin_before"),
                    "margin_after": row.get("margin_after"),
                    "requires_review": bool(row.get("requires_review", True)),
                    "reason": str(row.get("reason") or ""),
                    "diff": _compute_staged_diff(str(row.get("live_skill_path") or ""), prop_path, sname),
                }
            )

    # Recent validation / sandbox evidence from SQLite
    with db._connect() as conn:
        val_rows = conn.execute(
            "SELECT id, target_name, target_type, package_sha256, passed, schema_ok, security_ok, portability_ok, "
            "redundancy_ok, baseline_score, candidate_score, delta_score, details_json, created_at "
            "FROM validation_evidence ORDER BY created_at DESC, id DESC LIMIT 25"
        ).fetchall()
    validations: List[Dict[str, Any]] = []
    for vr in val_rows:
        d = dict(vr)
        details = json.loads(d.pop("details_json", "{}") or "{}")
        sandbox_cases = [tc for tc in (details.get("test_cases") or []) if str(tc.get("id", "")).startswith("sandbox:")]
        d["sandbox_cases"] = sandbox_cases
        d["issues"] = details.get("issues") or []
        validations.append(d)

    # Dependency graph statistics from sf3_edges & sf3_heads
    edges = store.get_edges_for_catalog()
    edge_breakdown: Dict[str, int] = {}
    for e in edges:
        rel = str(e.get("relation") or "other")
        edge_breakdown[rel] = edge_breakdown.get(rel, 0) + 1
    active_v3 = store.get_active_catalog()
    skills_with_tools = sum(1 for c in active_v3 if (c.get("manifest") or {}).get("required_tools"))
    skills_with_io = sum(
        1 for c in active_v3 if (c.get("manifest") or {}).get("inputs") or (c.get("manifest") or {}).get("outputs")
    )

    # Active skills list with digest pins for archive/rollback governance actions
    active_skills_view: List[Dict[str, Any]] = []
    for s in db.list_all_skills(include_embeddings=False)[:100]:
        versions = db.get_skill_versions(s["name"])
        active_skills_view.append(
            {
                "name": s["name"],
                "version": int(s["version"]),
                "content_hash": str(s["content_hash"]),
                "role": str(s["role"]),
                "token_est": int(s["token_est"]),
                "can_rollback": len(versions) > 0,
            }
        )

    return {
        "workspace": workspace,
        "overview": {
            "skills_indexed": summary["skills_indexed"],
            "pre_archive_skills": summary["pre_archive_skills"],
            "queries_total": summary["queries_total"],
            "outcomes": outcomes,
            "hit_rate": hit_rate,
            "wrong_match_rate": wrong_match_rate,
            "failure_rate": failure_rate,
        },
        "operating_evidence_v3": evidence_v3,
        "overlap_clusters": audit.semantic_overlap_clusters[:30],
        "staged_proposals": staged_items,
        "evaluations": store.list_evaluations(limit=25),
        "approvals": store.list_approvals(limit=25),
        "validations": validations,
        "graph_stats": {
            "active_v3_skills": len(active_v3),
            "total_edges": len(edges),
            "edge_breakdown": edge_breakdown,
            "skills_with_tools": skills_with_tools,
            "skills_with_io": skills_with_io,
        },
        "recent_operations": store.list_operations(limit=20),
        "active_skills": active_skills_view,
    }


def render_dashboard_html(
    snapshot: Dict[str, Any],
    *,
    csrf_token: str,
    read_only: bool = False,
) -> str:
    """Render self-contained, strictly HTML-escaped local governance UI (zero external CDNs)."""
    ov = snapshot["overview"]
    gs = snapshot["graph_stats"]
    ev = snapshot["operating_evidence_v3"]
    hit_pct = f"{ov['hit_rate'] * 100:.1f}%" if ov["hit_rate"] is not None else "n/a"
    wm_pct = f"{ov['wrong_match_rate'] * 100:.1f}%" if ov["wrong_match_rate"] is not None else "n/a"
    mode_badge = "READ-ONLY PREVIEW" if read_only else "GOVERNANCE ACTIVE (MANUAL APPROVAL ONLY)"

    staged_cards: List[str] = []
    for item in snapshot["staged_proposals"]:
        rid = html.escape(str(item["run_id"]))
        sn = html.escape(str(item["skill_name"]))
        pin = html.escape(str(item["digest_pin"]))
        ct = html.escape(str(item["change_type"]))
        reason = html.escape(str(item["reason"]))
        diff_txt = html.escape(str(item["diff"]))
        sv_info = ""
        if item.get("semver_after"):
            sv_info = f" &middot; SemVer {html.escape(str(item.get('semver_before') or '0.0.0'))} &rarr; {html.escape(str(item['semver_after']))}"
        actions_html = ""
        if not read_only:
            actions_html = (
                f'<div class="actions">'
                f'<button class="btn approve" data-action="approve" data-run="{rid}" data-skill="{sn}" data-sha="{pin}">Approve &amp; Adopt</button>'
                f'<button class="btn reject" data-action="reject" data-run="{rid}" data-skill="{sn}" data-sha="{pin}">Reject</button>'
                f"</div>"
            )
        staged_cards.append(
            f'<div class="card">'
            f'<div class="card-head"><strong>{sn}</strong> <span class="tag">{ct}</span>'
            f'<span class="muted">run={rid} &middot; sha={pin[:12]}{sv_info}</span></div>'
            f'<p class="muted">{reason}</p>'
            f'<pre class="diff">{diff_txt}</pre>'
            f"{actions_html}</div>"
        )
    staged_html = "\n".join(staged_cards) or '<p class="muted">No pending staged proposals.</p>'

    cluster_rows = "".join(
        f"<tr><td>{html.escape(', '.join(c['skills']))}</td><td>{int(c['size'])}</td><td>{html.escape(str(c['max_cosine']))}</td></tr>"
        for c in snapshot["overlap_clusters"]
    ) or '<tr><td colspan="3" class="muted">No high-cosine overlap clusters detected.</td></tr>'

    eval_rows = "".join(
        f"<tr><td>{html.escape(str(e['id']))}</td><td>{html.escape(str(e['skill']))}</td>"
        f"<td><span class='tag'>{html.escape(str(e['status']))}</span></td>"
        f"<td>{int(e.get('n_pairs') or 0)}</td>"
        f"<td>{html.escape(str(e.get('baseline')))} &rarr; {html.escape(str(e.get('candidate')))}</td></tr>"
        for e in snapshot["evaluations"]
    ) or '<tr><td colspan="5" class="muted">No queued or completed evaluations yet.</td></tr>'

    val_rows = "".join(
        f"<tr><td>{html.escape(str(v['target_name']))}</td><td>{html.escape(str(v['target_type']))}</td>"
        f"<td>{'PASS' if v['passed'] else 'FAIL'}</td>"
        f"<td>{len(v.get('sandbox_cases') or [])}</td>"
        f"<td>{html.escape(str(v['baseline_score']))} &rarr; {html.escape(str(v['candidate_score']))}</td></tr>"
        for v in snapshot["validations"]
    ) or '<tr><td colspan="5" class="muted">No validation or sandbox trial records yet.</td></tr>'

    skill_rows_list: List[str] = []
    for sk in snapshot["active_skills"][:40]:
        sn = html.escape(str(sk["name"]))
        sha = html.escape(str(sk["content_hash"]))
        btns = ""
        if not read_only:
            btns = f'<button class="btn warn" data-action="archive" data-skill="{sn}" data-sha="{sha}">Archive</button>'
            if sk["can_rollback"]:
                btns += f' <button class="btn" data-action="rollback" data-skill="{sn}" data-sha="{sha}">Rollback</button>'
        skill_rows_list.append(
            f"<tr><td>{sn}</td><td>v{int(sk['version'])}</td><td>{html.escape(str(sk['role']))}</td>"
            f"<td>~{int(sk['token_est'])}</td><td><code>{sha[:12]}</code></td><td>{btns}</td></tr>"
        )
    skill_rows_html = "".join(skill_rows_list) or '<tr><td colspan="6" class="muted">No active skills indexed.</td></tr>'

    edge_summary = ", ".join(f"{html.escape(k)}: {int(v)}" for k, v in sorted(gs["edge_breakdown"].items())) or "none"

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>SkillFoundry Governance Dashboard</title>
<meta name="sf-csrf" content="{html.escape(csrf_token)}">
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background:#0f172a; color:#e2e8f0; margin:0; padding:24px; }}
  h1,h2 {{ margin:0 0 12px 0; color:#f8fafc; }}
  .bar {{ display:flex; justify-content:space-between; align-items:center; margin-bottom:20px; border-bottom:1px solid #1e293b; padding-bottom:12px; }}
  .badge {{ background:#1e293b; color:#38bdf8; padding:4px 10px; border-radius:999px; font-size:12px; font-weight:600; }}
  .kpis {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(170px, 1fr)); gap:12px; margin-bottom:24px; }}
  .kpi {{ background:#1e293b; border:1px solid #334155; border-radius:8px; padding:14px; }}
  .kpi .lbl {{ font-size:12px; color:#94a3b8; }}
  .kpi .val {{ font-size:24px; font-weight:700; margin-top:4px; color:#f8fafc; }}
  .section {{ margin-bottom:28px; }}
  .card {{ background:#1e293b; border:1px solid #334155; border-radius:8px; padding:14px; margin-bottom:12px; }}
  .card-head {{ display:flex; gap:10px; align-items:center; flex-wrap:wrap; }}
  .tag {{ background:#0284c7; color:#fff; font-size:11px; padding:2px 8px; border-radius:4px; }}
  .muted {{ color:#94a3b8; font-size:13px; }}
  pre.diff {{ background:#020617; color:#cbd5e1; padding:12px; border-radius:6px; overflow-x:auto; font-size:12px; max-height:280px; }}
  table {{ width:100%; border-collapse:collapse; background:#1e293b; border-radius:8px; overflow:hidden; }}
  th,td {{ text-align:left; padding:9px 12px; border-bottom:1px solid #334155; font-size:13px; }}
  th {{ background:#0f172a; color:#94a3b8; }}
  .actions {{ margin-top:10px; display:flex; gap:8px; }}
  .btn {{ background:#334155; color:#f8fafc; border:none; padding:6px 12px; border-radius:6px; cursor:pointer; font-size:12px; font-weight:600; }}
  .btn.approve {{ background:#16a34a; }}
  .btn.reject {{ background:#dc2626; }}
  .btn.warn {{ background:#d97706; }}
  #toast {{ position:fixed; bottom:18px; right:18px; background:#1e293b; border:1px solid #38bdf8; padding:10px 14px; border-radius:8px; display:none; }}
</style>
</head>
<body>
<div class="bar">
  <h1>SkillFoundry Local Governance &amp; Evidence</h1>
  <span class="badge">{html.escape(mode_badge)}</span>
</div>
<div class="kpis">
  <div class="kpi"><div class="lbl">Active Skills</div><div class="val">{int(ov['skills_indexed'])}</div></div>
  <div class="kpi"><div class="lbl">Live Hit Rate</div><div class="val">{html.escape(hit_pct)}</div></div>
  <div class="kpi"><div class="lbl">Wrong-Match Rate</div><div class="val">{html.escape(wm_pct)}</div></div>
  <div class="kpi"><div class="lbl">Verified Wins (v3)</div><div class="val">{int(ev['live']['verified_wins'])}</div></div>
  <div class="kpi"><div class="lbl">Pending Proposals</div><div class="val">{len(snapshot['staged_proposals'])}</div></div>
  <div class="kpi"><div class="lbl">Graph Edges</div><div class="val">{int(gs['total_edges'])}</div></div>
</div>

<div class="section">
  <h2>Staged Proposals &amp; Digest-Pinned Diffs</h2>
  {staged_html}
</div>

<div class="section">
  <h2>Evaluations (sf3_evaluations)</h2>
  <table><thead><tr><th>ID</th><th>Skill</th><th>Status</th><th>Pairs</th><th>Score</th></tr></thead><tbody>{eval_rows}</tbody></table>
</div>

<div class="section">
  <h2>Validation &amp; Sandbox Trials</h2>
  <table><thead><tr><th>Target</th><th>Type</th><th>Result</th><th>Sandbox Cases</th><th>Score</th></tr></thead><tbody>{val_rows}</tbody></table>
</div>

<div class="section">
  <h2>Overlap Clusters &amp; Dependency Graph</h2>
  <p class="muted">Graph breakdown: {edge_summary} &middot; Skills with tools: {int(gs['skills_with_tools'])} &middot; Skills with I/O: {int(gs['skills_with_io'])}</p>
  <table><thead><tr><th>Cluster Skills</th><th>Size</th><th>Max Cosine</th></tr></thead><tbody>{cluster_rows}</tbody></table>
</div>

<div class="section">
  <h2>Active Vault Governance</h2>
  <table><thead><tr><th>Skill</th><th>Version</th><th>Role</th><th>Tokens</th><th>SHA Pin</th><th>Actions</th></tr></thead><tbody>{skill_rows_html}</tbody></table>
</div>

<div id="toast"></div>
<script>
(function() {{
  const csrf = document.querySelector('meta[name="sf-csrf"]').content;
  const toast = document.getElementById('toast');
  function show(msg) {{ toast.textContent = msg; toast.style.display = 'block'; setTimeout(() => location.reload(), 900); }}
  document.addEventListener('click', async (ev) => {{
    const btn = ev.target.closest('button[data-action]');
    if (!btn) return;
    const action = btn.dataset.action;
    const payload = {{ skill_name: btn.dataset.skill, expected_sha256: btn.dataset.sha }};
    if (btn.dataset.run) payload.run_id = btn.dataset.run;
    const res = await fetch('/api/' + action, {{
      method: 'POST',
      headers: {{ 'Content-Type': 'application/json', 'X-SF-CSRF-Token': csrf }},
      body: JSON.stringify(payload)
    }});
    const body = await res.json();
    show(res.ok ? ('OK: ' + JSON.stringify(body)) : ('Blocked (' + res.status + '): ' + (body.error || 'failed')));
  }});
}})();
</script>
</body>
</html>
"""


class GovernanceDashboardServer(ThreadingHTTPServer):
    allow_reuse_address = True

    def __init__(
        self,
        server_address: Tuple[str, int],
        handler_cls: type[BaseHTTPRequestHandler],
        *,
        db: FoundryDB,
        store: V3Store,
        cfg: FoundryConfig,
        workspace: str,
        read_only: bool,
        csrf_token: str,
        ollama_client: Optional[Any] = None,
    ) -> None:
        self.db = db
        self.store = store
        self.cfg = cfg
        self.workspace = workspace
        self.read_only = read_only
        self.csrf_token = csrf_token
        self.ollama_client = ollama_client
        super().__init__(server_address, handler_cls)


def _make_handler() -> type[BaseHTTPRequestHandler]:
    class DashboardHandler(BaseHTTPRequestHandler):
        server: GovernanceDashboardServer

        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_security_headers(self) -> None:
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Referrer-Policy", "same-origin")
            self.send_header("Cache-Control", "no-store")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'",
            )

        def _send_json(self, status: int, payload: Dict[str, Any]) -> None:
            body = json.dumps(payload, indent=2).encode("utf-8")
            self.send_response(status)
            self._send_security_headers()
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_html(self, status: int, content: str) -> None:
            body = content.encode("utf-8")
            self.send_response(status)
            self._send_security_headers()
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _verify_csrf_and_origin(self, body_dict: Dict[str, Any]) -> Optional[Tuple[int, str]]:
            if self.server.read_only:
                return HTTPStatus.FORBIDDEN, "Dashboard is running in read-only preview mode."

            # Strict Same-Origin check via Origin / Referer header
            port = self.server.server_address[1]
            allowed_origins = {f"http://127.0.0.1:{port}", f"http://localhost:{port}"}
            origin = (self.headers.get("Origin") or "").strip()
            referer = (self.headers.get("Referer") or "").strip()
            if origin:
                if origin not in allowed_origins:
                    return HTTPStatus.FORBIDDEN, f"Cross-origin request rejected: {origin}"
            elif referer:
                parsed = urlparse(referer)
                ref_origin = f"{parsed.scheme}://{parsed.netloc}"
                if ref_origin not in allowed_origins:
                    return HTTPStatus.FORBIDDEN, f"Cross-origin referer rejected: {ref_origin}"
            else:
                return HTTPStatus.FORBIDDEN, "Missing Origin or Referer header on state-changing request."

            # Strict per-session CSRF token check (constant-time compare)
            token = (self.headers.get("X-SF-CSRF-Token") or str(body_dict.get("csrf_token") or "")).strip()
            if not token or not hmac.compare_digest(token, self.server.csrf_token):
                return HTTPStatus.FORBIDDEN, "Invalid or missing CSRF token."

            return None

        def _read_json_body(self) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
            try:
                length = int(self.headers.get("Content-Length") or "0")
            except ValueError:
                return None, "Invalid Content-Length."
            if length < 0 or length > 65536:
                return None, "Request body exceeds 64 KiB cap."
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                obj = json.loads(raw.decode("utf-8"))
            except Exception as exc:
                return None, f"Invalid JSON body: {exc}"
            if not isinstance(obj, dict):
                return None, "JSON body must be an object."
            return obj, None

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path == "/":
                snap = collect_dashboard_snapshot(
                    self.server.db, self.server.store, self.server.cfg, workspace=self.server.workspace
                )
                page = render_dashboard_html(
                    snap, csrf_token=self.server.csrf_token, read_only=self.server.read_only
                )
                self._send_html(HTTPStatus.OK, page)
                return
            if parsed.path == "/api/snapshot":
                snap = collect_dashboard_snapshot(
                    self.server.db, self.server.store, self.server.cfg, workspace=self.server.workspace
                )
                self._send_json(HTTPStatus.OK, {"ok": True, "read_only": self.server.read_only, "data": snap})
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "Not found"})

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            body, err = self._read_json_body()
            if err or body is None:
                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": err or "Bad request"})
                return

            guard = self._verify_csrf_and_origin(body)
            if guard is not None:
                code, msg = guard
                self._send_json(code, {"ok": False, "error": msg})
                return

            skill_name = str(body.get("skill_name") or "").strip()
            expected_sha = str(body.get("expected_sha256") or "").strip().lower()
            if not skill_name or not expected_sha:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"ok": False, "error": "Both skill_name and expected_sha256 digest pin are required."},
                )
                return

            try:
                if parsed.path == "/api/approve":
                    run_id = str(body.get("run_id") or "").strip()
                    if not run_id:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "run_id is required."})
                        return
                    runs = [r for r in list_staged_runs(self.server.cfg) if r["run_id"] == run_id]
                    if not runs:
                        self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": f"Run '{run_id}' not found."})
                        return
                    row = next((x for x in runs[0]["pending_skills"] if x["skill_name"] == skill_name), None)
                    if row is None:
                        self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": f"Pending proposal for '{skill_name}' not found."})
                        return
                    actual_pin = str(row.get("package_sha256") or row.get("sha256") or "").lower()
                    if actual_pin != expected_sha:
                        self._send_json(
                            HTTPStatus.CONFLICT,
                            {"ok": False, "error": f"Digest pin mismatch: expected {expected_sha[:12]}, actual {actual_pin[:12]}."},
                        )
                        return
                    res = adopt_staged_skill(
                        self.server.db,
                        self.server.cfg,
                        skill_name=skill_name,
                        run_id=run_id,
                        ollama_client=self.server.ollama_client,
                    )
                    self._send_json(HTTPStatus.OK, {"ok": True, "action": "approve", "result": res})
                    return

                if parsed.path == "/api/reject":
                    run_id = str(body.get("run_id") or "").strip()
                    if not run_id:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "run_id is required."})
                        return
                    runs = [r for r in list_staged_runs(self.server.cfg) if r["run_id"] == run_id]
                    if not runs:
                        self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": f"Run '{run_id}' not found."})
                        return
                    row = next((x for x in runs[0]["pending_skills"] if x["skill_name"] == skill_name), None)
                    if row is None:
                        self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": f"Pending proposal for '{skill_name}' not found."})
                        return
                    actual_pin = str(row.get("package_sha256") or row.get("sha256") or "").lower()
                    if actual_pin != expected_sha:
                        self._send_json(
                            HTTPStatus.CONFLICT,
                            {"ok": False, "error": f"Digest pin mismatch: expected {expected_sha[:12]}, actual {actual_pin[:12]}."},
                        )
                        return
                    res = reject_staged_skill(
                        self.server.cfg,
                        skill_name=skill_name,
                        run_id=run_id,
                        reason=str(body.get("reason") or "rejected_in_dashboard"),
                        reviewer=str(body.get("reviewer") or "dashboard-user"),
                    )
                    self._send_json(HTTPStatus.OK, {"ok": True, "action": "reject", "result": res})
                    return

                if parsed.path == "/api/archive":
                    row = self.server.db.get_skill(skill_name)
                    if not row:
                        self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": f"Active skill '{skill_name}' not found."})
                        return
                    if str(row["content_hash"]).lower() != expected_sha:
                        self._send_json(
                            HTTPStatus.CONFLICT,
                            {"ok": False, "error": "Skill content_hash drifted since page load; refresh before archiving."},
                        )
                        return
                    res = archive_skill(
                        self.server.db,
                        self.server.cfg,
                        skill_name=skill_name,
                        ollama_client=self.server.ollama_client,
                    )
                    self._send_json(HTTPStatus.OK, {"ok": True, "action": "archive", "result": res})
                    return

                if parsed.path == "/api/rollback":
                    row = self.server.db.get_skill(skill_name)
                    if not row:
                        self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": f"Active skill '{skill_name}' not found."})
                        return
                    if str(row["content_hash"]).lower() != expected_sha:
                        self._send_json(
                            HTTPStatus.CONFLICT,
                            {"ok": False, "error": "Skill content_hash drifted since page load; refresh before rollback."},
                        )
                        return
                    target_ver = body.get("target_version")
                    res = rollback_skill(
                        self.server.db,
                        self.server.cfg,
                        skill_name=skill_name,
                        target_version=int(target_ver) if target_ver is not None else None,
                        confirm=True,
                        ollama_client=self.server.ollama_client,
                    )
                    self._send_json(HTTPStatus.OK, {"ok": True, "action": "rollback", "result": res})
                    return

                self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "Unknown API endpoint."})
            except Exception as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)[:500]})

    return DashboardHandler


def create_dashboard_server(
    db: FoundryDB,
    store: V3Store,
    cfg: FoundryConfig,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    workspace: str = "default",
    read_only: bool = False,
    ollama_client: Optional[Any] = None,
) -> GovernanceDashboardServer:
    """Create a 127.0.0.1-only local Governance Dashboard server (strictly blocks non-loopback hosts)."""
    if host not in _ALLOWED_LOOPBACK_HOSTS:
        raise ValueError(f"Governance dashboard is strictly 127.0.0.1-only; refused host={host!r}.")
    token = secrets.token_urlsafe(32)
    return GovernanceDashboardServer(
        (host, int(port)),
        _make_handler(),
        db=db,
        store=store,
        cfg=cfg,
        workspace=workspace,
        read_only=read_only,
        csrf_token=token,
        ollama_client=ollama_client,
    )


def serve_dashboard(
    db: FoundryDB,
    store: V3Store,
    cfg: FoundryConfig,
    *,
    port: int = 8765,
    workspace: str = "default",
    read_only: bool = False,
    open_browser: bool = False,
    ollama_client: Optional[Any] = None,
) -> None:
    """Start the local 127.0.0.1 governance dashboard until KeyboardInterrupt."""
    server = create_dashboard_server(
        db,
        store,
        cfg,
        host="127.0.0.1",
        port=port,
        workspace=workspace,
        read_only=read_only,
        ollama_client=ollama_client,
    )
    bound_port = server.server_address[1]
    url = f"http://127.0.0.1:{bound_port}/"
    print(f"SkillFoundry Governance Dashboard running at {url} (read_only={read_only}, Ctrl+C to stop)")
    if open_browser:
        threading.Timer(0.25, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
