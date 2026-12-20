# Client verification

For the built-wheel smoke test, install the wheel in a fresh environment and run
`python scripts/smoke_release_wheel.py` from the source tag. The script launches
the **installed** MCP server over stdio in a disposable workspace, exports and
indexes sample skills, then checks tool discovery, an offline search, and a
progressive read. It does not start or edit any IDE and does not use a paid model.

The backend test suite covers nine client labels and checks the corresponding
templates. Neither is equivalent to verifying end-to-end behavior in nine IDEs.

| Client | Config template | Native-client status |
| --- | --- | --- |
| Claude Code | `claude-code.mcp.json` | Verified natively (`v2.1.335`, Windows 11 x64; see receipt below) |
| Antigravity | `antigravity.mcp.json` | Verified natively (`v1.6.1`, Windows 11 x64; see receipt below) |
| Codex | `codex.toml` | Not independently verified (template & MCP stdio tested only) |
| Kerr, Kiro, Grok Build | Client-specific templates | Not independently verified (template & MCP stdio tested only) |
| Cursor, GitHub Copilot, OpenCode | Generic MCP example; adapt to the client's documented configuration | Not independently verified (template & MCP stdio tested only) |

For native acceptance, create a scratch profile with the tagged starter files.
Record client version, platform, SkillFoundry commit and model payer. Verify
that the client recognizes the entry skill, shows SkillFoundry's tools, requests
one skill for a synthetic task and reads its outline before emitting an artifact.
Verify the owner-approved outcome report links to that request. Test offline
model fallback and capture a redacted receipt. Do not count template or protocol
checks as native passes.

---

## Redacted Native Acceptance Receipts

### 1. Claude Code (`2.1.335`) — Isolated Scratch Starter Profile + Offline Fallback

- **Client & Platform:** Claude Code `2.1.335` on Windows 11 (`10.0.26300`, `x64`, CPython `3.13.17`, FastMCP `4.2.7`).
- **SkillFoundry Version / Baseline Commit:** `0.4.1` (tested from `a67e463` + `0.4.1` release tree).
- **Model Payer:** SkillFoundry retrieval/ranking/indexing ran at **`$0.00` local cost** under forced offline fallback (`OLLAMA_HOST=http://127.0.0.1:1`, `backend=fts5_only_fallback`); host client session ran under the maintainer's existing Claude Code subscription (`--strict-mcp-config`).
- **Setup & Entry Skill Discovery:** `skillfoundry starter <SCRATCH>/starter` exported 14 starter files; `.claude/skills/skillfoundry/SKILL.md` loaded in `<SCRATCH>`; `skillfoundry reindex` indexed the 6 synthetic starter skills offline.
- **Verified Native Agent Flow & SQLite Audit Receipt:**
  1. `foundry_find` called for synthetic intent `"Normalize inconsistent CSV headers and validate column counts"` (`skip_judge=true`) -> recorded `query_log.id = 1`, `suggested_skill = "csv-data-normalizer"`, `top_score = 0.8197`, `judged = 0` (`fts5_only_fallback`).
  2. `foundry_get` called with `mode="outline"` (`query_id = 1`), followed by progressive section reads (`Rules`, `Verification`) before writing `<SCRATCH>/csv_checklist.md`.
  3. Owner-approved `foundry_report` recorded `outcome_log.id = 1`, `skill_name = "csv-data-normalizer"`, `skill_version = 1`, `outcome = "worked"`, `harness = "claude-code"`.

```json
{
  "client": "Claude Code 2.1.335",
  "platform": "Windows-11-10.0.26300-x64",
  "offline_fallback": "OLLAMA_HOST=http://127.0.0.1:1 (fts5_only_fallback)",
  "query_log_row": {
    "id": 1,
    "mode": "find",
    "intent": "Normalize inconsistent CSV headers and validate column counts",
    "top_score": 0.8197,
    "judged": 0,
    "suggested_skill": "csv-data-normalizer"
  },
  "artifact_emitted_after_outline_read": "<SCRATCH>/csv_checklist.md",
  "outcome_log_row": {
    "id": 1,
    "skill_name": "csv-data-normalizer",
    "outcome": "worked",
    "skill_version": 1,
    "harness": "claude-code"
  }
}
```

### 2. Google Antigravity (`1.6.1`) — Live Native MCP Session + Isolated Scratch Offline Fallback

- **Client & Platform:** Google Antigravity `1.6.1` on Windows 11 (`10.0.26300`, `x64`, CPython `3.13.17`, FastMCP `4.2.7`).
- **SkillFoundry Version / Baseline Commit:** `0.4.1` (tested from `a67e463` + `0.4.1` release tree).
- **Model Payer:** SkillFoundry retrieval/ranking/judging ran at **`$0.00` local cost** (local Ollama + forced offline `OLLAMA_HOST=http://127.0.0.1:1` fallback test); host client session ran under the maintainer's Antigravity session.
- **Verified Native Agent Flow & Decision-Pinned v3 Audit Receipt:**
  1. Entry skill `skillfoundry/SKILL.md` loaded and all 24 `skillfoundry` MCP tools discovered natively.
  2. `foundry_plan_v3` called (`request_id = "agy-native-accept-v041-plan-1"`, `workspace = "sf-native-accept-v041"`, `harness = "antigravity"`) for synthetic SQLite migration audit task -> recorded `decision_id = "dec-c8d483c126dada0b"`, `action = "select"`, `skill = "migration-safety"`, `version = 1`, `package_sha = "bffc740f30beec60e81cf0d6ad3cfdfeab89194e942bc01510cfe6fa9a423d53"`.
  3. `foundry_read_v3` called with `mode="outline"` (`request_id = "agy-native-accept-v041-read-1"`, pinned to `dec-c8d483c126dada0b`) -> returned 14-section outline in **`288` tokens** (`81.4%` reduction vs `1,551` full tokens) before writing `<SCRATCH>/antigravity_artifact.md`.
  4. Owner-approved `foundry_report_v3` (`request_id = "agy-native-accept-v041-report-1"`, pinned to `dec-c8d483c126dada0b`) -> recorded `result_id = "res-ba87eeb934a7ebbe"`, `verified = true`, `learning_eligible = true`.
  5. **Offline Fallback Check (`OLLAMA_HOST=http://127.0.0.1:1`):** Isolated scratch starter profile indexed 6 skills under `fts5_only_fallback`, ran `migrate-v3`, resolved `csv-data-normalizer` (`decision_id = "dec-8e20118a29321c65"`), and served `foundry_read_v3(mode="outline")` (`92` tokens) with zero unhandled errors.

```json
{
  "client": "Antigravity 1.6.1",
  "platform": "Windows-11-10.0.26300-x64",
  "plan_receipt": {
    "request_id": "agy-native-accept-v041-plan-1",
    "decision_id": "dec-c8d483c126dada0b",
    "action": "select",
    "skill": "migration-safety",
    "version": 1,
    "package_sha": "bffc740f30beec60e81cf0d6ad3cfdfeab89194e942bc01510cfe6fa9a423d53"
  },
  "outline_read_receipt": {
    "request_id": "agy-native-accept-v041-read-1",
    "mode": "outline",
    "tokens": 288,
    "full_cost_tokens": 1551
  },
  "report_receipt": {
    "request_id": "agy-native-accept-v041-report-1",
    "result_id": "res-ba87eeb934a7ebbe",
    "verified": true,
    "learning_eligible": true
  },
  "offline_fallback_receipt": {
    "ollama_host": "http://127.0.0.1:1",
    "backend": "fts5_only_fallback",
    "decision_id": "dec-8e20118a29321c65",
    "skill": "csv-data-normalizer",
    "outline_tokens": 92
  }
}
```
