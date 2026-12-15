# SkillFoundry Architecture

SkillFoundry is a local-first skill intelligence layer mediating between AI coding agents (via the Model Context Protocol and CLI) and an out-of-context, Git-versioned Vault of `SKILL.md` packages.

## 1. Core Architectural Principles

1. **Out-of-Context Vault Isolation:** Instead of injecting hundreds of `SKILL.md` files into every agent startup prompt, client skill directories hold only a small pinned core (plus the front-door `skillfoundry` skill). All remaining skills live inside `~/.skillfoundry/vault` and are retrieved, composed, and progressively sliced on demand.
2. **Read-Only Agent Execution, Append-Only Telemetry:** During normal tasks, MCP agents can only **plan/retrieve**, **read** approved active revisions in place, and **append** outcome/lesson telemetry. Live Vault mutations (`adopt`, `cull`, `archive`, `restore`, `rollback`) require explicit operator confirmation and pass through write-ahead journaling.
3. **Zero Mandatory Paid APIs & Modest Hardware Footprint:** Every component operates offline or against local [Ollama](https://ollama.com/) (`nomic-embed-text` for 768-d embeddings, confidence-gated `gemma4:e2b` with `keep_alive="0"` for 0 MB idle VRAM, and `qwen2.5-coder:7b` for offline `SkillOpt` evolution), degrading deterministically to SQLite FTS5 BM25 when no model server is running.

---

## 2. System Topology

```mermaid
flowchart TB
    subgraph Clients["AI Coding Clients (MCP over stdio)"]
        C1["Claude Code / Codex / Cursor"]
        C2["Antigravity / Copilot / Kiro / Kerr / OpenCode / Grok"]
    end

    subgraph Server["SkillFoundry Python Engine"]
        MCP["FastMCP Server (18 v1/v2 + 6 v3 Tools)"]
        CLI["Operator CLI (27 Commands)"]
        Plan["v3 Planner: U01 Decompose -> U02 Rank -> U03 Graph -> U04 Compose"]
        Read["U16 Progressive Section Reader (outline / section / full)"]
        Trust["U06 Quarantine Inspector, SPDX Gate & Hazard Scanner"]
        Eval["U07 Multi-Arm Benchmark & U10 Cluster-Bootstrap Gate"]
        Prom["Write-Ahead Journaled Promoter & Digest-Verified Rollback"]
    end

    subgraph Storage["Local Persistence (~/.skillfoundry)"]
        DB[("foundry.db (SQLite WAL + FTS5 + 14 sf3_* Tables)")]
        Vault[("Git-Backed Vault (Immutable Revisions)")]
        Stage[("Quarantine & Staging (Untrusted Proposals)")]
        Blobs[("Content-Addressed .blobs & .operations Journals")]
    end

    subgraph LocalModels["Optional Local Inference (127.0.0.1:11434)"]
        Emb["nomic-embed-text (768d)"]
        Jdg["gemma4:e2b (keep_alive=0)"]
        Slp["qwen2.5-coder:7b (SkillOpt-Sleep)"]
    end

    Clients <--> MCP
    CLI --> Plan & Trust & Eval & Prom
    MCP --> Plan & Read & Trust & Eval
    Plan <--> DB
    Plan -.-> Emb & Jdg
    Read --> Vault & DB
    Trust --> Stage & DB
    Eval -.-> Slp
    Eval --> Stage & DB
    Prom --> Vault & Blobs & DB
```

---

## 3. Storage & Schema Layers

SkillFoundry maintains full backward compatibility with its v2 SQLite schema while adding 14 transactional `sf3_*` tables via four atomic `BEGIN IMMEDIATE` migrations (`skillfoundry/v3/sql/301..304.sql`):

| Migration Group | Tables | Key Invariants |
| :--- | :--- | :--- |
| **v1/v2 Core** (`db.py`) | `skills`, `skills_fts`, `pre_archive_skills`, `query_log`, `suggest_log`, `outcome_log`, `golden_anchors`, `skill_versions`, `discovery_cache`, `external_candidates`, `skill_provenance`, `validation_evidence`, `extracted_lessons` | Preserved verbatim for v1/v2 tool and CLI compatibility; WAL mode with FTS5 virtual index. |
| **301 Registry** | `sf3_revisions`, `sf3_heads`, `sf3_edges` | `(skill, version)` binds to one immutable `package_sha` (canonical NFC POSIX file list digest) and Draft 2020-12 manifest; `sf3_heads` tracks active/archived state and optimistic `generation`; `sf3_edges` pins `requires`, `complements`, `conflicts`, `replaces`, and `alternative` relations. |
| **302 Decisions** | `sf3_decisions`, `sf3_items`, `sf3_results`, `sf3_lessons` | Request-ID idempotent routing records (`CONFLICT` on mutated input reuse); one outcome per `(decision, skill)` preventing interleaved session cross-talk; workspace-scoped redacted lessons. |
| **303 Evaluation** | `sf3_evaluations`, `sf3_trials`, `sf3_approvals` | Multi-arm trial storage keyed by `(evaluation, case_id, arm, repeat_no)`; explicit reviewer approvals bound to candidate/baseline/policy digests with expiration and revocation checks. |
| **304 Operations** | `sf3_operations`, `sf3_receipts`, `sf3_cache`, `sf3_events` | Partial unique index enforces at most one unresolved operation per skill; immutable `sf3_receipts` issued only after file, Git, and SQLite index agree; TTL cache pinned to `policy_sha` and `catalog_sha`. |

---

## 4. Routing, Ranking & Composition Pipeline (`skillfoundry/v3/planner.py`)

1. **Task Decomposition & Policy Guard (`U01`, `decompose.py`):**
   - Tokenizes capability requirements while preserving short domain identifiers (`UI`, `QA`, `AI`, `C#`, `SQL`, `RTL`).
   - Checks hard constraints first: denied tools, offline mode without cached local data, and impossible token budgets (`action = "block"`).
   - Filters elementary direct micro-tasks (`action = "abstain"`) and critically underspecified or missing-attachment prompts (`action = "clarify"`).
   - Splits sequential multi-deliverable requests into ordered `SubtaskSpec` stages.
2. **Hybrid Retrieval & Expected-Success Ranking (`U02`, `ranking.py`):**
   - Executes dense cosine search over unpacked float32 vectors and stopword-free, alias-enriched FTS5 BM25 search.
   - Scores every eligible, compatible, within-budget candidate using the closed-form expected-success objective:
     $$\text{Score} = 0.34\,T + 0.24\,\text{coverage} + 0.18\,\text{success} + 0.10\,\text{profile} + 0.08\,\text{reliability} + 0.06\left(1 - \frac{\text{cost}}{\text{budget}}\right)$$
     where $T = 0.65\max(0, \cos) + 0.35\frac{d + 0.85\,l}{1.85}$ (or $l$ alone in offline FTS5 fallback), $d, l = \frac{61}{60 + \text{rank}}$, and $\text{success} = \frac{\text{wins} + 2}{\text{wins} + \text{losses} + \text{wrong} + 4}$.
3. **Dependency Graph & Joint Sequence Composition (`U03`, `U04`, `graph.py`, `composer.py`):**
   - Searches bounded candidate combinations (`<= 512` states, `<= 3` skills) maximizing joint expected score across distinct skills within `token_budget`.
   - Expands `requires` prerequisites in topological order, substitutes `alternative` skills when a dependency is missing, and blocks on dependency cycles, `conflicts`, incompatible artifact handoffs, or budget overrun.
4. **Progressive Context Loading (`U16`, `reader.py`):**
   - `foundry_read_v3` verifies that the requested `(skill, version, package_sha)` was authorized by `decision_id` in the caller's workspace, then slices `outline`, named `section`, or budget-bounded sections in original source order without dropping mandatory rules.

---

## 5. Statistical Release Gate & Crash-Safe Recovery

- **Strict Grade & Evidence Hygiene (`F05`, `F07`):** Behavioral grading requires finite unit scores in `[0, 1]` for both baseline and candidate; timeouts or empty JSON fail closed. Synthetic stress tasks (`origin="dream"`) are restricted to training splits and excluded from release metrics.
- **Paired Cluster-Bootstrap Gate (`U10`, `evidence.py`):** Promotion eligibility requires `>= 30` real observed/curated paired trials across `>= 5` task families, a 10,000-draw seed-31001 family-cluster bootstrap 2.5th percentile gain `> 0`, non-negative verified success delta, zero critical regressions, zero unauthorized activations, and an explicit unexpired approval record.
- **Transactional Write-Ahead Recovery (`F09`–`F12`, `promoter.py`, `operations.py`):** Before any Vault write or deletion, SkillFoundry saves content-addressed blobs, verifies a clean Git snapshot matching target bytes, writes an operation journal, performs atomic `os.replace` swaps, reindexes SQLite, and seals one receipt. Interrupted pre-commit operations compensate automatically on startup; rollbacks verify exact historical SHA-256 digests or fail closed.
