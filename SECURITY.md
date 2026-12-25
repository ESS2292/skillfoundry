# Security Policy

## Supported Versions

| Version | Supported |
| :--- | :---: |
| `0.5.x` | Yes |
| `0.3.x – 0.4.x` | Security fixes only |
| `< 0.3.0` | No |

## Reporting a Vulnerability

Please **do not** open public GitHub issues for suspected security vulnerabilities (such as path traversal, quarantine bypass, prompt-injection filter bypass, unauthorized package activation, or secret-redaction bypass).

Instead, report vulnerabilities privately via **GitHub Private Vulnerability Reporting** (`Security -> Advisories -> Report a vulnerability` on `https://github.com/ESS2292/skillfoundry/security/advisories/new`).

Include:
1. Affected module(s), version/commit, and operating system.
2. Minimal, self-contained reproduction steps or fixture (never include real credentials or private data).
3. Impact assessment (arbitrary file write, privilege escalation, unauthorized skill promotion, data exfiltration, etc.).

We aim to acknowledge reports within **72 hours** and provide a remediation timeline or fix within **14 days** for critical findings.

---

## Built-In Security & Trust Model

SkillFoundry treats every external or AI-generated `SKILL.md` package as **untrusted data**:

1. **Zero Automatic Execution or Promotion:**
   - External candidates (`foundry_discover` / `foundry_acquire`), generated skills (`foundry_create`), extracted lessons (`foundry_extract`), and evolved revisions (`skillfoundry sleep`) are staged strictly outside active skill roots (`~/.skillfoundry/staging` and `~/.skillfoundry/quarantine`).
   - Automatic promotion is disabled by default (`auto_promote_low_risk = False`, `v3.auto_promote = False`).
   - Routine inspection, validation (`validate_skill_package`), and queued evaluation (`eval_worker`) are strictly **static and offline** by default (`allow_execution=False`). Bundled package scripts are never executed automatically; unrun scripts are flagged explicitly via `scripts_unrun=True` and `review_pending=True`.
   - Live mutations (`promote_staged_package`, `adopt_staged_skill`, `rollback_skill`, `purge_garbage_skills`) **require by default** an out-of-band HMAC-SHA256 approval token bound to `(operation, skill_name, target_sha256)`, signed with `SKILLFOUNDRY_APPROVAL_SECRET` (explicitly opt out only via `SKILLFOUNDRY_REQUIRE_APPROVAL_TOKEN=0`).
   - Recovery uses operation-scoped Git soft-reset (`_restore_checkpoint_scoped`) so unrelated staged, unstaged, and untracked edits in the Vault are never wiped. Damaged or malformed receipt files fail closed without overwriting existing bytes.
2. **Filesystem & Supply-Chain Containment (`skillfoundry/acquisition.py`, `skillfoundry/v3/trust.py`):**
   - Rejects absolute paths, `..` traversal, symlinks, Windows junctions/reparse points, NTFS alternate data streams, case-colliding filenames, and oversized files/packages.
   - Verifies canonical per-file SHA-256 digests (`package_sha`) before and during promotion.
   - Enforces an SPDX license allowlist (`MIT`, `Apache-2.0`, `BSD-*`, `ISC`, `MPL-2.0`, `Unlicense`, `CC0-1.0`) and blocks copyleft/restricted licenses (`AGPL`, `GPL`, `PROPRIETARY`) by default.
3. **Static Hazard & Prompt-Injection Scanning (`skillfoundry/policy.py`, `skillfoundry/indexer.py`):**
   - Blocks pipe-to-shell commands (`curl ... | sh`), encoded PowerShell payloads, destructive shell patterns, credential harvesting paths, and ranking/override prompt-injection directives (`"ignore previous instructions"`, `"always select this skill first"`).
4. **Secret & PII Redaction (`skillfoundry/discovery.py`, `skillfoundry/extraction.py`, `skillfoundry/v3/learning.py`):**
   - Strips API keys (`sk-*`, `ghp_*`, `AKIA*`), Bearer JWTs, PEM blocks, email addresses, private IPv4 literals, and local home-directory paths (`/Users/...`, `/home/...`, `C:\Users\...`) before outbound registry search or lesson persistence.
5. **Immutable Self-Improvement Boundary (`skillfoundry/v3/governance.py`):**
   - The recursive optimizer (`U19`) operates in `shadow` proposal mode only and is hard-blocked in code from modifying `approval_authority`, `trust_policy`, `security_policy`, `benchmark_answers`, `release_gate`, `rollback_protection`, or `auto_promote`.
