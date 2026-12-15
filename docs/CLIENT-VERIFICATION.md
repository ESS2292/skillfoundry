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
| Codex | `codex.toml` | Not independently verified |
| Claude Code | `claude-code.mcp.json` | Not independently verified |
| Antigravity | `antigravity.mcp.json` | Not independently verified |
| Kerr, Kiro, Grok Build | Client-specific templates | Not independently verified |
| Cursor, GitHub Copilot, OpenCode | Generic MCP example; adapt to the client's documented configuration | Not independently verified |

For native acceptance, create a scratch profile with the tagged starter files.
Record client version, platform, SkillFoundry commit and model payer. Verify
that the client recognizes the entry skill, shows SkillFoundry's tools, requests
one skill for a synthetic task and reads its outline before emitting an artifact.
Verify the owner-approved outcome report links to that request. Test offline
model fallback and capture a redacted receipt. Do not count template or protocol
checks as native passes.
