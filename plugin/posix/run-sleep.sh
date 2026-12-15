#!/usr/bin/env bash
# Nightly SkillFoundry maintenance runner (Linux cron / macOS launchd)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
if [[ -x "${REPO_ROOT}/.venv/bin/python" ]]; then
  PYTHON_BIN="${REPO_ROOT}/.venv/bin/python"
else
  PYTHON_BIN="${PYTHON_BIN:-python3}"
fi

LOG_DIR="${HOME}/.skillfoundry/logs"
mkdir -p "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/nightly-$(date +%Y%m%d-%H%M%S).log"

{
  echo "=== SkillFoundry Nightly Run $(date -Iseconds) ==="
  "${PYTHON_BIN}" -m skillfoundry.cli reindex
  "${PYTHON_BIN}" -m skillfoundry.cli tune-triggers
  "${PYTHON_BIN}" -m skillfoundry.cli sleep --backend ollama
  echo "=== Finished $(date -Iseconds) ==="
} >> "${LOG_FILE}" 2>&1
