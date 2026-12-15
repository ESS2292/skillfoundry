# Nightly SkillFoundry maintenance runner (Windows Task Scheduler)
$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$VenvPython = Join-Path $RepoRoot ".venv\Scripts\python.exe"
$Python = if (Test-Path $VenvPython) { $VenvPython } else { "python" }
$LogDir = Join-Path $env:USERPROFILE ".skillfoundry\logs"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$LogFile = Join-Path $LogDir ("nightly-" + (Get-Date -Format "yyyyMMdd-HHmmss") + ".log")

"=== SkillFoundry Nightly Run $(Get-Date -Format o) ===" | Out-File -FilePath $LogFile -Encoding utf8
& $Python -m skillfoundry.cli reindex *>> $LogFile
& $Python -m skillfoundry.cli tune-triggers *>> $LogFile
& $Python -m skillfoundry.cli sleep --backend ollama *>> $LogFile
"=== Finished $(Get-Date -Format o) ===" | Out-File -FilePath $LogFile -Append -Encoding utf8
