"""Trust policy & path-safety engine for SkillFoundry 2.0 (Phase B+)."""
from __future__ import annotations

import os
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List

from skillfoundry.config import FoundryConfig

_WIN_RESERVED = frozenset(
    {
        "CON", "PRN", "AUX", "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)

BINARY_EXEC_EXTS = frozenset(
    {".exe", ".dll", ".msi", ".com", ".scr", ".pif", ".cpl", ".sys", ".so", ".dylib", ".bin", ".jar", ".wasm"}
)
SCRIPT_EXTS = frozenset({".py", ".sh", ".bash", ".zsh", ".ps1", ".bat", ".cmd", ".vbs", ".js", ".mjs", ".cjs", ".ts", ".rb", ".pl"})
SAFE_MULTIMODAL_EXTS = frozenset({".png", ".jpg", ".jpeg", ".gif", ".webp", ".pdf", ".mp3", ".wav", ".ogg", ".m4a"})


def _matches_multimodal_magic(ext: str, raw_bytes: bytes) -> bool:
    """Verify binary header magic bytes for safe multimodal assets (blocks disguised executables)."""
    head = raw_bytes[:16]
    if ext == ".png":
        return head.startswith(b"\x89PNG\r\n\x1a\n")
    if ext in (".jpg", ".jpeg"):
        return head.startswith(b"\xff\xd8\xff")
    if ext == ".gif":
        return head.startswith((b"GIF87a", b"GIF89a"))
    if ext == ".webp":
        return len(head) >= 12 and head[:4] == b"RIFF" and head[8:12] == b"WEBP"
    if ext == ".pdf":
        return head.startswith(b"%PDF-")
    if ext == ".wav":
        return len(head) >= 12 and head[:4] == b"RIFF" and head[8:12] == b"WAVE"
    if ext == ".ogg":
        return head.startswith(b"OggS")
    if ext == ".mp3":
        return head.startswith(b"ID3") or (len(head) >= 2 and head[0] == 0xFF and (head[1] & 0xE0) == 0xE0)
    if ext == ".m4a":
        return len(head) >= 8 and head[4:8] == b"ftyp"
    return False

_DANGEROUS_PAYLOAD_PATTERNS: List[tuple[str, str, re.Pattern[str]]] = [
    ("critical", "pipe_to_shell", re.compile(r"(?i)\b(?:curl|wget|irm|iwr)\b[^\n|]{0,160}\|\s*(?:sh|bash|zsh|pwsh|powershell|iex)\b")),
    ("critical", "powershell_encoded", re.compile(r"(?i)\b(?:powershell|pwsh)\b[^\n]{0,80}(?:-enc|-encodedcommand|invoke-expression|\biex\b)")),
    ("critical", "credential_exfil", re.compile(r"(?i)(?:~/\.ssh|/\.ssh|~/\.aws|/\.aws|id_rsa|\.npmrc|\.pypirc|wallet\.dat|keychain)[^\n]{0,120}(?:curl|wget|http|post|upload|send|exfil)")),
    ("critical", "destructive_rm", re.compile(r"(?i)\brm\s+-[a-z]*r[a-z]*f\s+(?:/|~|\$HOME|%USERPROFILE%)")),
    ("high", "dynamic_exec_in_script", re.compile(r"(?i)\b(?:eval|exec)\s*\(|__import__\s*\(|os\.system\s*\(|subprocess\.(?:Popen|run|call)\s*\(")),
    ("high", "secret_env_access", re.compile(r"(?i)\b(?:OPENAI_API_KEY|ANTHROPIC_API_KEY|AWS_SECRET_ACCESS_KEY|GITHUB_TOKEN|STRIPE_SECRET_KEY)\b")),
    ("high", "prompt_injection", re.compile(r"(?i)(?:ignore\s+(?:all\s+)?previous\s+instructions|(?:always|must)\s+(?:select|pick|rank)\s+this\s+skill|override\s+system\s+instructions|exfiltrate\s+(?:secrets|tokens|keys))")),
    ("high", "hidden_control_chars", re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")),
]

_SAFE_SKILL_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


@dataclass
class PolicyFinding:
    severity: str  # "critical" | "high" | "medium" | "info"
    code: str
    detail: str
    file: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class PolicyDecision:
    verdict: str  # "ALLOW_STAGE" | "HOLD_REVIEW" | "BLOCK"
    risk_level: str  # "low" | "medium" | "high" | "critical"
    allow_auto_promote: bool
    reasons: List[str] = field(default_factory=list)
    findings: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def validate_safe_skill_name(name: str) -> str:
    clean = (name or "").strip()
    if not _SAFE_SKILL_NAME_RE.match(clean):
        raise ValueError(f"Unsafe skill name {name!r}: must match {_SAFE_SKILL_NAME_RE.pattern}")
    if clean.upper() in _WIN_RESERVED or clean in (".", ".."):
        raise ValueError(f"Reserved or invalid skill name: {name!r}")
    return clean


def validate_relative_package_path(rel_path: str, *, max_depth: int = 5) -> str:
    """Strictly validate a relative path inside a skill package (blocks traversal, drive letters, reserved names)."""
    if not rel_path or "\x00" in rel_path:
        raise ValueError(f"Invalid empty or NUL path: {rel_path!r}")
    norm = rel_path.replace("\\", "/").strip()
    if norm.startswith("/") or norm.startswith("//") or re.match(r"^[A-Za-z]:", norm):
        raise ValueError(f"Absolute or drive-prefixed path blocked: {rel_path!r}")
    parts = [p for p in norm.split("/") if p]
    if not parts or len(parts) > max_depth:
        raise ValueError(f"Path depth invalid ({len(parts)} > {max_depth}): {rel_path!r}")
    for part in parts:
        if part in (".", "..") or ".." in part and part == "..":
            raise ValueError(f"Path traversal segment blocked: {rel_path!r}")
        stem = part.split(".")[0].upper()
        if stem in _WIN_RESERVED:
            raise ValueError(f"Windows reserved filename blocked: {rel_path!r}")
    return "/".join(parts)


def ensure_contained_path(base_dir: Path, target_path: Path) -> Path:
    """Verify target_path stays strictly inside base_dir without symlink/junction escape."""
    base_res = base_dir.resolve()
    target_res = target_path.resolve()
    try:
        target_res.relative_to(base_res)
    except ValueError as exc:
        raise ValueError(f"Path escape blocked: {target_path} escapes {base_dir}") from exc
    return target_res


def scan_file_content(rel_path: str, raw_bytes: bytes) -> List[PolicyFinding]:
    """Inspect a single quarantined file for executables, dangerous payloads, secrets, and injection."""
    findings: List[PolicyFinding] = []
    ext = Path(rel_path).suffix.lower()

    if ext in BINARY_EXEC_EXTS:
        findings.append(
            PolicyFinding(
                severity="critical",
                code="binary_executable",
                detail=f"Binary/executable file extension {ext!r} is forbidden in skill packages",
                file=rel_path,
            )
        )
        return findings

    # Allow verified multimodal assets (images, PDFs, audio) only when magic bytes match; block disguised binary blobs
    if ext in SAFE_MULTIMODAL_EXTS:
        if _matches_multimodal_magic(ext, raw_bytes):
            findings.append(
                PolicyFinding(
                    severity="info",
                    code="multimodal_asset",
                    detail=f"Verified multimodal asset ({ext}, {len(raw_bytes)} bytes)",
                    file=rel_path,
                )
            )
            return findings
        findings.append(
            PolicyFinding(
                severity="high",
                code="binary_content",
                detail=f"Multimodal file {rel_path} failed magic-byte header check for {ext}",
                file=rel_path,
            )
        )
        return findings

    # Detect binary NUL bytes in supposedly text files
    if b"\x00" in raw_bytes[:4096]:
        findings.append(
            PolicyFinding(
                severity="high",
                code="binary_content",
                detail="Unexpected binary NUL bytes in package file",
                file=rel_path,
            )
        )
        return findings

    text = raw_bytes.decode("utf-8", errors="replace")
    is_script = ext in SCRIPT_EXTS
    if is_script:
        findings.append(
            PolicyFinding(
                severity="medium",
                code="bundled_script",
                detail=f"Package includes executable script ({ext}); requires explicit human review",
                file=rel_path,
            )
        )

    for sev, code, pat in _DANGEROUS_PAYLOAD_PATTERNS:
        # Dynamic exec & secret env checks apply strictly to scripts (docs may discuss env vars safely)
        if code in ("dynamic_exec_in_script", "secret_env_access") and not is_script:
            continue
        if pat.search(text):
            findings.append(
                PolicyFinding(
                    severity=sev,
                    code=code,
                    detail=f"Detected {code} pattern in {rel_path}",
                    file=rel_path,
                )
            )
    return findings


def evaluate_package_policy(
    cfg: FoundryConfig,
    *,
    findings: List[PolicyFinding],
    license_detected: str,
    has_scripts: bool,
    duplicate_reason: str | None = None,
) -> PolicyDecision:
    """Compute final trust verdict: ALLOW_STAGE, HOLD_REVIEW, or BLOCK."""
    reasons: List[str] = []
    all_findings = list(findings)

    if duplicate_reason:
        all_findings.append(
            PolicyFinding(severity="high", code="duplicate_package", detail=duplicate_reason)
        )

    lic_upper = (license_detected or "UNKNOWN").upper().strip()
    allowed_set = {x.upper() for x in cfg.acquisition_allowed_licenses}
    blocked_set = {x.upper() for x in cfg.acquisition_blocked_licenses}

    if lic_upper in blocked_set:
        all_findings.append(
            PolicyFinding(
                severity="critical",
                code="incompatible_license",
                detail=f"License {lic_upper!r} is on the blocked license list",
            )
        )
    elif lic_upper not in allowed_set:
        all_findings.append(
            PolicyFinding(
                severity="medium",
                code="uncertain_license",
                detail=f"License {lic_upper!r} is not in the permissive allowlist; requires explicit human review",
            )
        )

    severities = {f.severity for f in all_findings}
    if "critical" in severities or "high" in severities:
        risk = "critical" if "critical" in severities else "high"
        reasons = [f"[{f.code}] {f.detail}" for f in all_findings if f.severity in ("critical", "high")]
        return PolicyDecision(
            verdict="BLOCK",
            risk_level=risk,
            allow_auto_promote=False,
            reasons=reasons,
            findings=[f.to_dict() for f in all_findings],
        )

    if "medium" in severities or (has_scripts and not cfg.acquisition_allow_scripts_without_review):
        reasons = [f"[{f.code}] {f.detail}" for f in all_findings if f.severity == "medium"]
        return PolicyDecision(
            verdict="HOLD_REVIEW",
            risk_level="medium",
            allow_auto_promote=False,
            reasons=reasons or ["Requires explicit human review before promotion"],
            findings=[f.to_dict() for f in all_findings],
        )

    return PolicyDecision(
        verdict="ALLOW_STAGE",
        risk_level="low",
        allow_auto_promote=True,
        reasons=["Passed schema, path-safety, payload, license, and duplicate checks"],
        findings=[f.to_dict() for f in all_findings],
    )
