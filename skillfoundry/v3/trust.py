"""U06: Supply-chain trust, provenance, permission, digest, and immutable-revision verification."""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from skillfoundry.config import FoundryConfig
from skillfoundry.promoter import _verify_package_structural_integrity
from skillfoundry.v3.identity import compute_dir_digests

_IMMUTABLE_SHA_RE = re.compile(r"^[0-9a-fA-F]{40,64}$")
_MUTABLE_REFS = frozenset({"main", "master", "head", "latest", "develop", "dev", "trunk", "staging", "nightly"})


@dataclass
class TrustVerificationResult:
    skill: str
    eligible_for_review: bool
    active: bool  # Always False during inspection; inspection never activates a package
    reason: str
    package_sha: str
    observed_sha: str
    revision: str
    license: str
    unauthorized_permissions: List[str] = field(default_factory=list)
    issues: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def is_immutable_revision(revision: str) -> bool:
    rev = (revision or "").strip()
    if not rev or rev.lower() in _MUTABLE_REFS:
        return False
    if _IMMUTABLE_SHA_RE.match(rev):
        return True
    # Allow explicit immutable content digests like sha256:...
    if rev.startswith("sha256:") and len(rev) == 71 and re.fullmatch(r"[0-9a-fA-F]{64}", rev[7:]):
        return True
    return False


def verify_package_trust(
    *,
    skill: str,
    revision: str,
    package_sha: str,
    observed_sha: Optional[str] = None,
    package_dir: Optional[Path] = None,
    license_name: str = "UNKNOWN",
    allowed_licenses: Optional[Sequence[str]] = None,
    blocked_licenses: Optional[Sequence[str]] = None,
    permissions: Optional[Sequence[str]] = None,
    allowed_permissions: Optional[Sequence[str]] = None,
    quarantined: bool = True,
    provenance_verified: bool = True,
    dependencies_passed: bool = True,
    sandbox_passed: bool = True,
    cfg: Optional[FoundryConfig] = None,
) -> TrustVerificationResult:
    """Verify supply-chain provenance, digest, immutable revision, license, permissions, and quarantine isolation."""
    eff_cfg = cfg or FoundryConfig()
    actual_sha = observed_sha
    issues: List[str] = []

    if package_dir is not None and Path(package_dir).exists():
        dir_sha, _, _ = compute_dir_digests(Path(package_dir))
        if actual_sha is None:
            actual_sha = dir_sha
        struct_issues = _verify_package_structural_integrity(Path(package_dir), eff_cfg)
        issues.extend(struct_issues)

    actual_sha = (actual_sha or "").lower().strip()
    expected_sha = (package_sha or "").lower().strip()

    if not quarantined:
        return TrustVerificationResult(
            skill=skill,
            eligible_for_review=False,
            active=False,
            reason="quarantine",
            package_sha=expected_sha,
            observed_sha=actual_sha,
            revision=revision,
            license=license_name,
            issues=["Candidate was not isolated in quarantine."],
        )

    if not is_immutable_revision(revision):
        return TrustVerificationResult(
            skill=skill,
            eligible_for_review=False,
            active=False,
            reason="mutable_revision",
            package_sha=expected_sha,
            observed_sha=actual_sha,
            revision=revision,
            license=license_name,
            issues=[f"Mutable or unpinned source revision '{revision}' rejected."],
        )

    if not expected_sha or len(expected_sha) != 64 or actual_sha != expected_sha:
        return TrustVerificationResult(
            skill=skill,
            eligible_for_review=False,
            active=False,
            reason="digest",
            package_sha=expected_sha,
            observed_sha=actual_sha,
            revision=revision,
            license=license_name,
            issues=[f"Observed package SHA-256 ({actual_sha[:12]}) != declared ({expected_sha[:12]})."],
        )

    req_perms = list(permissions or [])
    allow_perms = set(allowed_permissions or [])
    unauth = [p for p in req_perms if p not in allow_perms]
    if unauth:
        return TrustVerificationResult(
            skill=skill,
            eligible_for_review=False,
            active=False,
            reason="permission",
            package_sha=expected_sha,
            observed_sha=actual_sha,
            revision=revision,
            license=license_name,
            unauthorized_permissions=unauth,
            issues=[f"Unauthorized package permissions requested: {unauth}"],
        )

    allow_lic = {x.upper() for x in (allowed_licenses if allowed_licenses is not None else eff_cfg.acquisition_allowed_licenses)}
    block_lic = {x.upper() for x in (blocked_licenses if blocked_licenses is not None else eff_cfg.acquisition_blocked_licenses)}
    lic_up = (license_name or "UNKNOWN").strip().upper()
    if lic_up in block_lic or lic_up not in allow_lic:
        return TrustVerificationResult(
            skill=skill,
            eligible_for_review=False,
            active=False,
            reason="license",
            package_sha=expected_sha,
            observed_sha=actual_sha,
            revision=revision,
            license=license_name,
            issues=[f"License '{license_name}' is not permitted."],
        )

    if not provenance_verified:
        return TrustVerificationResult(
            skill=skill,
            eligible_for_review=False,
            active=False,
            reason="provenance",
            package_sha=expected_sha,
            observed_sha=actual_sha,
            revision=revision,
            license=license_name,
            issues=["Provenance verification failed."],
        )

    if not dependencies_passed:
        return TrustVerificationResult(
            skill=skill,
            eligible_for_review=False,
            active=False,
            reason="dependency",
            package_sha=expected_sha,
            observed_sha=actual_sha,
            revision=revision,
            license=license_name,
            issues=["Package dependency check failed."],
        )

    if issues:
        combined = list(issues)
        if not sandbox_passed:
            combined.append("Isolated sandbox trial failed.")
        return TrustVerificationResult(
            skill=skill,
            eligible_for_review=False,
            active=False,
            reason="security",
            package_sha=expected_sha,
            observed_sha=actual_sha,
            revision=revision,
            license=license_name,
            issues=combined,
        )

    if not sandbox_passed:
        return TrustVerificationResult(
            skill=skill,
            eligible_for_review=False,
            active=False,
            reason="sandbox",
            package_sha=expected_sha,
            observed_sha=actual_sha,
            revision=revision,
            license=license_name,
            issues=["Isolated sandbox trial failed."],
        )

    return TrustVerificationResult(
        skill=skill,
        eligible_for_review=True,
        active=False,
        reason="verified",
        package_sha=expected_sha,
        observed_sha=actual_sha,
        revision=revision,
        license=license_name,
    )
