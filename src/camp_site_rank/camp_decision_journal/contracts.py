"""Public data contracts for campsite ranking decision journals and invariant verification."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class InvariantCheckResult:
    """Result of a single post-ranking safety or conservation invariant check."""

    name: str
    passed: bool
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DecisionAuditEntry:
    """Persisted and optionally exported decision audit snapshot for a ranking request."""

    journal_id: str
    request_id: str
    state_edition: int
    created_at: str
    published_site_ids: tuple[str, ...]
    blocked_site_ids: tuple[str, ...]
    abstained_site_ids: tuple[str, ...]
    exposure_capped_site_ids: tuple[str, ...]
    terrain_distribution: dict[str, int]
    invariant_checks: tuple[InvariantCheckResult, ...]
    all_invariants_passed: bool
    checksum_sha256: str
    export_path: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "journal_id": self.journal_id,
            "request_id": self.request_id,
            "state_edition": self.state_edition,
            "created_at": self.created_at,
            "published_count": len(self.published_site_ids),
            "published_site_ids": list(self.published_site_ids),
            "blocked_site_ids": list(self.blocked_site_ids),
            "abstained_site_ids": list(self.abstained_site_ids),
            "exposure_capped_site_ids": list(self.exposure_capped_site_ids),
            "terrain_distribution": dict(self.terrain_distribution),
            "all_invariants_passed": self.all_invariants_passed,
            "invariant_checks": [chk.to_dict() for chk in self.invariant_checks],
            "checksum_sha256": self.checksum_sha256,
            "export_path": self.export_path,
        }
