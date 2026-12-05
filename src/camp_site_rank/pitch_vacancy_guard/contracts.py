"""Public data contracts for pitch vacancy optimistic locking and hazard rule arbitration."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


class VersionConflictError(RuntimeError):
    """Raised when an optimistic CAS update supplies a stale campsite state version."""

    def __init__(self, site_id: str, expected_version: int, actual_version: int | None) -> None:
        self.site_id = site_id
        self.expected_version = expected_version
        self.actual_version = actual_version
        super().__init__(
            f"Optimistic lock conflict on {site_id}: expected version {expected_version}, "
            f"actual version {actual_version}"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "error": "version_conflict",
            "site_id": self.site_id,
            "expected_version": self.expected_version,
            "actual_version": self.actual_version,
        }


@dataclass(frozen=True)
class HazardRuleSignal:
    """Single operational or meteorological rule signal attached to a campsite."""

    rule_type: str
    source: str
    detail: str
    delta: float

    @classmethod
    def from_mapping(cls, data: dict[str, Any]) -> HazardRuleSignal:
        rule_type = str(data.get("rule_type") or "SOFT_ADVISORY").strip().upper()
        source = str(data.get("source") or "system").strip()
        detail = str(data.get("detail") or "unspecified").strip()
        try:
            delta = float(data.get("delta", 0.0))
        except (TypeError, ValueError):
            delta = 0.0
        return cls(rule_type=rule_type, source=source, detail=detail, delta=delta)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RuleConflictTrace:
    """Audit record documenting which rule won and which lower-priority rules were suppressed."""

    site_id: str
    winning_rule: str
    suppressed_rules: tuple[str, ...]
    hard_blocked: bool
    effective_alert_level: str
    reason: str
    had_conflict: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PitchHazardSnapshot:
    """Authoritative per-site inventory and weather hazard view at a specific WAL version."""

    site_id: str
    terrain: str
    total_pitches: int
    vacant_pitches: int
    alert_level: str
    alert_reason: str
    hard_blocked: bool
    promo_delta: float
    version: int
    active_rules: tuple[HazardRuleSignal, ...]
    conflict_trace: RuleConflictTrace

    def to_dict(self) -> dict[str, Any]:
        return {
            "site_id": self.site_id,
            "terrain": self.terrain,
            "total_pitches": self.total_pitches,
            "vacant_pitches": self.vacant_pitches,
            "alert_level": self.alert_level,
            "alert_reason": self.alert_reason,
            "hard_blocked": self.hard_blocked,
            "promo_delta": self.promo_delta,
            "version": self.version,
            "active_rules": [rule.to_dict() for rule in self.active_rules],
            "conflict_trace": self.conflict_trace.to_dict(),
        }


@dataclass(frozen=True)
class InventoryEditionSnapshot:
    """Global WAL edition snapshot propagated to decay, diversity, quota, and journal modules."""

    state_edition: int
    snapshots: dict[str, PitchHazardSnapshot]
    blocked_site_ids: tuple[str, ...]
    conflict_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "state_edition": self.state_edition,
            "site_count": len(self.snapshots),
            "blocked_site_ids": list(self.blocked_site_ids),
            "conflict_count": self.conflict_count,
            "snapshots": {sid: snap.to_dict() for sid, snap in sorted(self.snapshots.items())},
        }
