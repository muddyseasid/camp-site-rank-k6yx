"""Public data contracts for weekend exposure capping and terrain quota conservation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class TerrainQuotaAllocation:
    """Largest-remainder integer slot allocation audit record for a single terrain."""

    terrain: str
    target_share: float
    available_candidates: int
    exact_fractional_quota: float
    allocated_slots: int
    remainder: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class FinalCampsiteSlot:
    """Final published campsite entry on the weekend search ranking page."""

    final_rank: int
    site_id: str
    name: str
    terrain: str
    state_edition: int
    vacant_pitches: int
    weekend_impressions: int
    exposure_throttle_factor: float
    diversity_adjusted_score: float
    final_exposure_score: float
    booking_probability: float
    net_weather_vacancy_score: float
    alert_level: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class FinalExposurePlan:
    """Final quota-conserved and exposure-capped weekend campsite ranking plan."""

    request_id: str
    state_edition: int
    requested_slots: int
    effective_target_slots: int
    final_slots: tuple[FinalCampsiteSlot, ...]
    terrain_quotas: tuple[TerrainQuotaAllocation, ...]
    quota_sum_conserved: bool
    exposure_capped_ids: tuple[str, ...]
    soft_throttled_ids: tuple[str, ...]
    blocked_excluded_ids: tuple[str, ...]
    abstained_excluded_ids: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "state_edition": self.state_edition,
            "requested_slots": self.requested_slots,
            "effective_target_slots": self.effective_target_slots,
            "published_count": len(self.final_slots),
            "quota_sum_conserved": self.quota_sum_conserved,
            "exposure_capped_ids": list(self.exposure_capped_ids),
            "soft_throttled_ids": list(self.soft_throttled_ids),
            "blocked_excluded_ids": list(self.blocked_excluded_ids),
            "abstained_excluded_ids": list(self.abstained_excluded_ids),
            "terrain_quotas": [q.to_dict() for q in self.terrain_quotas],
            "final_slots": [slot.to_dict() for slot in self.final_slots],
        }
