"""Public data contracts for heterogeneous score calibration and terrain diversity reranking."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class ChannelScaleStats:
    """Distribution statistics captured before per-channel scale calibration."""

    channel_name: str
    raw_min: float
    raw_max: float
    raw_mean: float
    raw_std: float
    weight: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RankedCampsiteCandidate:
    """Single campsite positioned by calibrated multi-channel fusion and terrain diversity."""

    rank: int
    site_id: str
    name: str
    terrain: str
    state_edition: int
    vacant_pitches: int
    weekend_impressions: int
    fused_base_score: float
    diversity_adjusted_score: float
    terrain_novelty_bonus: float
    calibrated_channels: dict[str, float]
    booking_probability: float
    net_weather_vacancy_score: float
    alert_level: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DiversityRerankReport:
    """Output of M4 multi-channel fusion and sliding-window terrain diversity optimization."""

    request_id: str
    state_edition: int
    ranked_candidates: tuple[RankedCampsiteCandidate, ...]
    blocked_excluded_ids: tuple[str, ...]
    abstained_excluded_ids: tuple[str, ...]
    channel_stats: tuple[ChannelScaleStats, ...]
    window_size: int
    min_distinct_per_window: int
    max_consecutive_same_terrain: int
    observed_max_consecutive: int
    observed_min_window_distinct: int
    window_diversity_satisfied: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "state_edition": self.state_edition,
            "eligible_ranked_count": len(self.ranked_candidates),
            "blocked_excluded_ids": list(self.blocked_excluded_ids),
            "abstained_excluded_ids": list(self.abstained_excluded_ids),
            "window_size": self.window_size,
            "min_distinct_per_window": self.min_distinct_per_window,
            "max_consecutive_same_terrain": self.max_consecutive_same_terrain,
            "observed_max_consecutive": self.observed_max_consecutive,
            "observed_min_window_distinct": self.observed_min_window_distinct,
            "window_diversity_satisfied": self.window_diversity_satisfied,
            "channel_stats": [stat.to_dict() for stat in self.channel_stats],
            "ranked_candidates": [cand.to_dict() for cand in self.ranked_candidates],
        }
