"""Public data contracts for weather hazard time decay and near-term vacancy weighting."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class WeatherVacancyAdjustment:
    """Weather hazard decay penalty and near-term vacant pitch urgency boost for one campsite."""

    site_id: str
    terrain: str
    state_edition: int
    effective_vacant_pitches: int
    alert_level: str
    hard_blocked: bool
    decayed_rain_penalty: float
    decayed_wind_penalty: float
    alert_severity_penalty: float
    near_term_vacancy_boost: float
    promo_delta: float
    net_weather_vacancy_score: float
    peak_rain_mm: float
    peak_wind_mps: float
    explanation: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class HazardDecayReport:
    """Batch report of time-decayed weather penalties and near-term vacancy boosts."""

    request_id: str
    state_edition: int
    adjustments: tuple[WeatherVacancyAdjustment, ...]
    blocked_count: int
    boosted_near_term_count: int
    mean_rain_penalty: float

    def adjustment_map(self) -> dict[str, WeatherVacancyAdjustment]:
        return {adj.site_id: adj for adj in self.adjustments}

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "state_edition": self.state_edition,
            "evaluated_count": len(self.adjustments),
            "blocked_count": self.blocked_count,
            "boosted_near_term_count": self.boosted_near_term_count,
            "mean_rain_penalty": self.mean_rain_penalty,
            "adjustments": [adj.to_dict() for adj in self.adjustments],
        }
