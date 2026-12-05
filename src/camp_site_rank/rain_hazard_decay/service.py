"""Service facade for M3 rainfall/wind hazard time decay and near-term vacancy weighting."""

from __future__ import annotations

from typing import Any

from camp_site_rank.campsite_attr_pack.contracts import BatchPackSummary
from camp_site_rank.pitch_vacancy_guard.contracts import InventoryEditionSnapshot
from camp_site_rank.rain_hazard_decay.contracts import HazardDecayReport
from camp_site_rank.rain_hazard_decay.weather_decay import WeatherDecayCurveEngine


class RainHazardDecayService:
    """Propagates WAL hazard/vacancy editions into time-decayed weather and urgency adjustments."""

    def __init__(self, policy: dict[str, Any] | None = None) -> None:
        cfg = (policy or {}).get("weather_decay", {})
        self._engine = WeatherDecayCurveEngine(cfg)

    def compute_decay_adjustments(
        self,
        pack_summary: BatchPackSummary,
        edition_snapshot: InventoryEditionSnapshot,
    ) -> HazardDecayReport:
        """Compute time-decayed weather penalties and near-term open-pitch boosts."""
        return self._engine.evaluate_batch(
            pack_summary=pack_summary,
            edition_snapshot=edition_snapshot,
        )

    def preview_decay_curve(
        self,
        hourly_rain_mm: list[float],
        hourly_wind_mps: list[float],
        hours_to_checkin: float,
        vacant_pitches: int,
        total_pitches: int = 20,
    ) -> dict[str, Any]:
        """Simulate the rain/wind decay penalties and urgency boost for arbitrary inputs."""
        rain_tuple = tuple(float(x) for x in hourly_rain_mm)
        wind_tuple = tuple(float(x) for x in hourly_wind_mps)
        rain_pen = self._engine.decayed_rain_risk(rain_tuple, hours_to_checkin)
        wind_pen = self._engine.decayed_wind_risk(wind_tuple, hours_to_checkin)
        boost = self._engine.near_term_vacancy_boost(
            vacant_pitches=vacant_pitches,
            total_pitches=total_pitches,
            hours_to_checkin=hours_to_checkin,
            rain_penalty=rain_pen,
            hard_blocked=(vacant_pitches <= 0),
        )
        return {
            "hours_to_checkin": hours_to_checkin,
            "vacant_pitches": vacant_pitches,
            "decayed_rain_penalty": rain_pen,
            "decayed_wind_penalty": wind_pen,
            "near_term_vacancy_boost": boost,
        }
