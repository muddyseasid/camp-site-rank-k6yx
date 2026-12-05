"""M3: Rainfall and wind gust half-life decay with near-term vacant pitch urgency curves."""

from __future__ import annotations

from camp_site_rank.rain_hazard_decay.contracts import (
    HazardDecayReport,
    WeatherVacancyAdjustment,
)
from camp_site_rank.rain_hazard_decay.service import RainHazardDecayService

__all__ = [
    "HazardDecayReport",
    "RainHazardDecayService",
    "WeatherVacancyAdjustment",
]
