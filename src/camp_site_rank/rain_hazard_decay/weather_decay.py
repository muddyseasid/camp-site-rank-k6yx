"""Exponential half-life rainfall/wind hazard decay and near-term vacant pitch boost curves."""

from __future__ import annotations

import math
from typing import Any

from camp_site_rank.campsite_attr_pack.contracts import BatchPackSummary, PackedCampsiteVector
from camp_site_rank.pitch_vacancy_guard.contracts import (
    InventoryEditionSnapshot,
    PitchHazardSnapshot,
)
from camp_site_rank.rain_hazard_decay.contracts import (
    HazardDecayReport,
    WeatherVacancyAdjustment,
)

ALERT_PENALTY_TABLE: dict[str, float] = {
    "CLEAR": 0.0,
    "YELLOW": 0.14,
    "ORANGE": 0.45,
    "RED": 1.0,
    "SOLDOUT": 1.0,
}


class WeatherDecayCurveEngine:
    """Computes time-decayed rain/wind penalties and near-term open-pitch priority boosts."""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        cfg = config or {}
        self._rain_half_life = max(1.0, float(cfg.get("rain_half_life_hours", 14.0)))
        self._wind_half_life = max(1.0, float(cfg.get("wind_half_life_hours", 10.0)))
        self._severe_rain_mm = max(1.0, float(cfg.get("severe_rain_mm_per_hr", 18.0)))
        self._severe_wind_mps = max(1.0, float(cfg.get("severe_wind_mps", 15.5)))
        self._near_term_horizon = max(1.0, float(cfg.get("near_term_horizon_hours", 48.0)))
        self._boost_cap = max(0.0, float(cfg.get("near_term_urgency_boost_cap", 0.36)))
        self._scarcity_floor = int(cfg.get("low_vacancy_scarcity_floor", 1))
        self._scarcity_ceil = max(self._scarcity_floor, int(cfg.get("low_vacancy_scarcity_ceil", 6)))

    def _half_life_weight(self, hour_offset: float, half_life_hours: float) -> float:
        """Compute exponential decay weight 2^(-t / half_life)."""
        return math.exp(-math.log(2.0) * max(0.0, hour_offset) / half_life_hours)

    def decayed_rain_risk(self, hourly_rain_mm: tuple[float, ...], hours_to_checkin: float) -> float:
        """Aggregate hourly rainfall risk with temporal half-life decay and heavy-rain nonlinearity."""
        if not hourly_rain_mm:
            return 0.04
        weighted_risk = 0.0
        weight_sum = 0.0
        lead_decay = self._half_life_weight(max(0.0, hours_to_checkin - 6.0), self._rain_half_life * 1.5)
        for hour_idx, rain_mm in enumerate(hourly_rain_mm):
            step_w = self._half_life_weight(float(hour_idx), self._rain_half_life)
            base_norm = min(1.0, max(0.0, rain_mm) / self._severe_rain_mm)
            # Convex ramp penalizes downpours disproportionately over drizzle
            convex_risk = 0.60 * base_norm + 0.40 * (base_norm ** 1.65)
            weighted_risk += step_w * convex_risk
            weight_sum += step_w
        mean_risk = (weighted_risk / weight_sum) if weight_sum > 0.0 else 0.0
        # Closer check-in hours make active rainfall less likely to clear before arrival
        effective = mean_risk * (0.55 + 0.45 * lead_decay)
        return round(max(0.0, min(1.0, effective)), 6)

    def decayed_wind_risk(self, hourly_wind_mps: tuple[float, ...], hours_to_checkin: float) -> float:
        """Aggregate hourly wind gust hazard over tent-stability threshold with half-life decay."""
        if not hourly_wind_mps:
            return 0.03
        weighted_risk = 0.0
        weight_sum = 0.0
        lead_decay = self._half_life_weight(max(0.0, hours_to_checkin - 4.0), self._wind_half_life * 1.6)
        calm_threshold = 4.5
        span = max(1.0, self._severe_wind_mps - calm_threshold)
        for hour_idx, wind_mps in enumerate(hourly_wind_mps):
            step_w = self._half_life_weight(float(hour_idx), self._wind_half_life)
            excess = max(0.0, wind_mps - calm_threshold)
            norm = min(1.0, excess / span)
            step_risk = 0.50 * norm + 0.50 * (norm ** 1.5)
            weighted_risk += step_w * step_risk
            weight_sum += step_w
        mean_risk = (weighted_risk / weight_sum) if weight_sum > 0.0 else 0.0
        effective = mean_risk * (0.50 + 0.50 * lead_decay)
        return round(max(0.0, min(1.0, effective)), 6)

    def near_term_vacancy_boost(
        self,
        vacant_pitches: int,
        total_pitches: int,
        hours_to_checkin: float,
        rain_penalty: float,
        hard_blocked: bool,
    ) -> float:
        """Compute urgency boost for campsites with scarce near-term open pitches in fair weather."""
        if hard_blocked or vacant_pitches < self._scarcity_floor:
            return 0.0
        if hours_to_checkin > self._near_term_horizon:
            return 0.0
        # Urgency increases as check-in approaches within 48h window
        time_urgency = math.exp(-max(0.0, hours_to_checkin) / (self._near_term_horizon * 0.55))
        # Scarce open inventory (1..scarcity_ceil pitches) receives higher urgency than abundant lots
        if vacant_pitches <= self._scarcity_ceil:
            scarcity = 1.0 - 0.11 * float(vacant_pitches - self._scarcity_floor)
        else:
            ratio = vacant_pitches / float(max(1, total_pitches))
            scarcity = max(0.12, 0.35 * (1.0 - min(1.0, ratio)))
        # Suppress urgency boost if heavy rain makes near-term arrival unsafe
        weather_gate = max(0.0, 1.0 - 1.45 * rain_penalty)
        boost = self._boost_cap * time_urgency * max(0.0, scarcity) * weather_gate
        return round(max(0.0, min(self._boost_cap, boost)), 6)

    def evaluate_site(
        self,
        vec: PackedCampsiteVector,
        wal_snap: PitchHazardSnapshot | None,
        state_edition: int,
    ) -> WeatherVacancyAdjustment:
        """Evaluate combined weather decay and WAL-synced vacancy urgency for a single site."""
        eff_vacant = wal_snap.vacant_pitches if wal_snap is not None else vec.vacant_pitches
        alert_level = wal_snap.alert_level if wal_snap is not None else "CLEAR"
        hard_blocked = wal_snap.hard_blocked if wal_snap is not None else (eff_vacant <= 0)
        promo_delta = wal_snap.promo_delta if wal_snap is not None else 0.0

        rain_pen = self.decayed_rain_risk(vec.hourly_rain_mm, vec.hours_to_checkin)
        wind_pen = self.decayed_wind_risk(vec.hourly_wind_mps, vec.hours_to_checkin)
        alert_pen = ALERT_PENALTY_TABLE.get(alert_level.upper(), 0.25)
        vacancy_boost = self.near_term_vacancy_boost(
            vacant_pitches=eff_vacant,
            total_pitches=vec.total_pitches,
            hours_to_checkin=vec.hours_to_checkin,
            rain_penalty=rain_pen,
            hard_blocked=hard_blocked,
        )

        if hard_blocked:
            net_score = -1.0
            reason = f"blocked_by_{alert_level.lower()}_edition_{state_edition}"
        else:
            net_score = (
                0.50
                + vacancy_boost
                + promo_delta
                - 0.58 * rain_pen
                - 0.32 * wind_pen
                - 0.45 * alert_pen
            )
            net_score = max(-0.95, min(1.0, net_score))
            reason = (
                f"rain_pen={rain_pen:.3f},wind_pen={wind_pen:.3f},"
                f"near_term_boost={vacancy_boost:.3f},vacant={eff_vacant}"
            )

        peak_rain = max(vec.hourly_rain_mm) if vec.hourly_rain_mm else 0.0
        peak_wind = max(vec.hourly_wind_mps) if vec.hourly_wind_mps else 0.0

        return WeatherVacancyAdjustment(
            site_id=vec.site_id,
            terrain=vec.terrain,
            state_edition=state_edition,
            effective_vacant_pitches=eff_vacant,
            alert_level=alert_level,
            hard_blocked=hard_blocked,
            decayed_rain_penalty=rain_pen,
            decayed_wind_penalty=wind_pen,
            alert_severity_penalty=round(alert_pen, 6),
            near_term_vacancy_boost=vacancy_boost,
            promo_delta=round(promo_delta, 6),
            net_weather_vacancy_score=round(net_score, 6),
            peak_rain_mm=round(peak_rain, 3),
            peak_wind_mps=round(peak_wind, 3),
            explanation=reason,
        )

    def evaluate_batch(
        self,
        pack_summary: BatchPackSummary,
        edition_snapshot: InventoryEditionSnapshot,
    ) -> HazardDecayReport:
        """Compute time-decayed hazard penalties and vacancy boosts across the entire batch."""
        if pack_summary.empty_batch or not pack_summary.vectors:
            return HazardDecayReport(
                request_id=pack_summary.request_id,
                state_edition=edition_snapshot.state_edition,
                adjustments=(),
                blocked_count=0,
                boosted_near_term_count=0,
                mean_rain_penalty=0.0,
            )

        results: list[WeatherVacancyAdjustment] = []
        blocked_count = 0
        boosted_count = 0

        for vec in pack_summary.vectors:
            wal_snap = edition_snapshot.snapshots.get(vec.site_id)
            adj = self.evaluate_site(vec, wal_snap, edition_snapshot.state_edition)
            results.append(adj)
            if adj.hard_blocked:
                blocked_count += 1
            if adj.near_term_vacancy_boost >= 0.05:
                boosted_count += 1

        mean_rain = sum(item.decayed_rain_penalty for item in results) / float(len(results))
        return HazardDecayReport(
            request_id=pack_summary.request_id,
            state_edition=edition_snapshot.state_edition,
            adjustments=tuple(results),
            blocked_count=blocked_count,
            boosted_near_term_count=boosted_count,
            mean_rain_penalty=round(mean_rain, 6),
        )
