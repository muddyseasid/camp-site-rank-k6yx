"""Multi-channel scale calibration and sliding-window terrain diversity solver."""

from __future__ import annotations

import math
from typing import Any

from camp_site_rank.campsite_attr_pack.contracts import BatchPackSummary
from camp_site_rank.pitch_vacancy_guard.contracts import InventoryEditionSnapshot
from camp_site_rank.rain_hazard_decay.contracts import HazardDecayReport
from camp_site_rank.terrain_diversity_opt.contracts import (
    ChannelScaleStats,
    DiversityRerankReport,
    RankedCampsiteCandidate,
)
from camp_site_rank.trip_score_calibrator.contracts import CalibrationBatchReport

DEFAULT_CHANNEL_WEIGHTS: dict[str, float] = {
    "booking_calibrated": 0.42,
    "editorial_scenic": 0.24,
    "nearby_drive_affinity": 0.18,
    "weather_vacancy_net": 0.16,
}


def _sigmoid(val: float) -> float:
    """Overflow-safe logistic sigmoid mapping standardized z-scores onto (0, 1)."""
    if val >= 0.0:
        z = math.exp(-min(val, 60.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(val, -60.0))
    return z / (1.0 + z)


def calibrate_heterogeneous_channels(
    raw_channels: dict[str, list[float]],
    weights: dict[str, float],
) -> tuple[dict[str, list[float]], list[ChannelScaleStats]]:
    """Standardize incompatible recall-channel scales via robust z-score + sigmoid."""
    calibrated: dict[str, list[float]] = {}
    stats_list: list[ChannelScaleStats] = []

    for channel_name, values in raw_channels.items():
        w = float(weights.get(channel_name, 0.0))
        if not values:
            calibrated[channel_name] = []
            stats_list.append(ChannelScaleStats(channel_name, 0.0, 0.0, 0.0, 0.0, w))
            continue

        n = len(values)
        mean_val = sum(values) / float(n)
        var = sum((x - mean_val) ** 2 for x in values) / float(n)
        std_val = math.sqrt(var)
        raw_min = min(values)
        raw_max = max(values)

        if std_val < 1e-9:
            # Constant channel collapses cleanly to neutral 0.5 without division by zero
            norm_vals = [0.5 for _ in values]
        else:
            norm_vals = [_sigmoid((x - mean_val) / std_val) for x in values]

        calibrated[channel_name] = [round(v, 8) for v in norm_vals]
        stats_list.append(
            ChannelScaleStats(
                channel_name=channel_name,
                raw_min=round(raw_min, 6),
                raw_max=round(raw_max, 6),
                raw_mean=round(mean_val, 6),
                raw_std=round(std_val, 6),
                weight=round(w, 6),
            )
        )
    return calibrated, stats_list


def measure_window_diversity(terrains: list[str], window_size: int) -> tuple[int, int]:
    """Return (max_consecutive_same_terrain, min_distinct_terrains_per_window)."""
    if not terrains:
        return 0, 0
    max_run = 1
    current_run = 1
    for idx in range(1, len(terrains)):
        if terrains[idx] == terrains[idx - 1]:
            current_run += 1
            if current_run > max_run:
                max_run = current_run
        else:
            current_run = 1

    eff_window = min(max(1, window_size), len(terrains))
    min_distinct = eff_window
    for start in range(0, len(terrains) - eff_window + 1):
        distinct = len(set(terrains[start : start + eff_window]))
        if distinct < min_distinct:
            min_distinct = distinct
    return max_run, min_distinct


class TerrainDiversitySolver:
    """Fuses multi-channel scores after scale calibration and optimizes sliding-window terrain diversity."""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        cfg = config or {}
        self._window_size = max(2, int(cfg.get("window_size", 4)))
        self._min_distinct = max(1, int(cfg.get("min_distinct_per_window", 3)))
        self._max_consecutive = max(1, int(cfg.get("max_consecutive_same_terrain", 1)))
        self._novelty_weight = max(0.0, float(cfg.get("mmr_novelty_weight", 0.24)))
        raw_weights = cfg.get("channel_weights")
        if isinstance(raw_weights, dict) and raw_weights:
            total_w = sum(max(0.0, float(v)) for v in raw_weights.values())
            if total_w > 0.0:
                self._weights = {str(k): max(0.0, float(v)) / total_w for k, v in raw_weights.items()}
            else:
                self._weights = dict(DEFAULT_CHANNEL_WEIGHTS)
        else:
            self._weights = dict(DEFAULT_CHANNEL_WEIGHTS)

    def _consecutive_tail_count(self, selected: list[dict[str, Any]], terrain: str) -> int:
        run = 0
        for item in reversed(selected):
            if item["terrain"] == terrain:
                run += 1
            else:
                break
        return run

    def _would_violate_window(
        self,
        selected: list[dict[str, Any]],
        candidate_terrain: str,
        remaining_pool: list[dict[str, Any]],
    ) -> bool:
        """Check whether appending candidate_terrain breaches consecutive cap or window distinct floor."""
        if self._consecutive_tail_count(selected, candidate_terrain) >= self._max_consecutive:
            return True
        if len(selected) + 1 >= self._window_size:
            prefix = [item["terrain"] for item in selected[-(self._window_size - 1) :]]
            window_terrains = set(prefix) | {candidate_terrain}
            available_distinct = len({item["terrain"] for item in remaining_pool} | set(prefix))
            required = min(self._min_distinct, available_distinct, self._window_size)
            if len(window_terrains) < required:
                return True
        return False

    def rerank(
        self,
        pack_summary: BatchPackSummary,
        calibration_report: CalibrationBatchReport,
        decay_report: HazardDecayReport,
        edition_snapshot: InventoryEditionSnapshot,
    ) -> DiversityRerankReport:
        """Calibrate multi-channel scores and greedily construct a terrain-diversified ranking."""
        if pack_summary.empty_batch or not pack_summary.vectors:
            return DiversityRerankReport(
                request_id=pack_summary.request_id,
                state_edition=edition_snapshot.state_edition,
                ranked_candidates=(),
                blocked_excluded_ids=(),
                abstained_excluded_ids=(),
                channel_stats=(),
                window_size=self._window_size,
                min_distinct_per_window=self._min_distinct,
                max_consecutive_same_terrain=self._max_consecutive,
                observed_max_consecutive=0,
                observed_min_window_distinct=0,
                window_diversity_satisfied=True,
            )

        cal_map = calibration_report.score_map()
        decay_map = decay_report.adjustment_map()

        eligible_rows: list[dict[str, Any]] = []
        blocked_ids: list[str] = []
        abstained_ids: list[str] = []

        for vec in pack_summary.vectors:
            wal_snap = edition_snapshot.snapshots.get(vec.site_id)
            decay_adj = decay_map.get(vec.site_id)
            cal_score = cal_map.get(vec.site_id)

            is_blocked = (
                (wal_snap is not None and wal_snap.hard_blocked)
                or (decay_adj is not None and decay_adj.hard_blocked)
            )
            if is_blocked:
                blocked_ids.append(vec.site_id)
                continue

            if cal_score is None or cal_score.decision == "ABSTAIN":
                abstained_ids.append(vec.site_id)
                continue

            eff_vacant = decay_adj.effective_vacant_pitches if decay_adj is not None else vec.vacant_pitches
            net_weather = decay_adj.net_weather_vacancy_score if decay_adj is not None else 0.5
            alert_level = decay_adj.alert_level if decay_adj is not None else "CLEAR"

            eligible_rows.append(
                {
                    "vec": vec,
                    "site_id": vec.site_id,
                    "name": vec.name,
                    "terrain": vec.terrain,
                    "vacant_pitches": eff_vacant,
                    "weekend_impressions": vec.weekend_impressions,
                    "booking_calibrated": cal_score.booking_probability,
                    "editorial_scenic": vec.editorial_scenic_raw,
                    "nearby_drive_affinity": vec.nearby_drive_affinity_raw,
                    "weather_vacancy_net": net_weather,
                    "alert_level": alert_level,
                }
            )

        if not eligible_rows:
            return DiversityRerankReport(
                request_id=pack_summary.request_id,
                state_edition=edition_snapshot.state_edition,
                ranked_candidates=(),
                blocked_excluded_ids=tuple(sorted(blocked_ids)),
                abstained_excluded_ids=tuple(sorted(abstained_ids)),
                channel_stats=(),
                window_size=self._window_size,
                min_distinct_per_window=self._min_distinct,
                max_consecutive_same_terrain=self._max_consecutive,
                observed_max_consecutive=0,
                observed_min_window_distinct=0,
                window_diversity_satisfied=True,
            )

        # Calibrate heterogeneous channels BEFORE weighted linear fusion
        raw_channel_matrix = {
            "booking_calibrated": [row["booking_calibrated"] for row in eligible_rows],
            "editorial_scenic": [row["editorial_scenic"] for row in eligible_rows],
            "nearby_drive_affinity": [row["nearby_drive_affinity"] for row in eligible_rows],
            "weather_vacancy_net": [row["weather_vacancy_net"] for row in eligible_rows],
        }
        calibrated_matrix, stats_list = calibrate_heterogeneous_channels(
            raw_channel_matrix, self._weights
        )

        pool: list[dict[str, Any]] = []
        for idx, row in enumerate(eligible_rows):
            ch_values = {
                ch_name: calibrated_matrix[ch_name][idx] for ch_name in raw_channel_matrix
            }
            fused = sum(self._weights.get(ch, 0.0) * val for ch, val in ch_values.items())
            row_copy = dict(row)
            row_copy["calibrated_channels"] = ch_values
            row_copy["fused_base_score"] = round(fused, 8)
            pool.append(row_copy)

        # Deterministic initial sort before diversity-aware greedy selection
        pool.sort(key=lambda item: (-item["fused_base_score"], item["site_id"]))

        selected: list[dict[str, Any]] = []
        remaining = list(pool)

        while remaining:
            recent_window = [item["terrain"] for item in selected[-(self._window_size - 1) :]]
            terrain_counts_all: dict[str, int] = {}
            for item in selected:
                terrain_counts_all[item["terrain"]] = terrain_counts_all.get(item["terrain"], 0) + 1

            feasible: list[tuple[float, float, dict[str, Any]]] = []
            fallback: list[tuple[float, float, dict[str, Any]]] = []

            for cand in remaining:
                terr = cand["terrain"]
                in_recent = recent_window.count(terr)
                global_freq = terrain_counts_all.get(terr, 0)
                # Novelty bonus rewards unseen terrains inside the active sliding window
                novelty = (1.0 if in_recent == 0 else (0.30 / float(in_recent + 1))) * (
                    1.0 / (1.0 + 0.25 * float(global_freq))
                )
                adj_score = cand["fused_base_score"] + self._novelty_weight * novelty
                entry = (adj_score, novelty, cand)
                if not self._would_violate_window(selected, terr, remaining):
                    feasible.append(entry)
                else:
                    fallback.append(entry)

            bucket = feasible if feasible else fallback
            bucket.sort(key=lambda item: (-item[0], -item[2]["fused_base_score"], item[2]["site_id"]))
            best_adj, best_novelty, chosen = bucket[0]
            chosen["diversity_adjusted_score"] = round(best_adj, 6)
            chosen["terrain_novelty_bonus"] = round(self._novelty_weight * best_novelty, 6)
            selected.append(chosen)
            remaining = [item for item in remaining if item["site_id"] != chosen["site_id"]]

        ranked_objects = tuple(
            RankedCampsiteCandidate(
                rank=pos,
                site_id=item["site_id"],
                name=item["name"],
                terrain=item["terrain"],
                state_edition=edition_snapshot.state_edition,
                vacant_pitches=item["vacant_pitches"],
                weekend_impressions=item["weekend_impressions"],
                fused_base_score=round(item["fused_base_score"], 6),
                diversity_adjusted_score=item["diversity_adjusted_score"],
                terrain_novelty_bonus=item["terrain_novelty_bonus"],
                calibrated_channels={k: round(v, 6) for k, v in item["calibrated_channels"].items()},
                booking_probability=round(item["booking_calibrated"], 6),
                net_weather_vacancy_score=round(item["weather_vacancy_net"], 6),
                alert_level=item["alert_level"],
            )
            for pos, item in enumerate(selected, start=1)
        )

        ordered_terrains = [c.terrain for c in ranked_objects]
        obs_max_consec, obs_min_distinct = measure_window_diversity(ordered_terrains, self._window_size)
        total_distinct = len(set(ordered_terrains))
        effective_min_req = min(self._min_distinct, total_distinct, len(ordered_terrains))
        satisfied = (
            (obs_max_consec <= self._max_consecutive or total_distinct <= 1)
            and (obs_min_distinct >= effective_min_req)
        )

        return DiversityRerankReport(
            request_id=pack_summary.request_id,
            state_edition=edition_snapshot.state_edition,
            ranked_candidates=ranked_objects,
            blocked_excluded_ids=tuple(sorted(blocked_ids)),
            abstained_excluded_ids=tuple(sorted(abstained_ids)),
            channel_stats=tuple(stats_list),
            window_size=self._window_size,
            min_distinct_per_window=self._min_distinct,
            max_consecutive_same_terrain=self._max_consecutive,
            observed_max_consecutive=obs_max_consec,
            observed_min_window_distinct=obs_min_distinct,
            window_diversity_satisfied=satisfied,
        )
