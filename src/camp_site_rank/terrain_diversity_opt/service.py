"""Service facade for M4 multi-channel calibration and sliding-window terrain diversity."""

from __future__ import annotations

from typing import Any

from camp_site_rank.campsite_attr_pack.contracts import BatchPackSummary
from camp_site_rank.pitch_vacancy_guard.contracts import InventoryEditionSnapshot
from camp_site_rank.rain_hazard_decay.contracts import HazardDecayReport
from camp_site_rank.terrain_diversity_opt.contracts import DiversityRerankReport
from camp_site_rank.terrain_diversity_opt.diversity_solver import (
    TerrainDiversitySolver,
    calibrate_heterogeneous_channels,
    measure_window_diversity,
)
from camp_site_rank.trip_score_calibrator.contracts import CalibrationBatchReport


class TerrainDiversityOptService:
    """Orchestrates heterogeneous recall-channel score calibration and terrain window reranking."""

    def __init__(self, policy: dict[str, Any] | None = None) -> None:
        cfg = (policy or {}).get("terrain_diversity", {})
        self._solver = TerrainDiversitySolver(cfg)

    def optimize_terrain_ranking(
        self,
        pack_summary: BatchPackSummary,
        calibration_report: CalibrationBatchReport,
        decay_report: HazardDecayReport,
        edition_snapshot: InventoryEditionSnapshot,
    ) -> DiversityRerankReport:
        """Execute calibrated multi-channel fusion and terrain sliding-window reranking."""
        return self._solver.rerank(
            pack_summary=pack_summary,
            calibration_report=calibration_report,
            decay_report=decay_report,
            edition_snapshot=edition_snapshot,
        )

    def compare_scale_calibration(
        self,
        raw_channels: dict[str, list[float]],
        weights: dict[str, float],
    ) -> dict[str, Any]:
        """Compare calibrated fusion scores against naive raw weighted sums ( diagnostic)."""
        calibrated, stats = calibrate_heterogeneous_channels(raw_channels, weights)
        count = len(next(iter(raw_channels.values()), []))
        naive_scores: list[float] = []
        calibrated_scores: list[float] = []
        for idx in range(count):
            naive_val = sum(float(weights.get(ch, 0.0)) * raw_channels[ch][idx] for ch in raw_channels)
            cal_val = sum(float(weights.get(ch, 0.0)) * calibrated[ch][idx] for ch in raw_channels)
            naive_scores.append(round(naive_val, 6))
            calibrated_scores.append(round(cal_val, 6))
        return {
            "naive_scores": naive_scores,
            "calibrated_scores": calibrated_scores,
            "channel_stats": [s.to_dict() for s in stats],
        }

    def inspect_sequence_diversity(self, terrains: list[str], window_size: int = 4) -> dict[str, int]:
        """Measure consecutive run length and minimum distinct terrains across sliding windows."""
        max_run, min_distinct = measure_window_diversity(terrains, window_size)
        return {
            "window_size": window_size,
            "max_consecutive_same_terrain": max_run,
            "min_distinct_per_window": min_distinct,
        }
