"""Service facade for M2 booking-intent scoring and probability calibration."""

from __future__ import annotations

from typing import Any

from camp_site_rank.campsite_attr_pack.contracts import BatchPackSummary
from camp_site_rank.trip_score_calibrator.contracts import CalibrationBatchReport
from camp_site_rank.trip_score_calibrator.probability_engine import (
    BookingProbabilityEngine,
    fit_temperature_grid,
    normalized_shannon_entropy,
    stable_log_sum_exp,
    stable_softmax,
)


class TripScoreCalibratorService:
    """Exposes calibrated booking intent scoring, temperature fitting, and stability checks."""

    def __init__(self, policy: dict[str, Any] | None = None) -> None:
        cfg = (policy or {}).get("calibration", {})
        self._engine = BookingProbabilityEngine(cfg)

    def score_and_calibrate(
        self,
        pack_summary: BatchPackSummary,
        temperature_override: float | None = None,
    ) -> CalibrationBatchReport:
        """Compute temperature-calibrated booking probabilities and abstention flags for a batch."""
        return self._engine.score_batch(
            pack_summary=pack_summary,
            temperature_override=temperature_override,
        )

    def calibrate_raw_logits(
        self,
        logits: list[float],
        temperature: float | None = None,
    ) -> dict[str, Any]:
        """Run numerically stable Softmax and log-sum-exp directly on arbitrary logits."""
        temp = float(temperature if temperature is not None else self._engine.temperature)
        probs = stable_softmax(logits, temperature=temp)
        scaled = [float(z) / max(1e-4, temp) for z in logits]
        lse = stable_log_sum_exp(scaled)
        entropy = normalized_shannon_entropy(probs)
        return {
            "temperature": temp,
            "probabilities": [round(p, 8) for p in probs],
            "probability_sum": round(sum(probs), 8),
            "log_sum_exp": round(lse, 8),
            "normalized_entropy": round(entropy, 8),
        }

    def recommend_temperature(
        self,
        tier_logits_batch: list[list[float]],
        true_class_indices: list[int],
    ) -> float:
        """Estimate optimal calibration temperature on labeled historical booking outcomes."""
        return fit_temperature_grid(tier_logits_batch, true_class_indices)
