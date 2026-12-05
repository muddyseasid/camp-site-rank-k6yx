"""Numerically stable Softmax, temperature scaling, and low-confidence abstention engine."""

from __future__ import annotations

import math
from typing import Any

from camp_site_rank.campsite_attr_pack.contracts import BatchPackSummary, PackedCampsiteVector
from camp_site_rank.trip_score_calibrator.contracts import (
    CalibratedSiteScore,
    CalibrationBatchReport,
)

DEFAULT_FEATURE_WEIGHTS: dict[str, float] = {
    "altitude_comfort": 0.55,
    "water_power_score": 0.95,
    "amenity_density": 0.72,
    "vacancy_ratio": 0.88,
    "historic_booking_rate": 1.15,
    "forecast_dryness": 0.85,
    "review_trust": 0.68,
}


def stable_log_sum_exp(logits: list[float]) -> float:
    """Compute log(sum(exp(z_i))) without overflow or underflow using max-shift."""
    if not logits:
        return float("-inf")
    clean = [float(z) for z in logits if math.isfinite(float(z))]
    if not clean:
        return 0.0
    max_z = max(clean)
    shifted_sum = sum(math.exp(z - max_z) for z in clean)
    return max_z + math.log(shifted_sum)


def stable_softmax(logits: list[float], temperature: float = 1.0) -> list[float]:
    """Compute numerically stable temperature-scaled Softmax probabilities."""
    if not logits:
        return []
    safe_temp = max(1e-4, float(temperature))
    scaled = [
        (float(z) / safe_temp) if math.isfinite(float(z)) else -1e6
        for z in logits
    ]
    max_val = max(scaled)
    exps = [math.exp(max(-700.0, z - max_val)) for z in scaled]
    denom = sum(exps)
    if denom <= 0.0 or not math.isfinite(denom):
        uniform = 1.0 / float(len(logits))
        return [uniform] * len(logits)
    return [val / denom for val in exps]


def normalized_shannon_entropy(probs: list[float]) -> float:
    """Compute Shannon entropy normalized to [0, 1] by log(K)."""
    k = len(probs)
    if k <= 1:
        return 0.0
    entropy = 0.0
    for prob in probs:
        if prob > 1e-12:
            entropy -= prob * math.log(prob)
    return max(0.0, min(1.0, entropy / math.log(float(k))))


def compute_ece_and_brier(
    predicted_probs: list[float],
    target_rates: list[float],
    num_bins: int = 5,
) -> tuple[float, float]:
    """Compute Expected Calibration Error (ECE) and Brier score across probability bins."""
    if not predicted_probs or len(predicted_probs) != len(target_rates):
        return 0.0, 0.0
    n = len(predicted_probs)
    brier = sum((p - y) ** 2 for p, y in zip(predicted_probs, target_rates)) / float(n)
    bins: list[list[tuple[float, float]]] = [[] for _ in range(max(1, num_bins))]
    for prob, target in zip(predicted_probs, target_rates):
        idx = min(num_bins - 1, max(0, int(prob * num_bins)))
        bins[idx].append((prob, target))
    ece = 0.0
    for bucket in bins:
        if not bucket:
            continue
        avg_conf = sum(p for p, _ in bucket) / float(len(bucket))
        avg_acc = sum(y for _, y in bucket) / float(len(bucket))
        ece += (len(bucket) / float(n)) * abs(avg_conf - avg_acc)
    return round(ece, 6), round(brier, 6)


def fit_temperature_grid(
    tier_logits_batch: list[list[float]],
    true_class_indices: list[int],
    candidates: tuple[float, ...] = (0.6, 0.85, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0),
) -> float:
    """Select the temperature minimizing negative log-likelihood over a calibration split."""
    if not tier_logits_batch or len(tier_logits_batch) != len(true_class_indices):
        return 1.0
    best_temp = 1.0
    best_nll = float("inf")
    for temp in candidates:
        nll = 0.0
        for logits, label_idx in zip(tier_logits_batch, true_class_indices):
            probs = stable_softmax(logits, temperature=temp)
            safe_idx = max(0, min(len(probs) - 1, label_idx))
            nll -= math.log(max(1e-12, probs[safe_idx]))
        avg_nll = nll / float(len(tier_logits_batch))
        if avg_nll < best_nll:
            best_nll = avg_nll
            best_temp = temp
    return best_temp


class BookingProbabilityEngine:
    """Computes campsite booking-intent logits, temperature calibration, and abstention decisions."""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        cfg = config or {}
        self._temperature = max(0.05, float(cfg.get("temperature", 1.65)))
        self._abstain_threshold = float(cfg.get("abstain_prob_threshold", 0.28))
        self._max_entropy = float(cfg.get("max_normalized_entropy", 0.92))
        self._bias = float(cfg.get("bias", -0.35))
        raw_weights = cfg.get("feature_weights")
        if isinstance(raw_weights, dict) and raw_weights:
            self._weights = {str(k): float(v) for k, v in raw_weights.items()}
        else:
            self._weights = dict(DEFAULT_FEATURE_WEIGHTS)

    @property
    def temperature(self) -> float:
        return self._temperature

    def _compute_site_tier_logits(self, vec: PackedCampsiteVector) -> tuple[float, list[float]]:
        """Derive raw booking logit and 3-class [high, medium, low] intent logits."""
        linear_score = self._bias
        for feat_name, weight in self._weights.items():
            linear_score += weight * float(vec.features.get(feat_name, 0.0))

        # Penalize heavily sanitized / sparse candidates in confidence margin
        sanitization_drag = 0.14 * min(5, len(vec.sanitization_flags))
        raw_logit = linear_score - sanitization_drag

        # Construct 3-class intent logits centered around calibrated decision boundaries
        high_logit = 1.45 * (raw_logit - 2.35)
        medium_logit = 0.35 * (raw_logit - 1.90)
        low_logit = -1.30 * (raw_logit - 2.15)
        return raw_logit, [high_logit, medium_logit, low_logit]

    def score_batch(
        self,
        pack_summary: BatchPackSummary,
        temperature_override: float | None = None,
    ) -> CalibrationBatchReport:
        """Score, calibrate, and apply abstention gating to a packed campsite batch."""
        temp = max(0.05, float(temperature_override if temperature_override is not None else self._temperature))
        if pack_summary.empty_batch or not pack_summary.vectors:
            return CalibrationBatchReport(
                request_id=pack_summary.request_id,
                temperature=temp,
                abstain_threshold=self._abstain_threshold,
                max_normalized_entropy=self._max_entropy,
                scores=(),
                abstained_site_ids=(),
                mean_confidence=0.0,
                expected_calibration_error=0.0,
                brier_score=0.0,
            )

        raw_logits: list[float] = []
        tier_logits_list: list[list[float]] = []
        for vec in pack_summary.vectors:
            r_logit, t_logits = self._compute_site_tier_logits(vec)
            raw_logits.append(r_logit)
            tier_logits_list.append(t_logits)

        # Numerically stable batch-wide Softmax share across candidates
        batch_shares = stable_softmax(raw_logits, temperature=temp)

        calibrated_items: list[CalibratedSiteScore] = []
        abstained_ids: list[str] = []
        predicted_probs: list[float] = []
        target_rates: list[float] = []

        for vec, r_logit, t_logits, b_share in zip(
            pack_summary.vectors, raw_logits, tier_logits_list, batch_shares
        ):
            # Temperature-scaled 3-class probabilities
            tier_probs = stable_softmax(t_logits, temperature=temp)
            high_p, med_p, low_p = tier_probs[0], tier_probs[1], tier_probs[2]
            booking_prob = max(0.0, min(1.0, high_p + 0.45 * med_p))
            norm_entropy = normalized_shannon_entropy(tier_probs)

            reasons: list[str] = []
            if booking_prob < self._abstain_threshold:
                reasons.append(f"low_calibrated_prob:{booking_prob:.4f}<{self._abstain_threshold:.2f}")
            if norm_entropy > self._max_entropy:
                reasons.append(f"high_entropy:{norm_entropy:.4f}>{self._max_entropy:.2f}")
            if low_p > 0.62:
                reasons.append(f"dominant_low_intent:{low_p:.4f}")

            if reasons:
                decision = "ABSTAIN"
                abstain_reason = ";".join(reasons)
                abstained_ids.append(vec.site_id)
            else:
                decision = "ACCEPT"
                abstain_reason = ""

            predicted_probs.append(booking_prob)
            target_rates.append(float(vec.features.get("historic_booking_rate", 0.5)))

            calibrated_items.append(
                CalibratedSiteScore(
                    site_id=vec.site_id,
                    terrain=vec.terrain,
                    raw_logit=round(r_logit, 6),
                    scaled_logit=round(r_logit / temp, 6),
                    booking_probability=round(booking_prob, 6),
                    tier_probabilities={
                        "high_intent": round(high_p, 6),
                        "medium_intent": round(med_p, 6),
                        "low_intent": round(low_p, 6),
                    },
                    normalized_entropy=round(norm_entropy, 6),
                    batch_softmax_share=round(b_share, 6),
                    decision=decision,
                    abstain_reason=abstain_reason,
                )
            )

        mean_conf = sum(predicted_probs) / float(len(predicted_probs))
        ece, brier = compute_ece_and_brier(predicted_probs, target_rates)

        return CalibrationBatchReport(
            request_id=pack_summary.request_id,
            temperature=round(temp, 4),
            abstain_threshold=self._abstain_threshold,
            max_normalized_entropy=self._max_entropy,
            scores=tuple(calibrated_items),
            abstained_site_ids=tuple(abstained_ids),
            mean_confidence=round(mean_conf, 6),
            expected_calibration_error=ece,
            brier_score=brier,
        )
