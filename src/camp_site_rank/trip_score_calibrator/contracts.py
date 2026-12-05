"""Public data contracts for booking-intent scoring and temperature-scaled calibration."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class CalibratedSiteScore:
    """Calibrated booking probability and abstention decision for a single campsite."""

    site_id: str
    terrain: str
    raw_logit: float
    scaled_logit: float
    booking_probability: float
    tier_probabilities: dict[str, float]
    normalized_entropy: float
    batch_softmax_share: float
    decision: str
    abstain_reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CalibrationBatchReport:
    """Batch-level booking intent calibration report with ECE and abstention summary."""

    request_id: str
    temperature: float
    abstain_threshold: float
    max_normalized_entropy: float
    scores: tuple[CalibratedSiteScore, ...]
    abstained_site_ids: tuple[str, ...]
    mean_confidence: float
    expected_calibration_error: float
    brier_score: float

    def score_map(self) -> dict[str, CalibratedSiteScore]:
        return {item.site_id: item for item in self.scores}

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "temperature": self.temperature,
            "abstain_threshold": self.abstain_threshold,
            "max_normalized_entropy": self.max_normalized_entropy,
            "scored_count": len(self.scores),
            "abstained_site_ids": list(self.abstained_site_ids),
            "mean_confidence": self.mean_confidence,
            "expected_calibration_error": self.expected_calibration_error,
            "brier_score": self.brier_score,
            "scores": [item.to_dict() for item in self.scores],
        }
