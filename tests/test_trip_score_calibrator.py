"""Unit tests for M2 trip_score_calibrator covering  and ."""

from __future__ import annotations

import math
import unittest

from camp_site_rank.campsite_attr_pack import CampsiteAttrPackService
from camp_site_rank.core.camp_wal_store import load_policy_config
from camp_site_rank.trip_score_calibrator import TripScoreCalibratorService


class TestTripScoreCalibrator(unittest.TestCase):
    """Tests for numerical Softmax stability and temperature-scaled abstention."""

    def setUp(self) -> None:
        self.policy = load_policy_config()
        self.packer = CampsiteAttrPackService(self.policy)
        self.calibrator = TripScoreCalibratorService(self.policy)

    def _strong_site(self) -> dict:
        return {
            "site_id": "camp-strong-01",
            "name": "高预订意愿营地",
            "terrain": "lakeside",
            "altitude_m": 820.0,
            "has_potable_water": True,
            "has_power_hookup": True,
            "total_pitches": 25,
            "vacant_pitches": 12,
            "hours_to_checkin": 20.0,
            "historic_booking_rate": 0.90,
            "review_score": 4.92,
            "review_count": 420,
            "weekend_impressions": 300,
            "editorial_scenic_raw": 93.0,
            "nearby_drive_affinity_raw": 7.0,
            "amenity_tags": ["power_hookup", "potable_water", "hot_shower", "lake_kayak", "stargazing", "cell_signal"],
            "hourly_rain_mm": [0.0, 0.0, 0.0, 0.0],
            "hourly_wind_mps": [2.0, 2.2, 2.1, 1.9],
            "hazard_signals": [],
        }

    def _weak_uncertain_site(self) -> dict:
        return {
            "site_id": "camp-weak-02",
            "name": "低置信高风险营地",
            "terrain": "grassland",
            "altitude_m": 3400.0,
            "has_potable_water": False,
            "has_power_hookup": False,
            "total_pitches": 10,
            "vacant_pitches": 1,
            "hours_to_checkin": 40.0,
            "historic_booking_rate": 0.05,
            "review_score": 2.4,
            "review_count": 4,
            "weekend_impressions": 20,
            "editorial_scenic_raw": 38.0,
            "nearby_drive_affinity_raw": -8.0,
            "amenity_tags": [],
            "hourly_rain_mm": [22.0, 24.0, 19.0],
            "hourly_wind_mps": [17.0, 18.0, 16.0],
            "hazard_signals": [],
        }

    def test_extreme_positive_and_negative_logits_stay_finite(self) -> None:
        """Softmax and log-sum-exp must not overflow or produce NaN on +/-1500 logits."""
        result = self.calibrator.calibrate_raw_logits([1500.0, 1499.0, -1500.0], temperature=1.0)
        probs = result["probabilities"]
        self.assertTrue(all(math.isfinite(p) for p in probs))
        self.assertAlmostEqual(result["probability_sum"], 1.0, places=6)
        self.assertTrue(math.isfinite(result["log_sum_exp"]))
        self.assertGreater(probs[0], probs[1])
        self.assertAlmostEqual(probs[2], 0.0, places=6)

    def test_shift_invariance_of_stable_softmax(self) -> None:
        """Adding a constant offset +900 to every logit must not alter Softmax probabilities."""
        base = self.calibrator.calibrate_raw_logits([1.5, 0.2, -0.8], temperature=1.5)
        shifted = self.calibrator.calibrate_raw_logits([901.5, 900.2, 899.2], temperature=1.5)
        for p1, p2 in zip(base["probabilities"], shifted["probabilities"]):
            self.assertAlmostEqual(p1, p2, places=7)

    def test_temperature_scaling_softens_overconfident_probabilities(self) -> None:
        """Increasing temperature T > 1 strictly lowers peak overconfidence and raises entropy."""
        sharp = self.calibrator.calibrate_raw_logits([4.0, 0.5, -1.0], temperature=0.8)
        calibrated = self.calibrator.calibrate_raw_logits([4.0, 0.5, -1.0], temperature=2.4)
        self.assertGreater(max(sharp["probabilities"]), max(calibrated["probabilities"]))
        self.assertLess(sharp["normalized_entropy"], calibrated["normalized_entropy"])

    def test_weak_candidate_routed_to_abstain(self) -> None:
        """Low-confidence candidates must be explicitly marked ABSTAIN with reason."""
        pack = self.packer.pack_batch("req-abstain", [self._strong_site(), self._weak_uncertain_site()])
        report = self.calibrator.score_and_calibrate(pack)
        score_map = report.score_map()

        self.assertEqual(score_map["camp-strong-01"].decision, "ACCEPT")
        self.assertEqual(score_map["camp-weak-02"].decision, "ABSTAIN")
        self.assertIn("camp-weak-02", report.abstained_site_ids)
        self.assertNotEqual(score_map["camp-weak-02"].abstain_reason, "")

    def test_temperature_grid_fitter_prefers_higher_temp_for_overconfident_logits(self) -> None:
        """Grid temperature estimator selects T > 1.0 when raw logits are overconfident."""
        # Deliberately overconfident logits with occasional label flips
        logits_batch = [
            [6.0, 0.0, -3.0],
            [5.5, 0.2, -2.5],
            [5.0, 0.1, -2.0],
            [5.8, 0.3, -2.8],
        ]
        labels = [0, 1, 0, 1]
        recommended = self.calibrator.recommend_temperature(logits_batch, labels)
        self.assertGreater(recommended, 1.0)

    def test_empty_pack_summary_returns_zero_calibration_report(self) -> None:
        """Empty candidate batches produce valid zeroed calibration metrics without exceptions."""
        empty_pack = self.packer.pack_batch("req-empty-cal", [])
        report = self.calibrator.score_and_calibrate(empty_pack)
        self.assertEqual(len(report.scores), 0)
        self.assertEqual(report.mean_confidence, 0.0)
        self.assertEqual(report.expected_calibration_error, 0.0)

    def test_batch_softmax_shares_sum_to_one(self) -> None:
        """Batch-level competitive Softmax shares across candidates sum strictly to 1.0."""
        pack = self.packer.pack_batch("req-sum", [self._strong_site(), self._weak_uncertain_site()])
        report = self.calibrator.score_and_calibrate(pack)
        share_sum = sum(item.batch_softmax_share for item in report.scores)
        self.assertAlmostEqual(share_sum, 1.0, places=5)
        self.assertGreaterEqual(report.expected_calibration_error, 0.0)
        self.assertGreaterEqual(report.brier_score, 0.0)


if __name__ == "__main__":
    unittest.main()
