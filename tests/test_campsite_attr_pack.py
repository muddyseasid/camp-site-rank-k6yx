"""Unit tests for M1 campsite_attr_pack covering  and ."""

from __future__ import annotations

import math
import unittest

from camp_site_rank.campsite_attr_pack import CampsiteAttrPackService
from camp_site_rank.core.camp_wal_store import load_policy_config


class TestCampsiteAttrPack(unittest.TestCase):
    """Tests for mixed-length batch invariance and empty/degraded input safety."""

    def setUp(self) -> None:
        self.policy = load_policy_config()
        self.service = CampsiteAttrPackService(self.policy)

    def _sample_short_site(self) -> dict:
        return {
            "site_id": "camp-short-01",
            "name": "短序列溪谷营地",
            "terrain": "valley",
            "altitude_m": 1050.0,
            "has_potable_water": True,
            "has_power_hookup": True,
            "total_pitches": 20,
            "vacant_pitches": 4,
            "hours_to_checkin": 18.0,
            "historic_booking_rate": 0.76,
            "review_score": 4.8,
            "review_count": 210,
            "weekend_impressions": 300,
            "editorial_scenic_raw": 85.0,
            "nearby_drive_affinity_raw": 5.5,
            "amenity_tags": ["power_hookup", "potable_water"],
            "hourly_rain_mm": [0.5, 1.0],
            "hourly_wind_mps": [3.0, 4.0],
            "hazard_signals": [],
        }

    def _sample_long_site(self) -> dict:
        return {
            "site_id": "camp-long-02",
            "name": "长序列湖畔营地",
            "terrain": "lakeside",
            "altitude_m": 620.0,
            "has_potable_water": True,
            "has_power_hookup": False,
            "total_pitches": 35,
            "vacant_pitches": 8,
            "hours_to_checkin": 24.0,
            "historic_booking_rate": 0.68,
            "review_score": 4.65,
            "review_count": 180,
            "weekend_impressions": 410,
            "editorial_scenic_raw": 82.0,
            "nearby_drive_affinity_raw": 4.2,
            "amenity_tags": [
                "potable_water",
                "hot_shower",
                "rv_pad",
                "stargazing",
                "pet_friendly",
                "fire_pit",
                "cell_signal",
                "lake_kayak",
            ],
            "hourly_rain_mm": [0.0, 0.2, 0.4, 0.8, 1.2, 0.6, 0.1, 0.0, 0.0, 0.0, 0.3, 0.2],
            "hourly_wind_mps": [2.0, 2.5, 3.0, 3.2, 4.1, 3.8, 3.0, 2.4, 2.0, 1.8, 2.2, 2.1],
            "hazard_signals": [],
        }

    def test_single_vs_mixed_length_batch_invariance(self) -> None:
        """Padding a short site inside a mixed-length batch must not shift its features."""
        short_site = self._sample_short_site()
        long_site = self._sample_long_site()

        single_vec = self.service.pack_single("req-single", short_site)
        self.assertIsNotNone(single_vec)
        batch_summary = self.service.pack_batch("req-mixed", [short_site, long_site])

        self.assertEqual(batch_summary.batch_max_tag_len, 8)
        self.assertEqual(batch_summary.batch_max_forecast_len, 12)
        batch_short = batch_summary.vectors[0]

        for feat_name, s_val in single_vec.features.items():
            self.assertAlmostEqual(
                s_val,
                batch_short.features[feat_name],
                places=9,
                msg=f"Padding contamination detected on {feat_name}",
            )
        self.assertAlmostEqual(single_vec.feature_l2_norm, batch_short.feature_l2_norm, places=9)

    def test_verify_invariance_helper_reports_zero_drift(self) -> None:
        """Service invariance checker must confirm zero drift across variable lengths."""
        short_site = self._sample_short_site()
        long_site = self._sample_long_site()
        diag = self.service.verify_single_vs_batch_invariance("req-diag", [short_site, long_site])
        self.assertTrue(diag["invariant"])
        self.assertLessEqual(diag["max_abs_diff"], 1e-9)
        self.assertEqual(diag["mismatches"], [])

    def test_empty_candidate_batch_returns_safe_contract(self) -> None:
        """Empty candidate input must return structured empty BatchPackSummary."""
        summary = self.service.pack_batch("req-empty", [])
        self.assertTrue(summary.empty_batch)
        self.assertEqual(len(summary.vectors), 0)
        self.assertEqual(summary.batch_max_tag_len, 0)
        self.assertEqual(summary.batch_max_forecast_len, 0)
        self.assertIn("empty_candidate_batch", summary.warnings)

    def test_all_masked_zero_length_sequences_and_zero_pitches(self) -> None:
        """Zero tags, zero forecast horizon, and zero pitches produce finite features."""
        sparse_site = {
            "site_id": "camp-sparse-01",
            "terrain": "unknown_desert",
            "altitude_m": None,
            "has_potable_water": False,
            "has_power_hookup": False,
            "total_pitches": 0,
            "vacant_pitches": 0,
            "amenity_tags": [],
            "hourly_rain_mm": [],
            "hourly_wind_mps": [],
        }
        vec = self.service.pack_single("req-sparse", sparse_site)
        self.assertIsNotNone(vec)
        self.assertEqual(vec.terrain, "valley")
        self.assertEqual(vec.valid_tag_count, 0)
        self.assertEqual(vec.valid_forecast_steps, 0)
        self.assertEqual(vec.features["vacancy_ratio"], 0.0)
        for val in vec.features.values():
            self.assertTrue(math.isfinite(val))
        self.assertIn("empty_amenity_tags", vec.sanitization_flags)
        self.assertIn("empty_forecast_series", vec.sanitization_flags)

    def test_nonfinite_strings_and_negative_telemetry_sanitized(self) -> None:
        """NaN, Inf, and negative altitude/rain values are safely sanitized without crash."""
        dirty = {
            "site_id": "camp-dirty-01",
            "terrain": "coastal",
            "altitude_m": -120.0,
            "has_potable_water": True,
            "has_power_hookup": True,
            "total_pitches": 10,
            "vacant_pitches": 25,
            "historic_booking_rate": "NaN",
            "hourly_rain_mm": ["inf", -5.0, "bad_text", 2.0],
            "hourly_wind_mps": [None, "nan", 5.0],
            "amenity_tags": ["power_hookup", "power_hookup", "mystery_perk"],
        }
        vec = self.service.pack_single("req-dirty", dirty)
        self.assertIsNotNone(vec)
        self.assertEqual(vec.altitude_m, 0.0)
        self.assertEqual(vec.vacant_pitches, 10)
        self.assertEqual(vec.valid_tag_count, 1)
        self.assertTrue(all(math.isfinite(x) for x in vec.hourly_rain_mm))
        self.assertTrue(all(math.isfinite(x) for x in vec.hourly_wind_mps))
        self.assertTrue(any("nonfinite" in flag for flag in vec.sanitization_flags))

    def test_altitude_comfort_peaks_around_mid_elevation(self) -> None:
        """Mid-elevation valley sites score higher altitude comfort than extreme alpine altitude."""
        mid = self._sample_short_site()
        mid["altitude_m"] = 1000.0
        alpine = self._sample_short_site()
        alpine["site_id"] = "camp-alpine"
        alpine["altitude_m"] = 3600.0
        summary = self.service.pack_batch("req-alt", [mid, alpine])
        self.assertGreater(
            summary.vectors[0].features["altitude_comfort"],
            summary.vectors[1].features["altitude_comfort"],
        )

    def test_review_bayesian_smoothing_prevents_tiny_sample_saturation(self) -> None:
        """A site with 5.0 rating from 1 review must not outscore a 4.85 site with 400 reviews."""
        tiny = self._sample_short_site()
        tiny["site_id"] = "camp-tiny-rev"
        tiny["review_score"] = 5.0
        tiny["review_count"] = 1
        proven = self._sample_short_site()
        proven["site_id"] = "camp-proven-rev"
        proven["review_score"] = 4.85
        proven["review_count"] = 400
        summary = self.service.pack_batch("req-rev", [tiny, proven])
        self.assertGreater(
            summary.vectors[1].features["review_trust"],
            summary.vectors[0].features["review_trust"],
        )


if __name__ == "__main__":
    unittest.main()
