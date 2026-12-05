"""Unit tests for M4 terrain_diversity_opt covering  and sliding-window diversity."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from camp_site_rank.campsite_attr_pack import CampsiteAttrPackService
from camp_site_rank.core.camp_wal_store import CampWalStore, load_policy_config
from camp_site_rank.pitch_vacancy_guard import PitchVacancyGuardService
from camp_site_rank.rain_hazard_decay import RainHazardDecayService
from camp_site_rank.terrain_diversity_opt import TerrainDiversityOptService
from camp_site_rank.trip_score_calibrator import TripScoreCalibratorService


class TestTerrainDiversityOpt(unittest.TestCase):
    """Tests for heterogeneous channel calibration and sliding-window terrain diversity."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="camp_m4_")
        self.policy = load_policy_config()
        self.store = CampWalStore(Path(self._tmp.name) / "state.db")
        self.packer = CampsiteAttrPackService(self.policy)
        self.guard = PitchVacancyGuardService(self.store, self.policy)
        self.calibrator = TripScoreCalibratorService(self.policy)
        self.decay = RainHazardDecayService(self.policy)
        self.diversity = TerrainDiversityOptService(self.policy)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _make_site(
        self,
        site_id: str,
        terrain: str,
        editorial: float,
        booking_rate: float,
        drive: float,
        vacant: int = 4,
    ) -> dict:
        return {
            "site_id": site_id,
            "name": f"营地-{site_id}",
            "terrain": terrain,
            "altitude_m": 880.0,
            "has_potable_water": True,
            "has_power_hookup": True,
            "total_pitches": 20,
            "vacant_pitches": vacant,
            "hours_to_checkin": 18.0,
            "historic_booking_rate": booking_rate,
            "review_score": 4.82,
            "review_count": 260,
            "weekend_impressions": 300,
            "editorial_scenic_raw": editorial,
            "nearby_drive_affinity_raw": drive,
            "amenity_tags": ["power_hookup", "potable_water", "hot_shower", "fire_pit", "stargazing"],
            "hourly_rain_mm": [0.0, 0.0, 0.2, 0.0],
            "hourly_wind_mps": [2.5, 2.8, 2.6, 2.2],
            "hazard_signals": [],
        }

    def test_calibrated_fusion_prevents_large_scale_channel_domination(self) -> None:
        """ anti-naive counterexample: editorial (0-100) must not drown booking_prob (0-1)."""
        # Site A has elite booking probability & weather, slightly lower editorial score (85 vs 95)
        # Site B has poor booking probability & weather, slightly higher editorial score (95 vs 85)
        raw_channels = {
            "booking_calibrated": [0.92, 0.30],
            "editorial_scenic": [85.0, 95.0],
            "nearby_drive_affinity": [7.5, -2.0],
            "weather_vacancy_net": [0.85, 0.20],
        }
        weights = {
            "booking_calibrated": 0.42,
            "editorial_scenic": 0.24,
            "nearby_drive_affinity": 0.18,
            "weather_vacancy_net": 0.16,
        }
        diag = self.diversity.compare_scale_calibration(raw_channels, weights)
        # Naive uncalibrated sum lets editorial_scenic (0.24 * 95 vs 0.24 * 85 = +2.4) flip winner to Site B
        self.assertGreater(diag["naive_scores"][1], diag["naive_scores"][0])
        # Scale-calibrated fusion restores Site A as clear winner per actual 0.42+0.18+0.16 weights
        self.assertGreater(diag["calibrated_scores"][0], diag["calibrated_scores"][1])

    def test_constant_channel_standardizes_without_zero_division(self) -> None:
        """A constant recall channel (std=0) collapses cleanly to neutral 0.5."""
        raw_channels = {
            "booking_calibrated": [0.80, 0.60],
            "editorial_scenic": [80.0, 80.0],
        }
        weights = {"booking_calibrated": 0.6, "editorial_scenic": 0.4}
        diag = self.diversity.compare_scale_calibration(raw_channels, weights)
        self.assertGreater(diag["calibrated_scores"][0], diag["calibrated_scores"][1])
        self.assertEqual(diag["channel_stats"][1]["raw_std"], 0.0)

    def test_sliding_window_prevents_consecutive_valley_clustering(self) -> None:
        """Four top-scoring valley sites must be interleaved with lakeside/grassland/woodland."""
        candidates = [
            self._make_site("vl-1", "valley", 96.0, 0.91, 8.0),
            self._make_site("vl-2", "valley", 95.0, 0.90, 7.8),
            self._make_site("vl-3", "valley", 94.0, 0.89, 7.6),
            self._make_site("lk-1", "lakeside", 88.0, 0.80, 6.2),
            self._make_site("gr-1", "grassland", 86.0, 0.78, 5.8),
            self._make_site("wd-1", "woodland", 85.0, 0.77, 5.5),
            self._make_site("cs-1", "coastal", 84.0, 0.76, 5.2),
        ]
        pack = self.packer.pack_batch("req-div", candidates)
        snap = self.guard.sync_candidates(pack.vectors)
        cal = self.calibrator.score_and_calibrate(pack)
        dec = self.decay.compute_decay_adjustments(pack, snap)
        rep = self.diversity.optimize_terrain_ranking(pack, cal, dec, snap)

        self.assertTrue(rep.window_diversity_satisfied)
        self.assertEqual(rep.observed_max_consecutive, 1)
        self.assertGreaterEqual(rep.observed_min_window_distinct, 3)

    def test_blocked_and_abstained_sites_excluded_from_diversity_ranking(self) -> None:
        """Sites blocked by M5 WAL or abstained by M2 never enter M4 ranked_candidates."""
        candidates = [
            self._make_site("ok-1", "valley", 88.0, 0.80, 6.0, vacant=4),
            self._make_site("soldout-2", "lakeside", 95.0, 0.90, 8.0, vacant=0),
            {
                **self._make_site("weak-3", "grassland", 40.0, 0.05, -6.0, vacant=3),
                "has_potable_water": False,
                "has_power_hookup": False,
                "review_score": 2.3,
                "review_count": 3,
                "amenity_tags": [],
                "hourly_rain_mm": [20.0, 22.0],
            },
        ]
        pack = self.packer.pack_batch("req-excl", candidates)
        snap = self.guard.sync_candidates(pack.vectors)
        cal = self.calibrator.score_and_calibrate(pack)
        dec = self.decay.compute_decay_adjustments(pack, snap)
        rep = self.diversity.optimize_terrain_ranking(pack, cal, dec, snap)

        ranked_ids = [c.site_id for c in rep.ranked_candidates]
        self.assertEqual(ranked_ids, ["ok-1"])
        self.assertIn("soldout-2", rep.blocked_excluded_ids)
        self.assertIn("weak-3", rep.abstained_excluded_ids)

    def test_sequence_diversity_inspector_measures_runs_and_windows(self) -> None:
        """Inspector accurately reports max consecutive length and minimum window distinct count."""
        stats = self.diversity.inspect_sequence_diversity(
            ["valley", "valley", "lakeside", "grassland", "woodland"],
            window_size=4,
        )
        self.assertEqual(stats["max_consecutive_same_terrain"], 2)
        self.assertEqual(stats["min_distinct_per_window"], 3)

    def test_single_terrain_pool_degrades_gracefully_without_dropping_sites(self) -> None:
        """When all eligible candidates share one terrain, M4 still outputs all of them."""
        candidates = [
            self._make_site("wd-a", "woodland", 90.0, 0.82, 6.0),
            self._make_site("wd-b", "woodland", 85.0, 0.78, 5.0),
        ]
        pack = self.packer.pack_batch("req-single-t", candidates)
        snap = self.guard.sync_candidates(pack.vectors)
        cal = self.calibrator.score_and_calibrate(pack)
        dec = self.decay.compute_decay_adjustments(pack, snap)
        rep = self.diversity.optimize_terrain_ranking(pack, cal, dec, snap)
        self.assertEqual(len(rep.ranked_candidates), 2)
        self.assertTrue(rep.window_diversity_satisfied)

    def test_empty_candidates_return_empty_diversity_report(self) -> None:
        """Empty candidate lists produce an empty satisfied DiversityRerankReport."""
        pack = self.packer.pack_batch("req-empty-m4", [])
        snap = self.guard.get_edition_snapshot()
        cal = self.calibrator.score_and_calibrate(pack)
        dec = self.decay.compute_decay_adjustments(pack, snap)
        rep = self.diversity.optimize_terrain_ranking(pack, cal, dec, snap)
        self.assertEqual(len(rep.ranked_candidates), 0)
        self.assertTrue(rep.window_diversity_satisfied)


if __name__ == "__main__":
    unittest.main()
