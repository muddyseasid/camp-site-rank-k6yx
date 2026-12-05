"""Unit tests for M6 weekend_exposure_cap covering  and impression frequency caps."""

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
from camp_site_rank.weekend_exposure_cap import WeekendExposureCapService


class TestWeekendExposureCap(unittest.TestCase):
    """Tests for Hamilton Largest Remainder quota conservation and exposure caps."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="camp_m6_")
        self.policy = load_policy_config()
        self.store = CampWalStore(Path(self._tmp.name) / "state.db")
        self.packer = CampsiteAttrPackService(self.policy)
        self.guard = PitchVacancyGuardService(self.store, self.policy)
        self.calibrator = TripScoreCalibratorService(self.policy)
        self.decay = RainHazardDecayService(self.policy)
        self.diversity = TerrainDiversityOptService(self.policy)
        self.exposure = WeekendExposureCapService(self.policy)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _candidate(self, site_id: str, terrain: str, impressions: int = 300) -> dict:
        return {
            "site_id": site_id,
            "name": f"营地-{site_id}",
            "terrain": terrain,
            "altitude_m": 850.0,
            "has_potable_water": True,
            "has_power_hookup": True,
            "total_pitches": 24,
            "vacant_pitches": 5,
            "hours_to_checkin": 20.0,
            "historic_booking_rate": 0.78,
            "review_score": 4.80,
            "review_count": 240,
            "weekend_impressions": impressions,
            "editorial_scenic_raw": 86.0,
            "nearby_drive_affinity_raw": 5.5,
            "amenity_tags": ["power_hookup", "potable_water", "hot_shower", "stargazing"],
            "hourly_rain_mm": [0.0, 0.1, 0.0],
            "hourly_wind_mps": [2.5, 2.8, 2.2],
            "hazard_signals": [],
        }

    def test_largest_remainder_conserves_exact_slot_sum_where_naive_round_fails(self) -> None:
        """Exact Hamilton apportionment sums to total_slots even when naive round() drifts."""
        # Classic 3-way equal split of 10 slots: naive round(3.333)=3 -> sum 9 != 10!
        shares = {"valley": 1.0 / 3.0, "lakeside": 1.0 / 3.0, "grassland": 1.0 / 3.0}
        avail = {"valley": 5, "lakeside": 5, "grassland": 5}
        naive_sum = sum(round(10 * shares[k]) for k in shares)
        self.assertEqual(naive_sum, 9)

        sim = self.exposure.simulate_hamilton_quotas(10, shares, avail)
        self.assertTrue(sim["conserved"])
        self.assertEqual(sim["allocated_sum"], 10)
        self.assertEqual(sorted(sim["allocations"].values()), [3, 3, 4])

    def test_capacity_overflow_redistributes_to_remaining_terrains_conserving_total(self) -> None:
        """If coastal only has 1 available candidate, overflow slots shift cleanly to others."""
        shares = {
            "valley": 0.24,
            "lakeside": 0.24,
            "grassland": 0.18,
            "coastal": 0.14,
            "woodland": 0.20,
        }
        avail = {"valley": 5, "lakeside": 5, "grassland": 1, "coastal": 1, "woodland": 5}
        sim = self.exposure.simulate_hamilton_quotas(12, shares, avail)
        self.assertTrue(sim["conserved"])
        self.assertEqual(sim["allocated_sum"], 12)
        self.assertEqual(sim["allocations"]["coastal"], 1)
        self.assertEqual(sim["allocations"]["grassland"], 1)
        for terr, count in sim["allocations"].items():
            self.assertLessEqual(count, avail[terr])

    def test_deterministic_tie_breaking_across_repeated_calls(self) -> None:
        """Identical fractional remainders break deterministically across repeated runs."""
        shares = {"coastal": 0.25, "grassland": 0.25, "lakeside": 0.25, "valley": 0.25}
        avail = {"coastal": 3, "grassland": 3, "lakeside": 3, "valley": 3}
        run1 = self.exposure.simulate_hamilton_quotas(6, shares, avail)["allocations"]
        run2 = self.exposure.simulate_hamilton_quotas(6, shares, avail)["allocations"]
        self.assertEqual(run1, run2)
        self.assertEqual(sum(run1.values()), 6)

    def test_hard_impression_cap_excludes_viral_campsite(self) -> None:
        """A site reaching weekend_site_impression_cap (1200) is excluded into exposure_capped_ids."""
        cands = [
            self._candidate("viral-lk", "lakeside", impressions=1450),
            self._candidate("fresh-lk", "lakeside", impressions=220),
            self._candidate("fresh-vl", "valley", impressions=260),
            self._candidate("fresh-wd", "woodland", impressions=190),
        ]
        pack = self.packer.pack_batch("req-cap", cands)
        snap = self.guard.sync_candidates(pack.vectors)
        cal = self.calibrator.score_and_calibrate(pack)
        dec = self.decay.compute_decay_adjustments(pack, snap)
        div = self.diversity.optimize_terrain_ranking(pack, cal, dec, snap)
        plan = self.exposure.allocate_weekend_slots(div, snap, target_slots=3)

        published_ids = [s.site_id for s in plan.final_slots]
        self.assertNotIn("viral-lk", published_ids)
        self.assertIn("viral-lk", plan.exposure_capped_ids)
        self.assertTrue(plan.quota_sum_conserved)
        self.assertEqual(len(plan.final_slots), 3)

    def test_soft_impression_throttle_reduces_score_smoothly_between_75_and_100_percent(self) -> None:
        """Sites between 900 and 1199 impressions receive throttle multiplier < 1.0 but stay eligible."""
        cands = [
            self._candidate("warm-vl", "valley", impressions=1080),
            self._candidate("cool-vl", "valley", impressions=200),
            self._candidate("cool-lk", "lakeside", impressions=200),
        ]
        pack = self.packer.pack_batch("req-soft", cands)
        snap = self.guard.sync_candidates(pack.vectors)
        cal = self.calibrator.score_and_calibrate(pack)
        dec = self.decay.compute_decay_adjustments(pack, snap)
        div = self.diversity.optimize_terrain_ranking(pack, cal, dec, snap)
        plan = self.exposure.allocate_weekend_slots(div, snap, target_slots=3)

        self.assertIn("warm-vl", plan.soft_throttled_ids)
        warm_slot = next(s for s in plan.final_slots if s.site_id == "warm-vl")
        cool_slot = next(s for s in plan.final_slots if s.site_id == "cool-vl")
        self.assertLess(warm_slot.exposure_throttle_factor, 1.0)
        self.assertEqual(cool_slot.exposure_throttle_factor, 1.0)

    def test_requested_slots_exceeding_eligible_pool_conserves_available_count(self) -> None:
        """Requesting 10 slots when only 2 eligible sites exist allocates exactly 2 without error."""
        cands = [
            self._candidate("only-1", "valley", impressions=100),
            self._candidate("only-2", "coastal", impressions=100),
        ]
        pack = self.packer.pack_batch("req-few", cands)
        snap = self.guard.sync_candidates(pack.vectors)
        cal = self.calibrator.score_and_calibrate(pack)
        dec = self.decay.compute_decay_adjustments(pack, snap)
        div = self.diversity.optimize_terrain_ranking(pack, cal, dec, snap)
        plan = self.exposure.allocate_weekend_slots(div, snap, target_slots=10)

        self.assertEqual(plan.effective_target_slots, 2)
        self.assertEqual(len(plan.final_slots), 2)
        self.assertTrue(plan.quota_sum_conserved)

    def test_zero_target_slots_returns_empty_conserved_plan(self) -> None:
        """Requesting 0 slots returns an empty conserved FinalExposurePlan."""
        cands = [self._candidate("zero-1", "valley", impressions=100)]
        pack = self.packer.pack_batch("req-zero", cands)
        snap = self.guard.sync_candidates(pack.vectors)
        cal = self.calibrator.score_and_calibrate(pack)
        dec = self.decay.compute_decay_adjustments(pack, snap)
        div = self.diversity.optimize_terrain_ranking(pack, cal, dec, snap)
        plan = self.exposure.allocate_weekend_slots(div, snap, target_slots=0)
        self.assertEqual(len(plan.final_slots), 0)
        self.assertTrue(plan.quota_sum_conserved)
        self.assertTrue(plan.window_diversity_satisfied)

    def test_post_cap_final_ordering_re_satisfies_four_slot_three_terrain_window(self) -> None:
        """After the viral lakeside entry is capped, every final 4-slot window covers >= 3 terrains."""
        # Two viral lakeside campsites are removed by the hard impression cap, leaving a
        # valley/woodland-heavy pool where the old adjacent-only interleaver produced
        # valley,woodland,valley,woodland windows with only 2 distinct terrains.
        cands = [
            self._candidate("viral-lk-1", "lakeside", impressions=1450),
            self._candidate("viral-lk-2", "lakeside", impressions=1320),
            self._candidate("fresh-vl-1", "valley", impressions=220),
            self._candidate("fresh-vl-2", "valley", impressions=260),
            self._candidate("fresh-vl-3", "valley", impressions=180),
            self._candidate("fresh-wd-1", "woodland", impressions=190),
            self._candidate("fresh-wd-2", "woodland", impressions=240),
            self._candidate("fresh-cs-1", "coastal", impressions=300),
            self._candidate("fresh-gr-1", "grassland", impressions=210),
            self._candidate("fresh-lk-1", "lakeside", impressions=350),
        ]
        pack = self.packer.pack_batch("req-window", cands)
        snap = self.guard.sync_candidates(pack.vectors)
        cal = self.calibrator.score_and_calibrate(pack)
        dec = self.decay.compute_decay_adjustments(pack, snap)
        div = self.diversity.optimize_terrain_ranking(pack, cal, dec, snap)
        plan = self.exposure.allocate_weekend_slots(div, snap, target_slots=8)

        self.assertEqual(
            sorted(plan.exposure_capped_ids), ["viral-lk-1", "viral-lk-2"]
        )
        self.assertTrue(plan.post_cap_rerank_applied)
        terrains = [slot.terrain for slot in plan.final_slots]
        self.assertEqual(len(terrains), 8)
        # No adjacent duplicate terrains (max_consecutive_same_terrain = 1)
        self.assertTrue(
            all(terrains[i] != terrains[i - 1] for i in range(1, len(terrains)))
        )
        # Every sliding window of 4 covers at least 3 distinct terrains
        for start in range(0, len(terrains) - 3):
            self.assertGreaterEqual(
                len(set(terrains[start : start + 4])),
                3,
                f"window at {start} violates four-slot/three-terrain: {terrains[start:start+4]}",
            )
        self.assertTrue(plan.window_diversity_satisfied)
        self.assertEqual(plan.observed_min_window_distinct, 3)
        self.assertLessEqual(plan.observed_max_consecutive, 1)

        # Per-terrain published counts still reconcile exactly with Hamilton quotas
        actual: dict[str, int] = {}
        for terr in terrains:
            actual[terr] = actual.get(terr, 0) + 1
        for quota in plan.terrain_quotas:
            self.assertEqual(actual.get(quota.terrain, 0), quota.allocated_slots)
        self.assertTrue(plan.quota_sum_conserved)

    def test_post_cap_rerank_preserves_score_ordering_within_feasible_choices(self) -> None:
        """Window-aware assembly keeps the highest post-cap score candidate when feasible."""
        cands = [
            self._candidate("cap-lk", "lakeside", impressions=1500),
            self._candidate("a-vl", "valley", impressions=120),
            self._candidate("b-wd", "woodland", impressions=140),
            self._candidate("c-gr", "grassland", impressions=160),
            self._candidate("d-cs", "coastal", impressions=180),
        ]
        pack = self.packer.pack_batch("req-score-order", cands)
        snap = self.guard.sync_candidates(pack.vectors)
        cal = self.calibrator.score_and_calibrate(pack)
        dec = self.decay.compute_decay_adjustments(pack, snap)
        div = self.diversity.optimize_terrain_ranking(pack, cal, dec, snap)
        plan = self.exposure.allocate_weekend_slots(div, snap, target_slots=4)

        self.assertIn("cap-lk", plan.exposure_capped_ids)
        self.assertEqual(len(plan.final_slots), 4)
        # Four distinct terrains means every feasible ordering trivially satisfies the window;
        # the top-scoring eligible site must still occupy rank 1.
        top_eligible = max(
            (s for s in plan.final_slots),
            key=lambda s: (s.final_exposure_score, -s.final_rank),
        )
        self.assertEqual(plan.final_slots[0].site_id, top_eligible.site_id)
        self.assertEqual(
            [slot.final_rank for slot in plan.final_slots], [1, 2, 3, 4]
        )

    def test_single_terrain_pool_reports_feasibility_bounded_satisfaction(self) -> None:
        """A one-terrain page cannot diversify; satisfaction is evaluated against feasibility floor."""
        cands = [
            self._candidate("mono-vl-1", "valley", impressions=100),
            self._candidate("mono-vl-2", "valley", impressions=110),
            self._candidate("mono-vl-3", "valley", impressions=120),
        ]
        pack = self.packer.pack_batch("req-mono", cands)
        snap = self.guard.sync_candidates(pack.vectors)
        cal = self.calibrator.score_and_calibrate(pack)
        dec = self.decay.compute_decay_adjustments(pack, snap)
        div = self.diversity.optimize_terrain_ranking(pack, cal, dec, snap)
        plan = self.exposure.allocate_weekend_slots(div, snap, target_slots=3)
        self.assertEqual(len(plan.final_slots), 3)
        # Only one terrain exists in the pool: feasibility floor collapses to 1, no false failure
        self.assertTrue(plan.window_diversity_satisfied)


if __name__ == "__main__":
    unittest.main()
