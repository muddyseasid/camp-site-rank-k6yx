"""Unit tests for M7 camp_decision_journal covering WAL persistence, atomic export, and invariants."""

from __future__ import annotations

import dataclasses
import json
import tempfile
import unittest
from pathlib import Path

from camp_site_rank.camp_decision_journal import CampDecisionJournalService
from camp_site_rank.campsite_attr_pack import CampsiteAttrPackService
from camp_site_rank.core.camp_wal_store import CampWalStore, load_policy_config
from camp_site_rank.pitch_vacancy_guard import PitchVacancyGuardService
from camp_site_rank.rain_hazard_decay import RainHazardDecayService
from camp_site_rank.terrain_diversity_opt import TerrainDiversityOptService
from camp_site_rank.trip_score_calibrator import TripScoreCalibratorService
from camp_site_rank.weekend_exposure_cap import (
    FinalCampsiteSlot,
    FinalExposurePlan,
    TerrainQuotaAllocation,
    WeekendExposureCapService,
)


class TestCampDecisionJournal(unittest.TestCase):
    """Tests for audit ledger WAL recording, atomic JSON export checksums, and invariant checks."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="camp_m7_")
        self.tmp_dir = Path(self._tmp.name)
        self.policy = load_policy_config()
        self.store = CampWalStore(self.tmp_dir / "state.db")
        self.packer = CampsiteAttrPackService(self.policy)
        self.guard = PitchVacancyGuardService(self.store, self.policy)
        self.calibrator = TripScoreCalibratorService(self.policy)
        self.decay = RainHazardDecayService(self.policy)
        self.diversity = TerrainDiversityOptService(self.policy)
        self.exposure = WeekendExposureCapService(self.policy)
        self.journal = CampDecisionJournalService(self.store)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _run_to_exposure(self, candidates: list[dict], target_slots: int = 4):
        pack = self.packer.pack_batch("req-jrn", candidates)
        snap = self.guard.sync_candidates(pack.vectors)
        cal = self.calibrator.score_and_calibrate(pack)
        dec = self.decay.compute_decay_adjustments(pack, snap)
        div = self.diversity.optimize_terrain_ranking(pack, cal, dec, snap)
        plan = self.exposure.allocate_weekend_slots(div, snap, target_slots=target_slots)
        return plan, snap

    def _valid_candidates(self) -> list[dict]:
        return [
            {
                "site_id": "jrn-vl-01",
                "name": "山谷营地一",
                "terrain": "valley",
                "altitude_m": 920.0,
                "has_potable_water": True,
                "has_power_hookup": True,
                "total_pitches": 20,
                "vacant_pitches": 4,
                "hours_to_checkin": 18.0,
                "historic_booking_rate": 0.80,
                "review_score": 4.82,
                "review_count": 210,
                "weekend_impressions": 220,
                "editorial_scenic_raw": 88.0,
                "nearby_drive_affinity_raw": 6.0,
                "amenity_tags": ["power_hookup", "potable_water", "hot_shower"],
                "hourly_rain_mm": [0.0, 0.0, 0.1],
                "hourly_wind_mps": [2.2, 2.5, 2.0],
                "hazard_signals": [],
            },
            {
                "site_id": "jrn-lk-02",
                "name": "湖畔营地二",
                "terrain": "lakeside",
                "altitude_m": 600.0,
                "has_potable_water": True,
                "has_power_hookup": True,
                "total_pitches": 18,
                "vacant_pitches": 3,
                "hours_to_checkin": 16.0,
                "historic_booking_rate": 0.83,
                "review_score": 4.86,
                "review_count": 300,
                "weekend_impressions": 310,
                "editorial_scenic_raw": 90.0,
                "nearby_drive_affinity_raw": 5.2,
                "amenity_tags": ["power_hookup", "potable_water", "lake_kayak"],
                "hourly_rain_mm": [0.0, 0.2, 0.0],
                "hourly_wind_mps": [3.1, 3.3, 2.9],
                "hazard_signals": [],
            },
            {
                "site_id": "jrn-blk-03",
                "name": "红警封园营地三",
                "terrain": "valley",
                "altitude_m": 1100.0,
                "has_potable_water": True,
                "has_power_hookup": True,
                "total_pitches": 16,
                "vacant_pitches": 5,
                "hours_to_checkin": 14.0,
                "historic_booking_rate": 0.90,
                "review_score": 4.91,
                "review_count": 350,
                "weekend_impressions": 150,
                "editorial_scenic_raw": 95.0,
                "nearby_drive_affinity_raw": 7.5,
                "amenity_tags": ["power_hookup", "potable_water"],
                "hourly_rain_mm": [36.0, 42.0],
                "hourly_wind_mps": [21.0, 23.0],
                "hazard_signals": [
                    {"rule_type": "HARD_CLOSURE", "source": "met", "detail": "storm_red", "delta": -1.0}
                ],
            },
        ]

    def test_valid_plan_passes_all_invariants_and_persists_to_wal(self) -> None:
        """All 8 post-ranking invariants pass on a clean plan and persist to SQLite WAL."""
        plan, snap = self._run_to_exposure(self._valid_candidates(), target_slots=2)
        entry = self.journal.record_and_verify(plan, snap)
        self.assertTrue(entry.all_invariants_passed)
        self.assertEqual(len(entry.invariant_checks), 8)
        check_names = {c.name for c in entry.invariant_checks}
        self.assertIn("final_position_window_reconciliation", check_names)
        self.assertIn("jrn-blk-03", entry.blocked_site_ids)
        self.assertNotIn("jrn-blk-03", entry.published_site_ids)

        recent = self.journal.list_recent(limit=5)
        self.assertEqual(len(recent), 1)
        self.assertEqual(recent[0]["journal_id"], entry.journal_id)
        self.assertTrue(recent[0]["invariants_passed"])

    def test_atomic_json_export_written_and_checksum_verified(self) -> None:
        """Atomic JSON export file passes SHA-256 verification and leaves no stray temp files."""
        plan, snap = self._run_to_exposure(self._valid_candidates(), target_slots=2)
        export_dir = self.tmp_dir / "exports"
        entry = self.journal.record_and_verify(plan, snap, export_dir=export_dir)
        self.assertIsNotNone(entry.export_path)
        export_file = Path(entry.export_path)
        self.assertTrue(export_file.is_file())
        self.assertEqual(list(export_dir.glob("*.tmp")), [])

        verification = self.journal.verify_export(export_file)
        self.assertTrue(verification["checksum_valid"])
        self.assertEqual(verification["journal_id"], entry.journal_id)

    def test_tampered_export_file_fails_checksum_verification(self) -> None:
        """Modifying an exported audit JSON file is caught by SHA-256 checksum verification."""
        plan, snap = self._run_to_exposure(self._valid_candidates(), target_slots=2)
        export_dir = self.tmp_dir / "exports_tamper"
        entry = self.journal.record_and_verify(plan, snap, export_dir=export_dir)
        export_file = Path(entry.export_path)
        data = json.loads(export_file.read_text(encoding="utf-8"))
        data["state_edition"] = 99999
        export_file.write_text(json.dumps(data), encoding="utf-8")

        verification = self.journal.verify_export(export_file)
        self.assertFalse(verification["checksum_valid"])

    def test_invariant_catches_leaked_blocked_site(self) -> None:
        """If a hard-blocked campsite is injected into final_slots, invariant verifier flags failure."""
        _, snap = self._run_to_exposure(self._valid_candidates(), target_slots=2)
        leaked_slot = FinalCampsiteSlot(
            final_rank=1,
            site_id="jrn-blk-03",
            name="红警封园营地三",
            terrain="valley",
            state_edition=snap.state_edition,
            vacant_pitches=5,
            weekend_impressions=150,
            exposure_throttle_factor=1.0,
            diversity_adjusted_score=0.9,
            final_exposure_score=0.9,
            booking_probability=0.8,
            net_weather_vacancy_score=-1.0,
            alert_level="RED",
        )
        bad_plan = FinalExposurePlan(
            request_id="req-bad-leak",
            state_edition=snap.state_edition,
            requested_slots=1,
            effective_target_slots=1,
            final_slots=(leaked_slot,),
            terrain_quotas=(TerrainQuotaAllocation("valley", 1.0, 1, 1.0, 1, 0.0),),
            quota_sum_conserved=True,
            exposure_capped_ids=(),
            soft_throttled_ids=(),
            blocked_excluded_ids=(),
            abstained_excluded_ids=(),
        )
        entry = self.journal.record_and_verify(bad_plan, snap)
        self.assertFalse(entry.all_invariants_passed)
        chk_map = {c.name: c.passed for c in entry.invariant_checks}
        self.assertFalse(chk_map["no_hard_blocked_leaked"])

    def test_invariant_catches_edition_drift_and_zero_vacancy(self) -> None:
        """Stale edition or zero-vacancy slot triggers edition_propagation_aligned and vacancy failures."""
        _, snap = self._run_to_exposure(self._valid_candidates(), target_slots=2)
        stale_slot = FinalCampsiteSlot(
            final_rank=1,
            site_id="jrn-vl-01",
            name="山谷营地一",
            terrain="valley",
            state_edition=snap.state_edition - 1,
            vacant_pitches=0,
            weekend_impressions=220,
            exposure_throttle_factor=1.0,
            diversity_adjusted_score=0.8,
            final_exposure_score=0.8,
            booking_probability=0.7,
            net_weather_vacancy_score=0.5,
            alert_level="CLEAR",
        )
        bad_plan = FinalExposurePlan(
            request_id="req-stale-ed",
            state_edition=snap.state_edition,
            requested_slots=1,
            effective_target_slots=1,
            final_slots=(stale_slot,),
            terrain_quotas=(TerrainQuotaAllocation("valley", 1.0, 1, 1.0, 1, 0.0),),
            quota_sum_conserved=True,
            exposure_capped_ids=(),
            soft_throttled_ids=(),
            blocked_excluded_ids=(),
            abstained_excluded_ids=(),
        )
        entry = self.journal.record_and_verify(bad_plan, snap)
        self.assertFalse(entry.all_invariants_passed)
        chk_map = {c.name: c.passed for c in entry.invariant_checks}
        self.assertFalse(chk_map["edition_propagation_aligned"])
        self.assertFalse(chk_map["positive_pitch_vacancy"])

    def test_invariant_catches_quota_sum_mismatch(self) -> None:
        """Mismatch between allocated terrain quota sum and published slots fails conservation check."""
        _, snap = self._run_to_exposure(self._valid_candidates(), target_slots=2)
        slot = FinalCampsiteSlot(
            final_rank=1,
            site_id="jrn-vl-01",
            name="山谷营地一",
            terrain="valley",
            state_edition=snap.state_edition,
            vacant_pitches=4,
            weekend_impressions=220,
            exposure_throttle_factor=1.0,
            diversity_adjusted_score=0.8,
            final_exposure_score=0.8,
            booking_probability=0.7,
            net_weather_vacancy_score=0.5,
            alert_level="CLEAR",
        )
        bad_plan = FinalExposurePlan(
            request_id="req-bad-quota",
            state_edition=snap.state_edition,
            requested_slots=2,
            effective_target_slots=2,
            final_slots=(slot,),
            terrain_quotas=(TerrainQuotaAllocation("valley", 1.0, 2, 2.0, 2, 0.0),),
            quota_sum_conserved=False,
            exposure_capped_ids=(),
            soft_throttled_ids=(),
            blocked_excluded_ids=(),
            abstained_excluded_ids=(),
        )
        entry = self.journal.record_and_verify(bad_plan, snap)
        self.assertFalse(entry.all_invariants_passed)
        chk_map = {c.name: c.passed for c in entry.invariant_checks}
        self.assertFalse(chk_map["terrain_quota_conservation"])
        self.assertFalse(chk_map["per_terrain_quota_match"])

    def test_invariant_catches_final_window_diversity_violation(self) -> None:
        """A tampered final sequence with a 2-terrain 4-slot window fails the reconciliation check."""
        plan, snap = self._run_to_exposure(self._valid_candidates(), target_slots=2)
        # Reuse the real slots as templates; build a 3-terrain page whose second 4-slot window is an
        # alternating valley/woodland pattern covering only 2 distinct terrains (violates 4-slot/3).
        base = plan.final_slots[0]
        terrains = ["valley", "grassland", "valley", "woodland", "valley", "woodland"]
        tampered_slots = tuple(
            dataclasses.replace(
                base,
                final_rank=pos,
                site_id=f"tamper-win-{pos}",
                terrain=terr,
            )
            for pos, terr in enumerate(terrains, start=1)
        )
        tampered_quotas = tuple(
            TerrainQuotaAllocation(
                terrain=terr,
                target_share=1.0 / 3.0,
                available_candidates=count,
                exact_fractional_quota=float(count),
                allocated_slots=count,
                remainder=0.0,
            )
            for terr, count in (("valley", 3), ("woodland", 2), ("grassland", 1))
        )
        bad_plan = dataclasses.replace(
            plan,
            requested_slots=6,
            effective_target_slots=6,
            final_slots=tampered_slots,
            terrain_quotas=tampered_quotas,
            observed_min_window_distinct=2,
            window_diversity_satisfied=False,
        )
        entry = self.journal.record_and_verify(bad_plan, snap)
        self.assertFalse(entry.all_invariants_passed)
        chk_map = {c.name: c for c in entry.invariant_checks}
        self.assertFalse(chk_map["final_position_window_reconciliation"].passed)
        self.assertIn("window_violation", chk_map["final_position_window_reconciliation"].detail)

    def test_invariant_catches_rank_gap_and_metric_misreport(self) -> None:
        """Non-contiguous final ranks and a falsely-reported diversity metric are both caught."""
        plan, snap = self._run_to_exposure(self._valid_candidates(), target_slots=2)
        slot_a, slot_b = list(plan.final_slots)
        tampered_slots = (
            dataclasses.replace(slot_a, final_rank=1),
            dataclasses.replace(slot_b, final_rank=3),
        )
        bad_plan = dataclasses.replace(
            plan,
            final_slots=tampered_slots,
            # Lie about the observed metrics; independent re-measurement must expose the drift.
            observed_max_consecutive=99,
            observed_min_window_distinct=99,
            window_diversity_satisfied=False,
        )
        entry = self.journal.record_and_verify(bad_plan, snap)
        self.assertFalse(entry.all_invariants_passed)
        chk = next(c for c in entry.invariant_checks if c.name == "final_position_window_reconciliation")
        self.assertFalse(chk.passed)
        self.assertIn("ranks=", chk.detail)
        self.assertIn("metric_mismatch", chk.detail)

    def test_recent_journals_ordered_latest_first(self) -> None:
        """Multiple persisted decisions are returned with the newest entry first."""
        plan, snap = self._run_to_exposure(self._valid_candidates(), target_slots=2)
        e1 = self.journal.record_and_verify(plan, snap)
        e2 = self.journal.record_and_verify(plan, snap)
        recent = self.journal.list_recent(limit=10)
        self.assertEqual(len(recent), 2)
        self.assertEqual(recent[0]["journal_id"], e2.journal_id)
        self.assertEqual(recent[1]["journal_id"], e1.journal_id)


if __name__ == "__main__":
    unittest.main()
