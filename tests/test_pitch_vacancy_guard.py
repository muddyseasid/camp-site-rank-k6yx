"""Unit tests for M5 pitch_vacancy_guard covering  and ."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from camp_site_rank.core.camp_wal_store import CampWalStore, load_policy_config
from camp_site_rank.pitch_vacancy_guard import (
    PitchVacancyGuardService,
    VersionConflictError,
)


class TestPitchVacancyGuard(unittest.TestCase):
    """Tests for SQLite WAL optimistic CAS locking and rule priority arbitration."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="camp_m5_")
        self.policy = load_policy_config()
        self.store = CampWalStore(Path(self._tmp.name) / "state.db")
        self.guard = PitchVacancyGuardService(self.store, self.policy)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _mock_vector(self, site_id: str, **overrides) -> SimpleNamespace:
        defaults = {
            "site_id": site_id,
            "terrain": "valley",
            "total_pitches": 20,
            "vacant_pitches": 5,
            "hourly_rain_mm": (0.2, 0.4),
            "hourly_wind_mps": (3.0, 3.5),
            "hazard_signals": (),
        }
        defaults.update(overrides)
        return SimpleNamespace(**defaults)

    def test_optimistic_cas_rejects_stale_version_update(self) -> None:
        """Concurrent update with stale expected_version must raise VersionConflictError."""
        vec = self._mock_vector("camp-cas-01", vacant_pitches=6)
        snap1 = self.guard.sync_candidates([vec])
        ver1 = snap1.snapshots["camp-cas-01"].version
        self.assertEqual(ver1, 1)

        # First writer succeeds and advances site version to 2
        updated, ed2 = self.guard.update_site_hazard_and_vacancy(
            site_id="camp-cas-01",
            expected_version=ver1,
            vacant_pitches=4,
            alert_level="YELLOW",
            alert_reason="evening_showers",
        )
        self.assertEqual(updated.version, 2)
        self.assertEqual(updated.vacant_pitches, 4)
        self.assertGreater(ed2, snap1.state_edition)

        # Second writer holding stale version 1 must be rejected cleanly
        with self.assertRaises(VersionConflictError) as ctx:
            self.guard.update_site_hazard_and_vacancy(
                site_id="camp-cas-01",
                expected_version=ver1,
                vacant_pitches=2,
                alert_level="CLEAR",
                alert_reason="stale_overwrite_attempt",
            )
        self.assertEqual(ctx.exception.expected_version, 1)
        self.assertEqual(ctx.exception.actual_version, 2)

        # Persisted row remains untouched at version 2
        current = self.guard.get_edition_snapshot().snapshots["camp-cas-01"]
        self.assertEqual(current.vacant_pitches, 4)
        self.assertEqual(current.alert_level, "YELLOW")

    def test_global_edition_increments_monotonically_on_wal_writes(self) -> None:
        """Every committed CAS update increments global WAL state_edition."""
        vec = self._mock_vector("camp-ed-01")
        snap1 = self.guard.sync_candidates([vec])
        _, ed2 = self.guard.update_site_hazard_and_vacancy(
            site_id="camp-ed-01",
            expected_version=1,
            vacant_pitches=3,
            alert_level="CLEAR",
            alert_reason="booking_confirmed",
        )
        _, ed3 = self.guard.update_site_hazard_and_vacancy(
            site_id="camp-ed-01",
            expected_version=2,
            vacant_pitches=2,
            alert_level="ORANGE",
            alert_reason="gust_advisory",
        )
        self.assertLess(snap1.state_edition, ed2)
        self.assertLess(ed2, ed3)

    def test_hard_closure_overrides_vip_promo_boost(self) -> None:
        """HARD_CLOSURE must deterministically suppress PROMO_BOOST and zero promo_delta."""
        vec = self._mock_vector(
            "camp-conflict-01",
            hazard_signals=(
                {"rule_type": "PROMO_BOOST", "source": "vip_ads", "detail": "banner_push", "delta": 0.25},
                {"rule_type": "HARD_CLOSURE", "source": "met_bureau", "detail": "flash_flood_red", "delta": -1.0},
            ),
        )
        snap = self.guard.sync_candidates([vec])
        site = snap.snapshots["camp-conflict-01"]
        self.assertTrue(site.hard_blocked)
        self.assertEqual(site.alert_level, "RED")
        self.assertEqual(site.promo_delta, 0.0)
        self.assertEqual(site.conflict_trace.winning_rule, "HARD_CLOSURE")
        self.assertTrue(site.conflict_trace.had_conflict)
        self.assertTrue(any("PROMO_BOOST" in item for item in site.conflict_trace.suppressed_rules))
        self.assertIn("camp-conflict-01", snap.blocked_site_ids)

    def test_inventory_exhausted_overrides_promo_boost(self) -> None:
        """Zero remaining pitches blocks a site even if a weekend promo rule is active."""
        vec = self._mock_vector(
            "camp-soldout-01",
            vacant_pitches=0,
            hazard_signals=(
                {"rule_type": "PROMO_BOOST", "source": "ops", "detail": "featured_card", "delta": 0.18},
            ),
        )
        snap = self.guard.sync_candidates([vec])
        site = snap.snapshots["camp-soldout-01"]
        self.assertTrue(site.hard_blocked)
        self.assertEqual(site.alert_level, "SOLDOUT")
        self.assertEqual(site.conflict_trace.winning_rule, "INVENTORY_EXHAUSTED")
        self.assertEqual(site.promo_delta, 0.0)

    def test_telemetry_red_rain_auto_triggers_hard_closure(self) -> None:
        """Hourly rainfall >= 30mm/h automatically synthesizes HARD_CLOSURE over promos."""
        vec = self._mock_vector(
            "camp-storm-01",
            hourly_rain_mm=(12.0, 35.5, 20.0),
            hazard_signals=(
                {"rule_type": "PROMO_BOOST", "source": "ops", "detail": "weekend_pick", "delta": 0.12},
            ),
        )
        snap = self.guard.sync_candidates([vec])
        site = snap.snapshots["camp-storm-01"]
        self.assertTrue(site.hard_blocked)
        self.assertEqual(site.alert_level, "RED")
        self.assertEqual(site.conflict_trace.winning_rule, "HARD_CLOSURE")

    def test_negative_vacant_pitches_rejected_with_value_error(self) -> None:
        """Negative vacant_pitches input must fail fast with ValueError."""
        vec = self._mock_vector("camp-neg-01")
        self.guard.sync_candidates([vec])
        with self.assertRaises(ValueError):
            self.guard.update_site_hazard_and_vacancy(
                site_id="camp-neg-01",
                expected_version=1,
                vacant_pitches=-2,
                alert_level="CLEAR",
                alert_reason="invalid_negative",
            )

    def test_unknown_site_update_raises_key_error(self) -> None:
        """Updating an unregistered campsite raises KeyError cleanly."""
        with self.assertRaises(KeyError):
            self.guard.update_site_hazard_and_vacancy(
                site_id="camp-nonexistent",
                expected_version=1,
                vacant_pitches=3,
                alert_level="CLEAR",
                alert_reason="missing",
            )


if __name__ == "__main__":
    unittest.main()
