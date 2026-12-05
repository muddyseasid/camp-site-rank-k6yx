"""Service facade for M5 SQLite WAL pitch vacancy guard and hazard arbitration."""

from __future__ import annotations

import json
from typing import Any

from camp_site_rank.core.camp_wal_store import CampWalStore
from camp_site_rank.pitch_vacancy_guard.contracts import (
    HazardRuleSignal,
    InventoryEditionSnapshot,
    PitchHazardSnapshot,
)
from camp_site_rank.pitch_vacancy_guard.vacancy_arbiter import VacancyRuleArbiter


class PitchVacancyGuardService:
    """Maintains versioned WAL inventory/weather states and emits edition snapshots downstream."""

    def __init__(self, store: CampWalStore, policy: dict[str, Any] | None = None) -> None:
        cfg = (policy or {}).get("hazard_rules", {})
        self._store = store
        self._arbiter = VacancyRuleArbiter(store=store, config=cfg)

    def sync_candidates(self, packed_vectors: tuple[Any, ...] | list[Any]) -> InventoryEditionSnapshot:
        """Ensure every candidate exists in WAL and build an edition-stamped hazard snapshot."""
        snapshots: dict[str, PitchHazardSnapshot] = {}
        blocked: list[str] = []
        conflict_count = 0

        for vec in packed_vectors:
            site_id = str(getattr(vec, "site_id"))
            terrain = str(getattr(vec, "terrain", "valley"))
            total_pitches = int(getattr(vec, "total_pitches", 0))
            vacant_pitches = int(getattr(vec, "vacant_pitches", 0))
            raw_signals = getattr(vec, "hazard_signals", ()) or ()
            incoming_rules = [
                HazardRuleSignal.from_mapping(sig) for sig in raw_signals if isinstance(sig, dict)
            ]
            hourly_rain = getattr(vec, "hourly_rain_mm", ()) or ()
            hourly_wind = getattr(vec, "hourly_wind_mps", ()) or ()
            peak_rain = max(hourly_rain) if hourly_rain else 0.0
            peak_wind = max(hourly_wind) if hourly_wind else 0.0

            init_alert, init_reason, _, _, arbitrated, _ = self._arbiter.arbitrate_rules(
                site_id=site_id,
                vacant_pitches=vacant_pitches,
                incoming_rules=incoming_rules,
                peak_rain_mm=peak_rain,
                peak_wind_mps=peak_wind,
            )
            rules_json = json.dumps([r.to_dict() for r in arbitrated], ensure_ascii=False)
            row, _ = self._store.upsert_initial_state(
                site_id=site_id,
                terrain=terrain,
                total_pitches=total_pitches,
                vacant_pitches=vacant_pitches,
                alert_level=init_alert,
                alert_reason=init_reason,
                active_rules_json=rules_json,
            )
            snap = self._arbiter.build_snapshot_from_row(
                row=row,
                extra_rules=incoming_rules,
                peak_rain_mm=peak_rain,
                peak_wind_mps=peak_wind,
            )
            snapshots[site_id] = snap
            if snap.hard_blocked:
                blocked.append(site_id)
            if snap.conflict_trace.had_conflict:
                conflict_count += 1

        edition = self._store.current_edition()
        return InventoryEditionSnapshot(
            state_edition=edition,
            snapshots=snapshots,
            blocked_site_ids=tuple(sorted(blocked)),
            conflict_count=conflict_count,
        )

    def update_site_hazard_and_vacancy(
        self,
        site_id: str,
        expected_version: int,
        vacant_pitches: int,
        alert_level: str,
        alert_reason: str,
        raw_rules: list[dict[str, Any]] | None = None,
    ) -> tuple[PitchHazardSnapshot, int]:
        """Apply an optimistic-locked inventory & hazard update, incrementing global WAL edition."""
        rules = [HazardRuleSignal.from_mapping(r) for r in (raw_rules or []) if isinstance(r, dict)]
        return self._arbiter.apply_optimistic_update(
            site_id=site_id,
            expected_version=expected_version,
            vacant_pitches=vacant_pitches,
            alert_level=alert_level,
            alert_reason=alert_reason,
            rules=rules,
        )

    def get_edition_snapshot(self) -> InventoryEditionSnapshot:
        """Read the current global WAL snapshot across all tracked campsites."""
        rows = self._store.list_site_states()
        snapshots: dict[str, PitchHazardSnapshot] = {}
        blocked: list[str] = []
        conflict_count = 0
        for row in rows:
            snap = self._arbiter.build_snapshot_from_row(row=row)
            snapshots[row.site_id] = snap
            if snap.hard_blocked:
                blocked.append(row.site_id)
            if snap.conflict_trace.had_conflict:
                conflict_count += 1
        return InventoryEditionSnapshot(
            state_edition=self._store.current_edition(),
            snapshots=snapshots,
            blocked_site_ids=tuple(sorted(blocked)),
            conflict_count=conflict_count,
        )
