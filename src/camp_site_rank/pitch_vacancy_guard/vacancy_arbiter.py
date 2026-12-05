"""Multi-rule priority conflict hard arbiter and WAL CAS state transition engine."""

from __future__ import annotations

import json
from typing import Any

from camp_site_rank.core.camp_wal_store import CampWalStore, PitchStateRow
from camp_site_rank.pitch_vacancy_guard.contracts import (
    HazardRuleSignal,
    PitchHazardSnapshot,
    RuleConflictTrace,
    VersionConflictError,
)

DEFAULT_PRIORITY_RANK: dict[str, int] = {
    "HARD_CLOSURE": 100,
    "HAZARD_RESTRICT": 80,
    "INVENTORY_EXHAUSTED": 70,
    "SOFT_ADVISORY": 30,
    "PROMO_BOOST": 10,
}

BLOCKING_RULE_TYPES = frozenset({"HARD_CLOSURE", "HAZARD_RESTRICT", "INVENTORY_EXHAUSTED"})

ALERT_BY_RULE: dict[str, str] = {
    "HARD_CLOSURE": "RED",
    "HAZARD_RESTRICT": "ORANGE",
    "INVENTORY_EXHAUSTED": "SOLDOUT",
    "SOFT_ADVISORY": "YELLOW",
    "PROMO_BOOST": "CLEAR",
}


class VacancyRuleArbiter:
    """Enforces deterministic priority conflict resolution and CAS WAL updates."""

    def __init__(self, store: CampWalStore, config: dict[str, Any] | None = None) -> None:
        cfg = config or {}
        self._store = store
        self._red_rain_mm = float(cfg.get("red_alert_rain_mm", 30.0))
        self._red_wind_mps = float(cfg.get("red_alert_wind_mps", 20.0))
        order = cfg.get("priority_order")
        if isinstance(order, list) and order:
            base = 100
            self._priority_rank = {}
            for idx, name in enumerate(order):
                self._priority_rank[str(name).strip().upper()] = max(1, base - idx * 15)
        else:
            self._priority_rank = dict(DEFAULT_PRIORITY_RANK)

    def _rule_priority(self, rule_type: str) -> int:
        return self._priority_rank.get(rule_type.upper(), 20)

    def arbitrate_rules(
        self,
        site_id: str,
        vacant_pitches: int,
        incoming_rules: list[HazardRuleSignal],
        peak_rain_mm: float = 0.0,
        peak_wind_mps: float = 0.0,
        persisted_alert_level: str = "CLEAR",
        persisted_alert_reason: str = "normal",
    ) -> tuple[str, str, bool, float, tuple[HazardRuleSignal, ...], RuleConflictTrace]:
        """Arbitrate conflicting operational/weather rules with strict safety precedence."""
        assembled: list[HazardRuleSignal] = list(incoming_rules)

        if peak_rain_mm >= self._red_rain_mm or peak_wind_mps >= self._red_wind_mps:
            assembled.append(
                HazardRuleSignal(
                    rule_type="HARD_CLOSURE",
                    source="telemetry_guard",
                    detail=f"peak_rain={peak_rain_mm:.1f}mm_wind={peak_wind_mps:.1f}mps",
                    delta=-1.0,
                )
            )

        if persisted_alert_level.upper() == "RED":
            assembled.append(
                HazardRuleSignal(
                    rule_type="HARD_CLOSURE",
                    source="wal_hazard_state",
                    detail=persisted_alert_reason or "persisted_red_alert",
                    delta=-1.0,
                )
            )
        elif persisted_alert_level.upper() == "ORANGE":
            assembled.append(
                HazardRuleSignal(
                    rule_type="HAZARD_RESTRICT",
                    source="wal_hazard_state",
                    detail=persisted_alert_reason or "persisted_orange_alert",
                    delta=-0.65,
                )
            )
        elif persisted_alert_level.upper() == "YELLOW":
            assembled.append(
                HazardRuleSignal(
                    rule_type="SOFT_ADVISORY",
                    source="wal_hazard_state",
                    detail=persisted_alert_reason or "persisted_yellow_advisory",
                    delta=-0.06,
                )
            )

        if vacant_pitches <= 0:
            assembled.append(
                HazardRuleSignal(
                    rule_type="INVENTORY_EXHAUSTED",
                    source="vacancy_check",
                    detail="zero_vacant_pitches",
                    delta=-1.0,
                )
            )

        # Deduplicate identical (rule_type, source, detail) tuples deterministically
        deduped_map: dict[tuple[str, str, str], HazardRuleSignal] = {}
        for sig in assembled:
            key = (sig.rule_type, sig.source, sig.detail)
            if key not in deduped_map:
                deduped_map[key] = sig
        deduped = sorted(
            deduped_map.values(),
            key=lambda s: (-self._rule_priority(s.rule_type), s.rule_type, s.source, s.detail),
        )

        if not deduped:
            trace = RuleConflictTrace(
                site_id=site_id,
                winning_rule="NONE",
                suppressed_rules=(),
                hard_blocked=False,
                effective_alert_level="CLEAR",
                reason="clear_conditions",
                had_conflict=False,
            )
            return "CLEAR", "clear_conditions", False, 0.0, (), trace

        winner = deduped[0]
        hard_blocked = winner.rule_type in BLOCKING_RULE_TYPES
        effective_alert = ALERT_BY_RULE.get(winner.rule_type, "YELLOW")

        distinct_types = {s.rule_type for s in deduped}
        has_blocking = any(rt in BLOCKING_RULE_TYPES for rt in distinct_types)
        has_positive = "PROMO_BOOST" in distinct_types
        had_conflict = (has_blocking and has_positive) or len(distinct_types) > 1

        suppressed: list[str] = []
        promo_delta = 0.0
        for sig in deduped[1:]:
            if hard_blocked:
                suppressed.append(f"{sig.rule_type}:{sig.source}:{sig.detail}")
            elif sig.rule_type == "PROMO_BOOST":
                promo_delta += max(-0.2, min(0.25, sig.delta))
            elif sig.rule_type == "SOFT_ADVISORY":
                promo_delta += max(-0.25, min(0.0, sig.delta))
                suppressed.append(f"{sig.rule_type}:{sig.source}:{sig.detail}")

        if not hard_blocked:
            if winner.rule_type == "PROMO_BOOST":
                promo_delta += max(-0.2, min(0.25, winner.delta))
            elif winner.rule_type == "SOFT_ADVISORY":
                promo_delta += max(-0.25, min(0.0, winner.delta))
        else:
            # Strict hard exclusion zeroes out any promotion boost
            promo_delta = 0.0

        trace = RuleConflictTrace(
            site_id=site_id,
            winning_rule=winner.rule_type,
            suppressed_rules=tuple(suppressed),
            hard_blocked=hard_blocked,
            effective_alert_level=effective_alert,
            reason=winner.detail,
            had_conflict=had_conflict,
        )
        return (
            effective_alert,
            winner.detail,
            hard_blocked,
            round(promo_delta, 6),
            tuple(deduped),
            trace,
        )

    def build_snapshot_from_row(
        self,
        row: PitchStateRow,
        extra_rules: list[HazardRuleSignal] | None = None,
        peak_rain_mm: float = 0.0,
        peak_wind_mps: float = 0.0,
    ) -> PitchHazardSnapshot:
        """Reconcile a persisted WAL state row with live telemetry rules."""
        stored_rules: list[HazardRuleSignal] = []
        try:
            parsed = json.loads(row.active_rules_json)
            if isinstance(parsed, list):
                stored_rules = [HazardRuleSignal.from_mapping(x) for x in parsed if isinstance(x, dict)]
        except json.JSONDecodeError:
            stored_rules = []

        merged_rules = stored_rules + (extra_rules or [])
        alert_lvl, alert_reason, hard_blocked, promo_delta, final_rules, trace = self.arbitrate_rules(
            site_id=row.site_id,
            vacant_pitches=row.vacant_pitches,
            incoming_rules=merged_rules,
            peak_rain_mm=peak_rain_mm,
            peak_wind_mps=peak_wind_mps,
            persisted_alert_level=row.alert_level,
            persisted_alert_reason=row.alert_reason,
        )
        return PitchHazardSnapshot(
            site_id=row.site_id,
            terrain=row.terrain,
            total_pitches=row.total_pitches,
            vacant_pitches=row.vacant_pitches,
            alert_level=alert_lvl,
            alert_reason=alert_reason,
            hard_blocked=hard_blocked,
            promo_delta=promo_delta,
            version=row.version,
            active_rules=final_rules,
            conflict_trace=trace,
        )

    def apply_optimistic_update(
        self,
        site_id: str,
        expected_version: int,
        vacant_pitches: int,
        alert_level: str,
        alert_reason: str,
        rules: list[HazardRuleSignal],
    ) -> tuple[PitchHazardSnapshot, int]:
        """Atomically update site vacancy & hazard level using CAS optimistic lock."""
        if vacant_pitches < 0:
            raise ValueError(f"vacant_pitches must be non-negative, got {vacant_pitches}")
        existing = self._store.get_site_state(site_id)
        if existing is None:
            raise KeyError(f"Unknown campsite in WAL store: {site_id}")

        clamped_vacant = min(vacant_pitches, existing.total_pitches)
        eff_alert, eff_reason, _, _, arbitrated_rules, _ = self.arbitrate_rules(
            site_id=site_id,
            vacant_pitches=clamped_vacant,
            incoming_rules=rules,
            persisted_alert_level=alert_level,
            persisted_alert_reason=alert_reason,
        )
        rules_json = json.dumps([r.to_dict() for r in arbitrated_rules], ensure_ascii=False)
        ok, updated_row, edition = self._store.compare_and_swap_state(
            site_id=site_id,
            expected_version=expected_version,
            vacant_pitches=clamped_vacant,
            alert_level=eff_alert,
            alert_reason=eff_reason,
            active_rules_json=rules_json,
        )
        if not ok or updated_row is None:
            actual_ver = updated_row.version if updated_row is not None else None
            raise VersionConflictError(
                site_id=site_id,
                expected_version=expected_version,
                actual_version=actual_ver,
            )
        snapshot = self.build_snapshot_from_row(updated_row)
        return snapshot, edition
