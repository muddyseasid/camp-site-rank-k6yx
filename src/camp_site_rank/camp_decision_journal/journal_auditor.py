"""Invariant verifier, SQLite WAL journal writer, and atomic JSON snapshot auditor."""

from __future__ import annotations

import hashlib
import json
import uuid
from pathlib import Path
from typing import Any

from camp_site_rank.camp_decision_journal.contracts import (
    DecisionAuditEntry,
    InvariantCheckResult,
)
from camp_site_rank.core.camp_wal_store import (
    CampWalStore,
    JournalRecordRow,
    atomic_write_json,
    utc_now_iso,
)
from camp_site_rank.pitch_vacancy_guard.contracts import InventoryEditionSnapshot
from camp_site_rank.terrain_diversity_opt import measure_window_diversity
from camp_site_rank.weekend_exposure_cap.contracts import FinalExposurePlan


def compute_canonical_digest(payload: dict[str, Any]) -> str:
    """Compute a deterministic SHA-256 hex digest over canonical JSON serialization."""
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class CampDecisionAuditor:
    """Verifies final ranking invariants, persists WAL journals, and writes atomic JSON exports."""

    def __init__(self, store: CampWalStore) -> None:
        self._store = store

    def evaluate_invariants(
        self,
        exposure_plan: FinalExposurePlan,
        edition_snapshot: InventoryEditionSnapshot,
    ) -> list[InvariantCheckResult]:
        """Run all safety, conservation, uniqueness, and edition-propagation checks."""
        published_ids = [slot.site_id for slot in exposure_plan.final_slots]
        published_set = set(published_ids)
        checks: list[InvariantCheckResult] = []

        # 1. No hard-blocked sites from M5 WAL edition may appear in final output
        leaked_blocked = sorted(
            sid for sid in published_ids
            if sid in edition_snapshot.blocked_site_ids
            or (sid in edition_snapshot.snapshots and edition_snapshot.snapshots[sid].hard_blocked)
        )
        checks.append(
            InvariantCheckResult(
                name="no_hard_blocked_leaked",
                passed=len(leaked_blocked) == 0,
                detail="ok" if not leaked_blocked else f"leaked_blocked={leaked_blocked}",
            )
        )

        # 2. Every published site must have > 0 vacant pitches
        zero_vacant = [slot.site_id for slot in exposure_plan.final_slots if slot.vacant_pitches <= 0]
        checks.append(
            InvariantCheckResult(
                name="positive_pitch_vacancy",
                passed=len(zero_vacant) == 0,
                detail="ok" if not zero_vacant else f"zero_vacant={zero_vacant}",
            )
        )

        # 3. Published site IDs must be strictly unique
        unique_ok = len(published_set) == len(published_ids)
        checks.append(
            InvariantCheckResult(
                name="unique_published_sites",
                passed=unique_ok,
                detail=f"unique={len(published_set)}/{len(published_ids)}",
            )
        )

        # 4. Exact Hamilton quota sum conservation
        quota_sum = sum(q.allocated_slots for q in exposure_plan.terrain_quotas)
        conserved = (
            exposure_plan.quota_sum_conserved
            and quota_sum == exposure_plan.effective_target_slots
            and len(exposure_plan.final_slots) == exposure_plan.effective_target_slots
        )
        checks.append(
            InvariantCheckResult(
                name="terrain_quota_conservation",
                passed=conserved,
                detail=(
                    f"quota_sum={quota_sum},published={len(exposure_plan.final_slots)},"
                    f"target={exposure_plan.effective_target_slots}"
                ),
            )
        )

        # 5. State edition alignment across WAL snapshot, exposure plan, and every published slot
        mismatched_editions = [
            slot.site_id
            for slot in exposure_plan.final_slots
            if slot.state_edition != edition_snapshot.state_edition
        ]
        edition_ok = (
            exposure_plan.state_edition == edition_snapshot.state_edition
            and len(mismatched_editions) == 0
        )
        checks.append(
            InvariantCheckResult(
                name="edition_propagation_aligned",
                passed=edition_ok,
                detail=f"edition={edition_snapshot.state_edition},mismatched={mismatched_editions}",
            )
        )

        # 6. Neither abstained nor exposure-capped sites may appear in published results
        leaked_abstained = sorted(published_set & set(exposure_plan.abstained_excluded_ids))
        leaked_capped = sorted(published_set & set(exposure_plan.exposure_capped_ids))
        checks.append(
            InvariantCheckResult(
                name="abstain_and_cap_enforced",
                passed=(len(leaked_abstained) == 0 and len(leaked_capped) == 0),
                detail=(
                    "ok"
                    if not (leaked_abstained or leaked_capped)
                    else f"abstained={leaked_abstained},capped={leaked_capped}"
                ),
            )
        )

        # 7. Per-terrain published counts match allocated terrain quotas exactly
        actual_by_terrain: dict[str, int] = {}
        for slot in exposure_plan.final_slots:
            actual_by_terrain[slot.terrain] = actual_by_terrain.get(slot.terrain, 0) + 1
        quota_mismatches: list[str] = []
        for q in exposure_plan.terrain_quotas:
            obs = actual_by_terrain.get(q.terrain, 0)
            if obs != q.allocated_slots:
                quota_mismatches.append(f"{q.terrain}:{obs}!={q.allocated_slots}")
        checks.append(
            InvariantCheckResult(
                name="per_terrain_quota_match",
                passed=len(quota_mismatches) == 0,
                detail="ok" if not quota_mismatches else ",".join(quota_mismatches),
            )
        )

        # 8. Final-position reconciliation: contiguous ranks, re-measured sliding-window diversity
        #    over the actual published sequence, and agreement with the plan's reported metrics.
        expected_ranks = list(range(1, len(exposure_plan.final_slots) + 1))
        actual_ranks = [slot.final_rank for slot in exposure_plan.final_slots]
        rank_contiguous = actual_ranks == expected_ranks

        final_terrains = [slot.terrain for slot in exposure_plan.final_slots]
        window_size = max(1, int(exposure_plan.window_size))
        obs_max_consec, obs_min_distinct = measure_window_diversity(final_terrains, window_size)
        total_distinct = len(set(final_terrains))
        configured_min = int(exposure_plan.min_distinct_per_window)
        max_consecutive_cap = int(exposure_plan.max_consecutive_same_terrain)

        # Re-evaluate each completed window exactly as M4/M6 feasibility does. Non-terminal windows
        # use M4's remaining-pool-union-prefix reachability floor; the terminal window has no future
        # slots left, so it must meet the configured distinct floor bounded only by page-level variety.
        eff_window = min(window_size, len(final_terrains))
        page_distinct = len(set(final_terrains))
        floor_violations: list[str] = []
        if final_terrains:
            for start in range(0, len(final_terrains) - eff_window + 1):
                window = final_terrains[start : start + eff_window]
                is_terminal = start + eff_window == len(final_terrains)
                if is_terminal:
                    required = min(configured_min, page_distinct, eff_window)
                else:
                    prefix = final_terrains[start : start + eff_window - 1]
                    future_slots = final_terrains[start + eff_window :]
                    reachable = set(prefix) | set(future_slots)
                    required = min(configured_min, len(reachable), eff_window)
                if len(set(window)) < required:
                    floor_violations.append(f"{start + 1}:{window}")
        consecutive_ok = (
            not final_terrains
            or obs_max_consec <= max_consecutive_cap
            or total_distinct <= 1
        )
        recomputed_satisfied = consecutive_ok and not floor_violations
        metrics_reconciled = (
            obs_max_consec == exposure_plan.observed_max_consecutive
            and obs_min_distinct == exposure_plan.observed_min_window_distinct
            and recomputed_satisfied == exposure_plan.window_diversity_satisfied
        )
        reconciliation_failures: list[str] = []
        if not rank_contiguous:
            reconciliation_failures.append(f"ranks={actual_ranks}")
        if not recomputed_satisfied:
            reconciliation_failures.append(
                "window_violation:"
                f"max_consec={obs_max_consec},"
                f"min_distinct={obs_min_distinct},"
                f"bad_windows={floor_violations or 'consecutive_cap'}"
            )
        if not metrics_reconciled:
            reconciliation_failures.append(
                "metric_mismatch:"
                f"recomputed=({obs_max_consec},{obs_min_distinct},{recomputed_satisfied})"
                f"/reported=({exposure_plan.observed_max_consecutive},"
                f"{exposure_plan.observed_min_window_distinct},"
                f"{exposure_plan.window_diversity_satisfied})"
            )
        checks.append(
            InvariantCheckResult(
                name="final_position_window_reconciliation",
                passed=(rank_contiguous and recomputed_satisfied and metrics_reconciled),
                detail=(
                    "ok"
                    if not reconciliation_failures
                    else "|".join(reconciliation_failures)
                ),
            )
        )

        return checks

    def record_decision(
        self,
        exposure_plan: FinalExposurePlan,
        edition_snapshot: InventoryEditionSnapshot,
        export_dir: str | Path | None = None,
    ) -> DecisionAuditEntry:
        """Verify invariants, persist audit record to SQLite WAL, and optionally export atomic JSON."""
        checks = self.evaluate_invariants(exposure_plan, edition_snapshot)
        all_passed = all(chk.passed for chk in checks)
        created_at = utc_now_iso()
        journal_id = f"jrn-{exposure_plan.state_edition:04d}-{uuid.uuid4().hex[:10]}"

        terrain_dist: dict[str, int] = {}
        for slot in exposure_plan.final_slots:
            terrain_dist[slot.terrain] = terrain_dist.get(slot.terrain, 0) + 1

        body_for_hash = {
            "journal_id": journal_id,
            "request_id": exposure_plan.request_id,
            "state_edition": exposure_plan.state_edition,
            "created_at": created_at,
            "final_slots": [slot.to_dict() for slot in exposure_plan.final_slots],
            "terrain_quotas": [q.to_dict() for q in exposure_plan.terrain_quotas],
            "blocked_site_ids": list(exposure_plan.blocked_excluded_ids),
            "abstained_site_ids": list(exposure_plan.abstained_excluded_ids),
            "exposure_capped_site_ids": list(exposure_plan.exposure_capped_ids),
            "final_window_diversity": {
                "window_size": exposure_plan.window_size,
                "min_distinct_per_window": exposure_plan.min_distinct_per_window,
                "max_consecutive_same_terrain": exposure_plan.max_consecutive_same_terrain,
                "observed_max_consecutive": exposure_plan.observed_max_consecutive,
                "observed_min_window_distinct": exposure_plan.observed_min_window_distinct,
                "window_diversity_satisfied": exposure_plan.window_diversity_satisfied,
                "post_cap_rerank_applied": exposure_plan.post_cap_rerank_applied,
            },
            "invariant_checks": [chk.to_dict() for chk in checks],
        }
        digest = compute_canonical_digest(body_for_hash)
        full_export_doc = dict(body_for_hash)
        full_export_doc["all_invariants_passed"] = all_passed
        full_export_doc["checksum_sha256"] = digest

        export_path_str: str | None = None
        if export_dir is not None:
            safe_req = "".join(
                ch if ch.isalnum() or ch in {"-", "_"} else "_"
                for ch in exposure_plan.request_id
            )[:48]
            out_file = Path(export_dir) / f"{safe_req}_{journal_id}.json"
            written = atomic_write_json(out_file, full_export_doc)
            export_path_str = str(written)

        row = JournalRecordRow(
            journal_id=journal_id,
            request_id=exposure_plan.request_id,
            state_edition=exposure_plan.state_edition,
            selected_count=len(exposure_plan.final_slots),
            blocked_count=len(exposure_plan.blocked_excluded_ids),
            abstained_count=len(exposure_plan.abstained_excluded_ids),
            invariants_passed=all_passed,
            payload_json=json.dumps(full_export_doc, ensure_ascii=False, sort_keys=True),
            created_at=created_at,
        )
        self._store.write_journal_record(row)

        return DecisionAuditEntry(
            journal_id=journal_id,
            request_id=exposure_plan.request_id,
            state_edition=exposure_plan.state_edition,
            created_at=created_at,
            published_site_ids=tuple(slot.site_id for slot in exposure_plan.final_slots),
            blocked_site_ids=exposure_plan.blocked_excluded_ids,
            abstained_site_ids=exposure_plan.abstained_excluded_ids,
            exposure_capped_site_ids=exposure_plan.exposure_capped_ids,
            terrain_distribution=dict(sorted(terrain_dist.items())),
            invariant_checks=tuple(checks),
            all_invariants_passed=all_passed,
            checksum_sha256=digest,
            export_path=export_path_str,
        )

    def verify_exported_file(self, file_path: str | Path) -> dict[str, Any]:
        """Read an exported audit JSON file and verify its SHA-256 content checksum."""
        path = Path(file_path)
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        recorded_digest = str(data.get("checksum_sha256") or "")
        body = {
            key: val
            for key, val in data.items()
            if key not in {"checksum_sha256", "all_invariants_passed"}
        }
        recomputed = compute_canonical_digest(body)
        return {
            "path": str(path),
            "journal_id": data.get("journal_id"),
            "state_edition": data.get("state_edition"),
            "checksum_valid": (recorded_digest == recomputed and bool(recorded_digest)),
            "recorded_checksum": recorded_digest,
            "recomputed_checksum": recomputed,
        }
