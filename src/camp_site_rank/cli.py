"""CLI entrypoint and end-to-end runtime pipeline for weekend campsite search ranking."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

from camp_site_rank.camp_decision_journal import CampDecisionJournalService
from camp_site_rank.campsite_attr_pack import CampsiteAttrPackService
from camp_site_rank.core.camp_wal_store import CampWalStore, load_policy_config
from camp_site_rank.pitch_vacancy_guard import (
    PitchVacancyGuardService,
    VersionConflictError,
)
from camp_site_rank.rain_hazard_decay import RainHazardDecayService
from camp_site_rank.terrain_diversity_opt import TerrainDiversityOptService
from camp_site_rank.trip_score_calibrator import TripScoreCalibratorService
from camp_site_rank.weekend_exposure_cap import WeekendExposureCapService


def default_sample_path(filename: str) -> Path:
    """Resolve a JSON fixture path inside sample_data/ relative to package root."""
    return Path(__file__).resolve().parents[2] / "sample_data" / filename


class CampsiteRankingRuntime:
    """Coordinates M1..M7 services across a shared policy and SQLite WAL state store."""

    def __init__(
        self,
        db_path: str | Path,
        policy_path: str | Path | None = None,
        export_dir: str | Path | None = None,
    ) -> None:
        self.policy = load_policy_config(policy_path)
        self.store = CampWalStore(db_path)
        self.export_dir = Path(export_dir) if export_dir is not None else None
        self.attr_pack = CampsiteAttrPackService(self.policy)
        self.calibrator = TripScoreCalibratorService(self.policy)
        self.rain_decay = RainHazardDecayService(self.policy)
        self.diversity_opt = TerrainDiversityOptService(self.policy)
        self.vacancy_guard = PitchVacancyGuardService(self.store, self.policy)
        self.exposure_cap = WeekendExposureCapService(self.policy)
        self.journal = CampDecisionJournalService(self.store)

    def run_ranking_pipeline(
        self,
        request_payload: dict[str, Any],
        target_slots_override: int | None = None,
        temperature_override: float | None = None,
        write_export: bool = False,
    ) -> dict[str, Any]:
        """Execute M1 -> M5 -> M2 -> M3 -> M4 -> M6 -> M7 with WAL edition propagation."""
        request_id = str(request_payload.get("request_id") or "req-weekend-ad-hoc")
        raw_candidates = request_payload.get("candidates")
        if not isinstance(raw_candidates, list):
            raw_candidates = []

        target_slots = target_slots_override
        if target_slots is None and request_payload.get("target_slots") is not None:
            target_slots = int(request_payload["target_slots"])

        # M1: Pack variable-length attributes with padding-mask invariance & empty safety
        pack_summary = self.attr_pack.pack_batch(request_id=request_id, raw_candidates=raw_candidates)
        invariance_diag = self.attr_pack.verify_single_vs_batch_invariance(
            request_id=request_id,
            raw_candidates=[item for item in raw_candidates if isinstance(item, dict)],
        )

        # M5: Sync & arbitrate SQLite WAL inventory/weather rules and obtain authoritative edition
        edition_snapshot = self.vacancy_guard.sync_candidates(pack_summary.vectors)

        # M2: Compute booking-intent logits, numerically stable Softmax, temperature calibration & abstention
        calibration_report = self.calibrator.score_and_calibrate(
            pack_summary=pack_summary,
            temperature_override=temperature_override,
        )

        # M3: Propagate WAL edition into rainfall/wind time decay and near-term vacancy urgency curves
        decay_report = self.rain_decay.compute_decay_adjustments(
            pack_summary=pack_summary,
            edition_snapshot=edition_snapshot,
        )

        # M4: Standardize multi-channel recall scales and run sliding-window terrain diversity rerank
        diversity_report = self.diversity_opt.optimize_terrain_ranking(
            pack_summary=pack_summary,
            calibration_report=calibration_report,
            decay_report=decay_report,
            edition_snapshot=edition_snapshot,
        )

        # M6: Apply weekend exposure frequency cap and Largest Remainder exact terrain slot conservation
        exposure_plan = self.exposure_cap.allocate_weekend_slots(
            diversity_report=diversity_report,
            edition_snapshot=edition_snapshot,
            target_slots=target_slots,
        )

        # M7: Verify post-ranking invariants, record WAL decision journal, and optionally export atomic JSON
        export_target = self.export_dir if write_export else None
        audit_entry = self.journal.record_and_verify(
            exposure_plan=exposure_plan,
            edition_snapshot=edition_snapshot,
            export_dir=export_target,
        )

        return {
            "request_id": request_id,
            "policy_version": self.policy.get("policy_version", "unknown"),
            "state_edition": edition_snapshot.state_edition,
            "pack_summary": {
                "site_count": len(pack_summary.vectors),
                "empty_batch": pack_summary.empty_batch,
                "degraded_site_count": pack_summary.degraded_site_count,
                "batch_max_tag_len": pack_summary.batch_max_tag_len,
                "batch_max_forecast_len": pack_summary.batch_max_forecast_len,
                "single_vs_batch_invariant": invariance_diag["invariant"],
                "max_invariance_diff": invariance_diag["max_abs_diff"],
                "warnings": list(pack_summary.warnings),
            },
            "calibration": {
                "temperature": calibration_report.temperature,
                "mean_confidence": calibration_report.mean_confidence,
                "expected_calibration_error": calibration_report.expected_calibration_error,
                "brier_score": calibration_report.brier_score,
                "abstained_site_ids": list(calibration_report.abstained_site_ids),
            },
            "weather_decay": {
                "state_edition": decay_report.state_edition,
                "blocked_count": decay_report.blocked_count,
                "boosted_near_term_count": decay_report.boosted_near_term_count,
                "mean_rain_penalty": decay_report.mean_rain_penalty,
            },
            "terrain_diversity": {
                "window_size": diversity_report.window_size,
                "observed_max_consecutive": diversity_report.observed_max_consecutive,
                "observed_min_window_distinct": diversity_report.observed_min_window_distinct,
                "window_diversity_satisfied": diversity_report.window_diversity_satisfied,
                "channel_stats": [s.to_dict() for s in diversity_report.channel_stats],
            },
            "exposure_plan": exposure_plan.to_dict(),
            "final_window_diversity": {
                "post_cap_rerank_applied": exposure_plan.post_cap_rerank_applied,
                "window_size": exposure_plan.window_size,
                "min_distinct_per_window": exposure_plan.min_distinct_per_window,
                "max_consecutive_same_terrain": exposure_plan.max_consecutive_same_terrain,
                "observed_max_consecutive": exposure_plan.observed_max_consecutive,
                "observed_min_window_distinct": exposure_plan.observed_min_window_distinct,
                "window_diversity_satisfied": exposure_plan.window_diversity_satisfied,
            },
            "decision_journal": audit_entry.to_dict(),
        }


def _load_json_file(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return data


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="camp-site-rank",
        description="Weekend campsite search fine-ranking, weather decay, and terrain diversity CLI.",
    )
    parser.add_argument("--policy", default=None, help="Path to campsite ranking policy JSON.")
    parser.add_argument("--db", default=None, help="Path to SQLite WAL state database.")
    parser.add_argument("--export-dir", default=None, help="Directory for atomic JSON audit exports.")

    sub = parser.add_subparsers(dest="command", required=True)

    demo_cmd = sub.add_parser("demo", help="Run ranking pipeline on normal weekend campsite fixture.")
    demo_cmd.add_argument("--target-slots", type=int, default=None, help="Override target slots.")

    deg_cmd = sub.add_parser("degraded", help="Run ranking pipeline on dirty/degraded fixture.")
    deg_cmd.add_argument("--target-slots", type=int, default=None, help="Override target slots.")

    rank_cmd = sub.add_parser("rank-camps", help="Run ranking pipeline on an input JSON payload.")
    rank_cmd.add_argument("--input", required=True, help="Path to candidate request JSON file.")
    rank_cmd.add_argument("--target-slots", type=int, default=None, help="Override target slots.")
    rank_cmd.add_argument("--temperature", type=float, default=None, help="Override calibration temperature.")
    rank_cmd.add_argument("--write-export", action="store_true", help="Write atomic JSON decision export.")

    upd_cmd = sub.add_parser("update-hazard", help="Apply CAS optimistic-locked vacancy/hazard update.")
    upd_cmd.add_argument("--site-id", required=True, help="Target campsite identifier.")
    upd_cmd.add_argument("--expected-version", type=int, required=True, help="Expected WAL row version.")
    upd_cmd.add_argument("--vacant-pitches", type=int, required=True, help="Updated remaining pitch count.")
    upd_cmd.add_argument("--alert-level", default="CLEAR", help="Weather alert level (CLEAR/YELLOW/ORANGE/RED).")
    upd_cmd.add_argument("--alert-reason", default="operator_update", help="Short reason for update.")
    upd_cmd.add_argument("--rule-type", default=None, help="Optional explicit hazard rule type.")

    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint returning exit code 0 on success."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command in {"demo", "degraded"}:
        fixture = (
            default_sample_path("weekend_campsites_normal.json")
            if args.command == "demo"
            else default_sample_path("weekend_campsites_degraded.json")
        )
        payload = _load_json_file(fixture)
        if args.db:
            runtime = CampsiteRankingRuntime(
                db_path=args.db,
                policy_path=args.policy,
                export_dir=args.export_dir,
            )
            result = runtime.run_ranking_pipeline(
                payload,
                target_slots_override=args.target_slots,
                write_export=bool(args.export_dir),
            )
        else:
            with tempfile.TemporaryDirectory(prefix="camp_rank_cli_") as tmpdir:
                runtime = CampsiteRankingRuntime(
                    db_path=Path(tmpdir) / "state.db",
                    policy_path=args.policy,
                    export_dir=args.export_dir,
                )
                result = runtime.run_ranking_pipeline(
                    payload,
                    target_slots_override=args.target_slots,
                    write_export=bool(args.export_dir),
                )
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0

    if args.command == "rank-camps":
        payload = _load_json_file(args.input)
        if args.db:
            runtime = CampsiteRankingRuntime(
                db_path=args.db,
                policy_path=args.policy,
                export_dir=args.export_dir,
            )
            result = runtime.run_ranking_pipeline(
                payload,
                target_slots_override=args.target_slots,
                temperature_override=args.temperature,
                write_export=bool(args.write_export and args.export_dir),
            )
        else:
            with tempfile.TemporaryDirectory(prefix="camp_rank_cli_") as tmpdir:
                runtime = CampsiteRankingRuntime(
                    db_path=Path(tmpdir) / "state.db",
                    policy_path=args.policy,
                    export_dir=args.export_dir,
                )
                result = runtime.run_ranking_pipeline(
                    payload,
                    target_slots_override=args.target_slots,
                    temperature_override=args.temperature,
                    write_export=bool(args.write_export and args.export_dir),
                )
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0

    if args.command == "update-hazard":
        db_path = args.db or os.environ.get("CAMP_RANK_DB_PATH") or "/tmp/camp_site_rank_state.db"
        runtime = CampsiteRankingRuntime(
            db_path=db_path,
            policy_path=args.policy,
            export_dir=args.export_dir,
        )
        raw_rules: list[dict[str, Any]] = []
        if args.rule_type:
            raw_rules.append(
                {
                    "rule_type": args.rule_type,
                    "source": "cli_operator",
                    "detail": args.alert_reason,
                    "delta": -1.0 if args.rule_type.upper() in {"HARD_CLOSURE", "HAZARD_RESTRICT"} else 0.0,
                }
            )
        try:
            snap, edition = runtime.vacancy_guard.update_site_hazard_and_vacancy(
                site_id=args.site_id,
                expected_version=args.expected_version,
                vacant_pitches=args.vacant_pitches,
                alert_level=args.alert_level,
                alert_reason=args.alert_reason,
                raw_rules=raw_rules,
            )
        except VersionConflictError as exc:
            print(json.dumps(exc.to_dict(), ensure_ascii=False, indent=2))
            return 2
        except (KeyError, ValueError) as exc:
            print(json.dumps({"error": str(exc)}, ensure_ascii=False, indent=2))
            return 1

        print(
            json.dumps(
                {"status": "updated", "state_edition": edition, "snapshot": snap.to_dict()},
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
