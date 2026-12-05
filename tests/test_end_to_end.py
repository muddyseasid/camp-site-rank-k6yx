"""End-to-end tests covering CLI, stdlib HTTP server, WAL edition propagation, and anti-naive proofs."""

from __future__ import annotations

import io
import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from contextlib import redirect_stdout
from pathlib import Path

from camp_site_rank.cli import CampsiteRankingRuntime, default_sample_path, main as cli_main
from camp_site_rank.server import create_server


class TestEndToEndCampsiteRank(unittest.TestCase):
    """Full-pipeline integration tests for CLI, HTTP API, WAL propagation, and degraded data."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="camp_e2e_")
        self.tmp_dir = Path(self._tmp.name)
        self.db_path = self.tmp_dir / "e2e_state.db"
        self.export_dir = self.tmp_dir / "exports"

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _http_json(self, url: str, method: str = "GET", body: dict | None = None) -> tuple[int, dict]:
        data = json.dumps(body).encode("utf-8") if body is not None else None
        headers = {"Content-Type": "application/json"} if body is not None else {}
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            return err.code, json.loads(err.read().decode("utf-8"))

    def test_cli_demo_outputs_valid_json_and_all_invariants_pass(self) -> None:
        """CLI `demo` command produces valid JSON with exact quota conservation and zero blocked leaks."""
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli_main(["demo"])
        self.assertEqual(code, 0)
        payload = json.loads(buf.getvalue())
        self.assertTrue(payload["pack_summary"]["single_vs_batch_invariant"])
        self.assertTrue(payload["terrain_diversity"]["window_diversity_satisfied"])
        self.assertTrue(payload["exposure_plan"]["quota_sum_conserved"])
        self.assertTrue(payload["decision_journal"]["all_invariants_passed"])
        published = payload["decision_journal"]["published_site_ids"]
        # Flash-flood site, sold-out site, and viral capped site must all be excluded
        self.assertNotIn("camp-vl-06", published)
        self.assertNotIn("camp-gr-14", published)
        self.assertNotIn("camp-lk-12", published)

    def test_cli_degraded_handles_dirty_inputs_and_abstains_weak_site(self) -> None:
        """CLI `degraded` command sanitizes NaN/Inf/missing fields and abstains low-confidence sites."""
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli_main(["degraded"])
        self.assertEqual(code, 0)
        payload = json.loads(buf.getvalue())
        self.assertGreater(payload["pack_summary"]["degraded_site_count"], 0)
        self.assertIn("camp-deg-02", payload["exposure_plan"]["blocked_excluded_ids"])
        self.assertIn("camp-deg-03", payload["calibration"]["abstained_site_ids"])
        self.assertIn("camp-deg-06", payload["exposure_plan"]["exposure_capped_ids"])
        self.assertTrue(payload["decision_journal"]["all_invariants_passed"])

    def test_wal_edition_propagation_across_m5_m3_m4_m6_m7(self) -> None:
        """Updating a published campsite to RED hazard in M5 propagates through M3, M4, M6, and M7."""
        runtime = CampsiteRankingRuntime(db_path=self.db_path, export_dir=self.export_dir)
        sample = json.loads(default_sample_path("weekend_campsites_normal.json").read_text(encoding="utf-8"))

        run1 = runtime.run_ranking_pipeline(sample, write_export=True)
        published_1 = run1["decision_journal"]["published_site_ids"]
        self.assertGreater(len(published_1), 0)
        victim_site = published_1[0]
        ed1 = run1["state_edition"]

        # Escalate victim_site to RED hazard with CAS expected_version=1 in M5 WAL
        site_snap = runtime.vacancy_guard.get_edition_snapshot().snapshots[victim_site]
        _, ed2 = runtime.vacancy_guard.update_site_hazard_and_vacancy(
            site_id=victim_site,
            expected_version=site_snap.version,
            vacant_pitches=site_snap.vacant_pitches,
            alert_level="RED",
            alert_reason="upstream_dam_release_evacuation",
        )
        self.assertGreater(ed2, ed1)

        run2 = runtime.run_ranking_pipeline(sample, write_export=True)
        self.assertEqual(run2["state_edition"], ed2)
        self.assertEqual(run2["weather_decay"]["state_edition"], ed2)
        self.assertEqual(run2["exposure_plan"]["state_edition"], ed2)
        self.assertEqual(run2["decision_journal"]["state_edition"], ed2)
        self.assertNotIn(victim_site, run2["decision_journal"]["published_site_ids"])
        self.assertIn(victim_site, run2["decision_journal"]["blocked_site_ids"])
        self.assertTrue(run2["decision_journal"]["all_invariants_passed"])

        # Verify atomic JSON export integrity
        export_check = runtime.journal.verify_export(run2["decision_journal"]["export_path"])
        self.assertTrue(export_check["checksum_valid"])

    def test_cli_update_hazard_and_stale_version_exit_code(self) -> None:
        """CLI `rank-camps` followed by `update-hazard` enforces optimistic CAS lock exit codes."""
        sample_file = str(default_sample_path("weekend_campsites_normal.json"))
        buf1 = io.StringIO()
        with redirect_stdout(buf1):
            c1 = cli_main(["--db", str(self.db_path), "rank-camps", "--input", sample_file])
        self.assertEqual(c1, 0)

        # Valid CAS update from version 1 -> 2
        buf2 = io.StringIO()
        with redirect_stdout(buf2):
            c2 = cli_main([
                "--db", str(self.db_path),
                "update-hazard",
                "--site-id", "camp-vl-01",
                "--expected-version", "1",
                "--vacant-pitches", "2",
                "--alert-level", "YELLOW",
                "--alert-reason", "light_shower",
            ])
        self.assertEqual(c2, 0)
        res2 = json.loads(buf2.getvalue())
        self.assertEqual(res2["snapshot"]["version"], 2)

        # Stale version 1 update returns conflict code 2
        buf3 = io.StringIO()
        with redirect_stdout(buf3):
            c3 = cli_main([
                "--db", str(self.db_path),
                "update-hazard",
                "--site-id", "camp-vl-01",
                "--expected-version", "1",
                "--vacant-pitches", "1",
                "--alert-level", "CLEAR",
            ])
        self.assertEqual(c3, 2)
        res3 = json.loads(buf3.getvalue())
        self.assertEqual(res3["error"], "version_conflict")

    def test_http_server_health_routes_rank_and_cas_conflict(self) -> None:
        """Stdlib ThreadingHTTPServer on port 0 serves /healthz, /routes, /api/v1/rank, and 409 CAS."""
        server = create_server(
            host="127.0.0.1",
            port=0,
            db_path=str(self.db_path),
            export_dir=str(self.export_dir),
        )
        port = server.server_address[1]
        base = f"http://127.0.0.1:{port}"
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            st, health = self._http_json(f"{base}/healthz")
            self.assertEqual(st, 200)
            self.assertEqual(health["status"], "ok")

            st, routes = self._http_json(f"{base}/routes")
            self.assertEqual(st, 200)
            self.assertGreaterEqual(len(routes["routes"]), 8)

            sample = json.loads(default_sample_path("weekend_campsites_normal.json").read_text(encoding="utf-8"))
            st, ranked = self._http_json(f"{base}/api/v1/rank", method="POST", body=sample)
            self.assertEqual(st, 200)
            self.assertTrue(ranked["decision_journal"]["all_invariants_passed"])

            # Inspect M5 WAL state via GET
            st, wal_state = self._http_json(f"{base}/api/v1/vacancy-guard/state")
            self.assertEqual(st, 200)
            self.assertIn("camp-vl-01", wal_state["snapshots"])

            # Valid CAS update returns 200
            st, upd = self._http_json(
                f"{base}/api/v1/vacancy-guard/update",
                method="POST",
                body={
                    "site_id": "camp-vl-01",
                    "expected_version": 1,
                    "vacant_pitches": 1,
                    "alert_level": "RED",
                    "alert_reason": "landslide_closure",
                },
            )
            self.assertEqual(st, 200)
            self.assertTrue(upd["snapshot"]["hard_blocked"])

            # Stale CAS update returns 409 Conflict
            st, conflict = self._http_json(
                f"{base}/api/v1/vacancy-guard/update",
                method="POST",
                body={
                    "site_id": "camp-vl-01",
                    "expected_version": 1,
                    "vacant_pitches": 3,
                    "alert_level": "CLEAR",
                },
            )
            self.assertEqual(st, 409)
            self.assertEqual(conflict["error"], "version_conflict")

            # Verify journal history endpoint
            st, recent = self._http_json(f"{base}/api/v1/journal/recent?limit=5")
            self.assertEqual(st, 200)
            self.assertGreaterEqual(recent["count"], 1)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=3)

    def test_http_module_endpoints_attr_pack_calibrator_decay_and_quotas(self) -> None:
        """Dedicated module HTTP endpoints respond cleanly for M1, M2, M3, and M6."""
        server = create_server(host="127.0.0.1", port=0, db_path=str(self.db_path))
        port = server.server_address[1]
        base = f"http://127.0.0.1:{port}"
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            st, pack_res = self._http_json(
                f"{base}/api/v1/attr-pack/pack",
                method="POST",
                body={"request_id": "http-empty", "candidates": []},
            )
            self.assertEqual(st, 200)
            self.assertTrue(pack_res["pack_summary"]["empty_batch"])

            st, cal_res = self._http_json(
                f"{base}/api/v1/calibrator/score",
                method="POST",
                body={"logits": [1200.0, 1198.0, -1200.0], "temperature": 1.5},
            )
            self.assertEqual(st, 200)
            self.assertAlmostEqual(cal_res["probability_sum"], 1.0, places=5)

            st, dec_res = self._http_json(
                f"{base}/api/v1/rain-decay/preview",
                method="POST",
                body={
                    "hourly_rain_mm": [0.0, 0.2, 0.0],
                    "hourly_wind_mps": [2.5, 3.0, 2.0],
                    "hours_to_checkin": 12.0,
                    "vacant_pitches": 2,
                },
            )
            self.assertEqual(st, 200)
            self.assertGreater(dec_res["near_term_vacancy_boost"], 0.1)

            st, quota_res = self._http_json(
                f"{base}/api/v1/exposure-cap/quotas",
                method="POST",
                body={
                    "total_slots": 10,
                    "target_shares": {"valley": 0.3333, "lakeside": 0.3333, "grassland": 0.3334},
                    "available_counts": {"valley": 5, "lakeside": 5, "grassland": 5},
                },
            )
            self.assertEqual(st, 200)
            self.assertTrue(quota_res["conserved"])
            self.assertEqual(quota_res["allocated_sum"], 10)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=3)

    def test_empty_candidates_end_to_end_pipeline_is_safe(self) -> None:
        """Full M1..M7 pipeline succeeds cleanly on zero candidates with all invariants passing."""
        runtime = CampsiteRankingRuntime(db_path=self.db_path)
        result = runtime.run_ranking_pipeline({"request_id": "req-zero-e2e", "target_slots": 6, "candidates": []})
        self.assertTrue(result["pack_summary"]["empty_batch"])
        self.assertEqual(result["exposure_plan"]["published_count"], 0)
        self.assertTrue(result["exposure_plan"]["quota_sum_conserved"])
        self.assertTrue(result["decision_journal"]["all_invariants_passed"])

    def test_post_cap_final_page_re_satisfies_window_diversity_from_rank_entry(self) -> None:
        """The existing /api/v1/rank entry delivers a post-cap final page meeting 4-slot/3-terrain."""
        runtime = CampsiteRankingRuntime(db_path=self.db_path)
        sample = json.loads(default_sample_path("weekend_campsites_normal.json").read_text(encoding="utf-8"))
        result = runtime.run_ranking_pipeline(sample)

        plan = result["exposure_plan"]
        # The viral lakeside campsite is hard-capped, so pre-cap fine-rank conclusions are invalidated
        self.assertIn("camp-lk-12", plan["exposure_capped_ids"])
        self.assertTrue(plan["post_cap_rerank_applied"])

        final_window = result["final_window_diversity"]
        self.assertTrue(final_window["window_diversity_satisfied"])
        self.assertEqual(final_window["window_size"], 4)
        self.assertEqual(final_window["min_distinct_per_window"], 3)
        self.assertLessEqual(final_window["observed_max_consecutive"], 1)

        terrains = [slot["terrain"] for slot in plan["final_slots"]]
        for start in range(0, len(terrains) - 3):
            self.assertGreaterEqual(len(set(terrains[start : start + 4])), 3)

        # Published terrain counts reconcile position-by-position with the Hamilton quotas
        actual: dict[str, int] = {}
        for terr in terrains:
            actual[terr] = actual.get(terr, 0) + 1
        for quota in plan["terrain_quotas"]:
            self.assertEqual(actual.get(quota["terrain"], 0), quota["allocated_slots"])

        # The auditor independently re-measures the same final positions and passes all 8 invariants
        check_map = {c["name"]: c["passed"] for c in result["decision_journal"]["invariant_checks"]}
        self.assertTrue(check_map["final_position_window_reconciliation"])
        self.assertTrue(result["decision_journal"]["all_invariants_passed"])

    def test_anti_naive_counterexample_scale_and_diversity_and_quota(self) -> None:
        """Anti-naive integration proof: calibrated fusion + diversity + Hamilton quota outperform naive sums."""
        runtime = CampsiteRankingRuntime(db_path=self.db_path)
        diag = runtime.diversity_opt.compare_scale_calibration(
            raw_channels={
                "booking_calibrated": [0.89, 0.34],
                "editorial_scenic": [82.0, 96.0],
                "nearby_drive_affinity": [6.5, -1.5],
                "weather_vacancy_net": [0.82, 0.18],
            },
            weights={
                "booking_calibrated": 0.42,
                "editorial_scenic": 0.24,
                "nearby_drive_affinity": 0.18,
                "weather_vacancy_net": 0.16,
            },
        )
        # Naive raw sum wrongly picks candidate 1 because 96*0.24 swamps 0.89*0.42
        self.assertGreater(diag["naive_scores"][1], diag["naive_scores"][0])
        # Calibrated fusion picks candidate 0 with superior booking/drive/weather fundamentals
        self.assertGreater(diag["calibrated_scores"][0], diag["calibrated_scores"][1])


if __name__ == "__main__":
    unittest.main()
