"""Pure-stdlib ThreadingHTTPServer exposing campsite ranking, WAL hazard guard, and diagnostics."""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

from camp_site_rank import __version__
from camp_site_rank.cli import CampsiteRankingRuntime
from camp_site_rank.pitch_vacancy_guard import VersionConflictError

ROUTE_CATALOG: list[dict[str, str]] = [
    {"method": "GET", "path": "/healthz", "module": "runtime", "summary": "Liveness and WAL edition check"},
    {"method": "GET", "path": "/routes", "module": "runtime", "summary": "List registered HTTP endpoints"},
    {"method": "POST", "path": "/api/v1/rank", "module": "pipeline", "summary": "Run full M1-M7 campsite ranking"},
    {"method": "POST", "path": "/api/v1/attr-pack/pack", "module": "M1", "summary": "Pack campsite attributes and check invariance"},
    {"method": "POST", "path": "/api/v1/calibrator/score", "module": "M2", "summary": "Calibrate booking intent or extreme logits"},
    {"method": "POST", "path": "/api/v1/rain-decay/preview", "module": "M3", "summary": "Preview rain/wind decay and urgency boost"},
    {"method": "GET", "path": "/api/v1/vacancy-guard/state", "module": "M5", "summary": "Inspect WAL pitch vacancy and hazard edition"},
    {"method": "POST", "path": "/api/v1/vacancy-guard/update", "module": "M5", "summary": "CAS optimistic-locked hazard/vacancy update"},
    {"method": "POST", "path": "/api/v1/exposure-cap/quotas", "module": "M6", "summary": "Compute Largest Remainder terrain slot quotas"},
    {"method": "GET", "path": "/api/v1/journal/recent", "module": "M7", "summary": "List recent decision audit journals"},
]


class CampRankHTTPServer(ThreadingHTTPServer):
    """ThreadingHTTPServer bound to a shared CampsiteRankingRuntime instance."""

    allow_reuse_address = True

    def __init__(self, server_address: tuple[str, int], runtime: CampsiteRankingRuntime) -> None:
        self.runtime = runtime
        super().__init__(server_address, CampRankRequestHandler)


class CampRankRequestHandler(BaseHTTPRequestHandler):
    """JSON HTTP request dispatcher for campsite search ranking endpoints."""

    server: CampRankHTTPServer

    def log_message(self, format: str, *args: Any) -> None:
        if os.environ.get("CAMP_RANK_LOG_LEVEL", "INFO").upper() != "SILENT":
            super().log_message(format, *args)

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        encoded = (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def _read_json_body(self) -> dict[str, Any]:
        raw_len = self.headers.get("Content-Length")
        if not raw_len:
            return {}
        try:
            length = int(raw_len)
        except ValueError as exc:
            raise ValueError("Invalid Content-Length header") from exc
        if length < 0 or length > 2_000_000:
            raise ValueError("Payload size out of bounds")
        body_bytes = self.rfile.read(length)
        if not body_bytes:
            return {}
        parsed = json.loads(body_bytes.decode("utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError("JSON body must be an object")
        return parsed

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        route = parsed.path.rstrip("/") or "/"
        query = parse_qs(parsed.query)
        runtime = self.server.runtime

        if route == "/healthz":
            self._send_json(
                HTTPStatus.OK,
                {
                    "status": "ok",
                    "service": "camp_site_rank",
                    "version": __version__,
                    "python_version": platform.python_version(),
                    "policy_version": runtime.policy.get("policy_version", "unknown"),
                    "state_edition": runtime.store.current_edition(),
                },
            )
            return

        if route == "/routes":
            self._send_json(HTTPStatus.OK, {"routes": ROUTE_CATALOG})
            return

        if route == "/api/v1/vacancy-guard/state":
            snap = runtime.vacancy_guard.get_edition_snapshot()
            self._send_json(HTTPStatus.OK, snap.to_dict())
            return

        if route == "/api/v1/journal/recent":
            raw_limit = query.get("limit", ["20"])[0]
            try:
                limit = int(raw_limit)
            except ValueError:
                limit = 20
            entries = runtime.journal.list_recent(limit=limit)
            self._send_json(HTTPStatus.OK, {"count": len(entries), "journals": entries})
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": "not_found", "path": route})

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        route = parsed.path.rstrip("/") or "/"
        runtime = self.server.runtime

        try:
            payload = self._read_json_body()
        except (ValueError, json.JSONDecodeError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid_json", "detail": str(exc)})
            return

        if route == "/api/v1/rank":
            try:
                target_slots = payload.get("target_slots")
                temp = payload.get("temperature")
                write_export = bool(payload.get("write_export", False))
                result = runtime.run_ranking_pipeline(
                    payload,
                    target_slots_override=int(target_slots) if target_slots is not None else None,
                    temperature_override=float(temp) if temp is not None else None,
                    write_export=write_export,
                )
                self._send_json(HTTPStatus.OK, result)
            except (ValueError, TypeError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "ranking_error", "detail": str(exc)})
            return

        if route == "/api/v1/attr-pack/pack":
            req_id = str(payload.get("request_id") or "api-attr-pack")
            candidates = payload.get("candidates") if isinstance(payload.get("candidates"), list) else []
            summary = runtime.attr_pack.pack_batch(request_id=req_id, raw_candidates=candidates)
            invariance = runtime.attr_pack.verify_single_vs_batch_invariance(
                request_id=req_id,
                raw_candidates=[item for item in candidates if isinstance(item, dict)],
            )
            self._send_json(
                HTTPStatus.OK,
                {"pack_summary": summary.to_dict(), "invariance": invariance},
            )
            return

        if route == "/api/v1/calibrator/score":
            if "logits" in payload and isinstance(payload["logits"], list):
                logits = [float(x) for x in payload["logits"]]
                temp = payload.get("temperature")
                res = runtime.calibrator.calibrate_raw_logits(
                    logits=logits,
                    temperature=float(temp) if temp is not None else None,
                )
                self._send_json(HTTPStatus.OK, res)
                return
            req_id = str(payload.get("request_id") or "api-calibrator")
            candidates = payload.get("candidates") if isinstance(payload.get("candidates"), list) else []
            pack = runtime.attr_pack.pack_batch(request_id=req_id, raw_candidates=candidates)
            temp = payload.get("temperature")
            report = runtime.calibrator.score_and_calibrate(
                pack,
                temperature_override=float(temp) if temp is not None else None,
            )
            self._send_json(HTTPStatus.OK, report.to_dict())
            return

        if route == "/api/v1/rain-decay/preview":
            try:
                rain = [float(x) for x in (payload.get("hourly_rain_mm") or [])]
                wind = [float(x) for x in (payload.get("hourly_wind_mps") or [])]
                hours = float(payload.get("hours_to_checkin", 20.0))
                vacant = int(payload.get("vacant_pitches", 3))
                total = int(payload.get("total_pitches", 20))
                preview = runtime.rain_decay.preview_decay_curve(
                    hourly_rain_mm=rain,
                    hourly_wind_mps=wind,
                    hours_to_checkin=hours,
                    vacant_pitches=vacant,
                    total_pitches=total,
                )
                self._send_json(HTTPStatus.OK, preview)
            except (ValueError, TypeError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid_decay_input", "detail": str(exc)})
            return

        if route == "/api/v1/vacancy-guard/update":
            try:
                site_id = str(payload["site_id"])
                expected_version = int(payload["expected_version"])
                vacant_pitches = int(payload["vacant_pitches"])
                alert_level = str(payload.get("alert_level") or "CLEAR")
                alert_reason = str(payload.get("alert_reason") or "api_update")
                raw_rules = payload.get("rules") if isinstance(payload.get("rules"), list) else []
                snap, edition = runtime.vacancy_guard.update_site_hazard_and_vacancy(
                    site_id=site_id,
                    expected_version=expected_version,
                    vacant_pitches=vacant_pitches,
                    alert_level=alert_level,
                    alert_reason=alert_reason,
                    raw_rules=raw_rules,
                )
                self._send_json(
                    HTTPStatus.OK,
                    {"status": "updated", "state_edition": edition, "snapshot": snap.to_dict()},
                )
            except VersionConflictError as exc:
                self._send_json(HTTPStatus.CONFLICT, exc.to_dict())
            except KeyError as exc:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "missing_field_or_site", "detail": str(exc)})
            except (ValueError, TypeError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid_update", "detail": str(exc)})
            return

        if route == "/api/v1/exposure-cap/quotas":
            try:
                total_slots = int(payload.get("total_slots", 10))
                target_shares = payload.get("target_shares") or {}
                available_counts = payload.get("available_counts") or {}
                sim = runtime.exposure_cap.simulate_hamilton_quotas(
                    total_slots=total_slots,
                    target_shares={str(k): float(v) for k, v in target_shares.items()},
                    available_counts={str(k): int(v) for k, v in available_counts.items()},
                )
                self._send_json(HTTPStatus.OK, sim)
            except (ValueError, TypeError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid_quota_input", "detail": str(exc)})
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": "not_found", "path": route})


def create_server(
    host: str,
    port: int,
    db_path: str,
    policy_path: str | None = None,
    export_dir: str | None = None,
) -> CampRankHTTPServer:
    """Instantiate a CampRankHTTPServer ready to serve requests (supports port=0 in tests)."""
    runtime = CampsiteRankingRuntime(
        db_path=db_path,
        policy_path=policy_path,
        export_dir=export_dir,
    )
    return CampRankHTTPServer((host, port), runtime)


def main(argv: list[str] | None = None) -> int:
    """Run the HTTP API server until interrupted."""
    parser = argparse.ArgumentParser(description="Weekend campsite search ranking HTTP server.")
    parser.add_argument("--host", default=os.environ.get("CAMP_RANK_HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("CAMP_RANK_PORT", "8000")))
    parser.add_argument("--db", default=os.environ.get("CAMP_RANK_DB_PATH", "/tmp/camp_site_rank_state.db"))
    parser.add_argument("--policy", default=os.environ.get("CAMP_RANK_POLICY_PATH"))
    parser.add_argument("--export-dir", default=os.environ.get("CAMP_RANK_EXPORT_DIR"))
    args = parser.parse_args(argv)

    server = create_server(
        host=args.host,
        port=args.port,
        db_path=args.db,
        policy_path=args.policy,
        export_dir=args.export_dir,
    )
    actual_host, actual_port = server.server_address
    print(f"camp_site_rank server listening on http://{actual_host}:{actual_port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
