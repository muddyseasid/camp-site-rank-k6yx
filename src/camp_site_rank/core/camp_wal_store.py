"""SQLite WAL state store and atomic JSON exporter for weekend campsite ranking."""

from __future__ import annotations

import json
import os
import sqlite3
import tempfile
import threading
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class PitchStateRow:
    """Persisted inventory and hazard edition record for a single campsite."""

    site_id: str
    terrain: str
    total_pitches: int
    vacant_pitches: int
    alert_level: str
    alert_reason: str
    active_rules_json: str
    version: int
    updated_at: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class JournalRecordRow:
    """Persisted ranking decision audit entry stored in SQLite WAL."""

    journal_id: str
    request_id: str
    state_edition: int
    selected_count: int
    blocked_count: int
    abstained_count: int
    invariants_passed: bool
    payload_json: str
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp with second precision."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_policy_config(policy_path: str | Path | None = None) -> dict[str, Any]:
    """Load the campsite ranking policy JSON from explicit path, env var, or package root."""
    if policy_path is not None:
        resolved = Path(policy_path)
    else:
        env_path = os.environ.get("CAMP_RANK_POLICY_PATH")
        if env_path and Path(env_path).is_file():
            resolved = Path(env_path)
        else:
            resolved = Path(__file__).resolve().parents[3] / "configs" / "campsite_rank_policy.json"
    with resolved.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def atomic_write_json(target_path: str | Path, payload: dict[str, Any]) -> Path:
    """Write JSON atomically via same-directory temp file, fsync, and os.replace."""
    dest = Path(target_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dest.name}.", suffix=".tmp", dir=str(dest.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as tmp_file:
            tmp_file.write(serialized)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.replace(tmp_path, dest)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise
    return dest


class CampWalStore:
    """Thread-safe SQLite WAL repository storing pitch inventory, hazard versions, and audit journals."""

    def __init__(self, db_path: str | Path) -> None:
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_schema()

    @property
    def db_path(self) -> Path:
        return self._db_path

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self._db_path), timeout=15.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        return conn

    def _init_schema(self) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS global_edition (
                        edition_key TEXT PRIMARY KEY,
                        edition_num INTEGER NOT NULL,
                        updated_at TEXT NOT NULL
                    );
                    INSERT OR IGNORE INTO global_edition (edition_key, edition_num, updated_at)
                    VALUES ('camp_inventory_hazard', 1, '2026-04-17T00:00:00Z');

                    CREATE TABLE IF NOT EXISTS pitch_inventory_state (
                        site_id TEXT PRIMARY KEY,
                        terrain TEXT NOT NULL,
                        total_pitches INTEGER NOT NULL,
                        vacant_pitches INTEGER NOT NULL,
                        alert_level TEXT NOT NULL,
                        alert_reason TEXT NOT NULL,
                        active_rules_json TEXT NOT NULL,
                        version INTEGER NOT NULL,
                        updated_at TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS camp_decision_journal (
                        journal_id TEXT PRIMARY KEY,
                        request_id TEXT NOT NULL,
                        state_edition INTEGER NOT NULL,
                        selected_count INTEGER NOT NULL,
                        blocked_count INTEGER NOT NULL,
                        abstained_count INTEGER NOT NULL,
                        invariants_passed INTEGER NOT NULL,
                        payload_json TEXT NOT NULL,
                        created_at TEXT NOT NULL
                    );
                    """
                )
            finally:
                conn.close()

    def current_edition(self) -> int:
        """Return the global monotonically increasing state edition number."""
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    "SELECT edition_num FROM global_edition WHERE edition_key = 'camp_inventory_hazard'"
                ).fetchone()
                return int(row["edition_num"]) if row else 1
            finally:
                conn.close()

    def get_site_state(self, site_id: str) -> PitchStateRow | None:
        """Fetch a single campsite's persisted inventory and hazard row."""
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    "SELECT * FROM pitch_inventory_state WHERE site_id = ?",
                    (site_id,),
                ).fetchone()
                if row is None:
                    return None
                return PitchStateRow(
                    site_id=row["site_id"],
                    terrain=row["terrain"],
                    total_pitches=int(row["total_pitches"]),
                    vacant_pitches=int(row["vacant_pitches"]),
                    alert_level=row["alert_level"],
                    alert_reason=row["alert_reason"],
                    active_rules_json=row["active_rules_json"],
                    version=int(row["version"]),
                    updated_at=row["updated_at"],
                )
            finally:
                conn.close()

    def list_site_states(self) -> list[PitchStateRow]:
        """List all persisted campsite inventory and hazard states ordered by site_id."""
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    "SELECT * FROM pitch_inventory_state ORDER BY site_id ASC"
                ).fetchall()
                return [
                    PitchStateRow(
                        site_id=r["site_id"],
                        terrain=r["terrain"],
                        total_pitches=int(r["total_pitches"]),
                        vacant_pitches=int(r["vacant_pitches"]),
                        alert_level=r["alert_level"],
                        alert_reason=r["alert_reason"],
                        active_rules_json=r["active_rules_json"],
                        version=int(r["version"]),
                        updated_at=r["updated_at"],
                    )
                    for r in rows
                ]
            finally:
                conn.close()

    def upsert_initial_state(
        self,
        site_id: str,
        terrain: str,
        total_pitches: int,
        vacant_pitches: int,
        alert_level: str,
        alert_reason: str,
        active_rules_json: str,
    ) -> tuple[PitchStateRow, int]:
        """Insert a site state if absent without overwriting an existing versioned row."""
        now = utc_now_iso()
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE;")
                existing = conn.execute(
                    "SELECT * FROM pitch_inventory_state WHERE site_id = ?",
                    (site_id,),
                ).fetchone()
                if existing is not None:
                    edition = int(
                        conn.execute(
                            "SELECT edition_num FROM global_edition WHERE edition_key = 'camp_inventory_hazard'"
                        ).fetchone()["edition_num"]
                    )
                    conn.execute("COMMIT;")
                    return (
                        PitchStateRow(
                            site_id=existing["site_id"],
                            terrain=existing["terrain"],
                            total_pitches=int(existing["total_pitches"]),
                            vacant_pitches=int(existing["vacant_pitches"]),
                            alert_level=existing["alert_level"],
                            alert_reason=existing["alert_reason"],
                            active_rules_json=existing["active_rules_json"],
                            version=int(existing["version"]),
                            updated_at=existing["updated_at"],
                        ),
                        edition,
                    )
                conn.execute(
                    """
                    INSERT INTO pitch_inventory_state (
                        site_id, terrain, total_pitches, vacant_pitches,
                        alert_level, alert_reason, active_rules_json, version, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?)
                    """,
                    (
                        site_id,
                        terrain,
                        total_pitches,
                        vacant_pitches,
                        alert_level,
                        alert_reason,
                        active_rules_json,
                        now,
                    ),
                )
                conn.execute(
                    """
                    UPDATE global_edition
                    SET edition_num = edition_num + 1, updated_at = ?
                    WHERE edition_key = 'camp_inventory_hazard'
                    """,
                    (now,),
                )
                edition = int(
                    conn.execute(
                        "SELECT edition_num FROM global_edition WHERE edition_key = 'camp_inventory_hazard'"
                    ).fetchone()["edition_num"]
                )
                conn.execute("COMMIT;")
                return (
                    PitchStateRow(
                        site_id=site_id,
                        terrain=terrain,
                        total_pitches=total_pitches,
                        vacant_pitches=vacant_pitches,
                        alert_level=alert_level,
                        alert_reason=alert_reason,
                        active_rules_json=active_rules_json,
                        version=1,
                        updated_at=now,
                    ),
                    edition,
                )
            except Exception:
                conn.execute("ROLLBACK;")
                raise
            finally:
                conn.close()

    def compare_and_swap_state(
        self,
        site_id: str,
        expected_version: int,
        vacant_pitches: int,
        alert_level: str,
        alert_reason: str,
        active_rules_json: str,
    ) -> tuple[bool, PitchStateRow | None, int]:
        """Atomically update site state only when expected_version matches the persisted version."""
        now = utc_now_iso()
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE;")
                row = conn.execute(
                    "SELECT * FROM pitch_inventory_state WHERE site_id = ?",
                    (site_id,),
                ).fetchone()
                if row is None:
                    edition = int(
                        conn.execute(
                            "SELECT edition_num FROM global_edition WHERE edition_key = 'camp_inventory_hazard'"
                        ).fetchone()["edition_num"]
                    )
                    conn.execute("ROLLBACK;")
                    return False, None, edition

                current_ver = int(row["version"])
                if current_ver != expected_version:
                    edition = int(
                        conn.execute(
                            "SELECT edition_num FROM global_edition WHERE edition_key = 'camp_inventory_hazard'"
                        ).fetchone()["edition_num"]
                    )
                    conn.execute("ROLLBACK;")
                    return (
                        False,
                        PitchStateRow(
                            site_id=row["site_id"],
                            terrain=row["terrain"],
                            total_pitches=int(row["total_pitches"]),
                            vacant_pitches=int(row["vacant_pitches"]),
                            alert_level=row["alert_level"],
                            alert_reason=row["alert_reason"],
                            active_rules_json=row["active_rules_json"],
                            version=current_ver,
                            updated_at=row["updated_at"],
                        ),
                        edition,
                    )

                new_version = current_ver + 1
                cur = conn.execute(
                    """
                    UPDATE pitch_inventory_state
                    SET vacant_pitches = ?,
                        alert_level = ?,
                        alert_reason = ?,
                        active_rules_json = ?,
                        version = ?,
                        updated_at = ?
                    WHERE site_id = ? AND version = ?
                    """,
                    (
                        vacant_pitches,
                        alert_level,
                        alert_reason,
                        active_rules_json,
                        new_version,
                        now,
                        site_id,
                        expected_version,
                    ),
                )
                if cur.rowcount != 1:
                    conn.execute("ROLLBACK;")
                    return False, None, self.current_edition()

                conn.execute(
                    """
                    UPDATE global_edition
                    SET edition_num = edition_num + 1, updated_at = ?
                    WHERE edition_key = 'camp_inventory_hazard'
                    """,
                    (now,),
                )
                edition = int(
                    conn.execute(
                        "SELECT edition_num FROM global_edition WHERE edition_key = 'camp_inventory_hazard'"
                    ).fetchone()["edition_num"]
                )
                conn.execute("COMMIT;")
                return (
                    True,
                    PitchStateRow(
                        site_id=row["site_id"],
                        terrain=row["terrain"],
                        total_pitches=int(row["total_pitches"]),
                        vacant_pitches=vacant_pitches,
                        alert_level=alert_level,
                        alert_reason=alert_reason,
                        active_rules_json=active_rules_json,
                        version=new_version,
                        updated_at=now,
                    ),
                    edition,
                )
            except Exception:
                conn.execute("ROLLBACK;")
                raise
            finally:
                conn.close()

    def write_journal_record(self, record: JournalRecordRow) -> None:
        """Persist a decision audit journal entry inside a WAL transaction."""
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE;")
                conn.execute(
                    """
                    INSERT OR REPLACE INTO camp_decision_journal (
                        journal_id, request_id, state_edition, selected_count,
                        blocked_count, abstained_count, invariants_passed,
                        payload_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        record.journal_id,
                        record.request_id,
                        record.state_edition,
                        record.selected_count,
                        record.blocked_count,
                        record.abstained_count,
                        1 if record.invariants_passed else 0,
                        record.payload_json,
                        record.created_at,
                    ),
                )
                conn.execute("COMMIT;")
            except Exception:
                conn.execute("ROLLBACK;")
                raise
            finally:
                conn.close()

    def fetch_recent_journals(self, limit: int = 20) -> list[JournalRecordRow]:
        """Fetch recent decision audit journals in reverse chronological order."""
        safe_limit = max(1, min(int(limit), 200))
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    """
                    SELECT * FROM camp_decision_journal
                    ORDER BY created_at DESC, rowid DESC
                    LIMIT ?
                    """,
                    (safe_limit,),
                ).fetchall()
                return [
                    JournalRecordRow(
                        journal_id=r["journal_id"],
                        request_id=r["request_id"],
                        state_edition=int(r["state_edition"]),
                        selected_count=int(r["selected_count"]),
                        blocked_count=int(r["blocked_count"]),
                        abstained_count=int(r["abstained_count"]),
                        invariants_passed=bool(r["invariants_passed"]),
                        payload_json=r["payload_json"],
                        created_at=r["created_at"],
                    )
                    for r in rows
                ]
            finally:
                conn.close()
