"""Service facade for M7 ranking decision audit journal and invariant verification."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from camp_site_rank.camp_decision_journal.contracts import DecisionAuditEntry
from camp_site_rank.camp_decision_journal.journal_auditor import CampDecisionAuditor
from camp_site_rank.core.camp_wal_store import CampWalStore
from camp_site_rank.pitch_vacancy_guard.contracts import InventoryEditionSnapshot
from camp_site_rank.weekend_exposure_cap.contracts import FinalExposurePlan


class CampDecisionJournalService:
    """Records reconciled weekend campsite rankings to WAL and atomic JSON files."""

    def __init__(self, store: CampWalStore) -> None:
        self._store = store
        self._auditor = CampDecisionAuditor(store=store)

    def record_and_verify(
        self,
        exposure_plan: FinalExposurePlan,
        edition_snapshot: InventoryEditionSnapshot,
        export_dir: str | Path | None = None,
    ) -> DecisionAuditEntry:
        """Audit invariants, persist journal entry in WAL, and optionally export atomic JSON."""
        return self._auditor.record_decision(
            exposure_plan=exposure_plan,
            edition_snapshot=edition_snapshot,
            export_dir=export_dir,
        )

    def verify_export(self, file_path: str | Path) -> dict[str, Any]:
        """Validate integrity of an atomically exported JSON decision journal."""
        return self._auditor.verify_exported_file(file_path)

    def list_recent(self, limit: int = 20) -> list[dict[str, Any]]:
        """Return summaries of recent persisted decision journals from SQLite WAL."""
        rows = self._store.fetch_recent_journals(limit=limit)
        summaries: list[dict[str, Any]] = []
        for row in rows:
            parsed: dict[str, Any] = {}
            try:
                parsed = json.loads(row.payload_json)
            except json.JSONDecodeError:
                parsed = {}
            summaries.append(
                {
                    "journal_id": row.journal_id,
                    "request_id": row.request_id,
                    "state_edition": row.state_edition,
                    "selected_count": row.selected_count,
                    "blocked_count": row.blocked_count,
                    "abstained_count": row.abstained_count,
                    "invariants_passed": row.invariants_passed,
                    "checksum_sha256": parsed.get("checksum_sha256", ""),
                    "created_at": row.created_at,
                }
            )
        return summaries
