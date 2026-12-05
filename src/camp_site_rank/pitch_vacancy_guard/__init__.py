"""M5: SQLite WAL pitch vacancy optimistic locking and multi-rule hazard priority arbitration."""

from __future__ import annotations

from camp_site_rank.pitch_vacancy_guard.contracts import (
    HazardRuleSignal,
    InventoryEditionSnapshot,
    PitchHazardSnapshot,
    RuleConflictTrace,
    VersionConflictError,
)
from camp_site_rank.pitch_vacancy_guard.service import PitchVacancyGuardService

__all__ = [
    "HazardRuleSignal",
    "InventoryEditionSnapshot",
    "PitchHazardSnapshot",
    "PitchVacancyGuardService",
    "RuleConflictTrace",
    "VersionConflictError",
]
