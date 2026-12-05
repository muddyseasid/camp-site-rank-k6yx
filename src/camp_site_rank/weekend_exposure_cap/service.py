"""Service facade for M6 weekend exposure capping and terrain quota conservation."""

from __future__ import annotations

from typing import Any

from camp_site_rank.pitch_vacancy_guard.contracts import InventoryEditionSnapshot
from camp_site_rank.terrain_diversity_opt.contracts import DiversityRerankReport
from camp_site_rank.weekend_exposure_cap.contracts import FinalExposurePlan
from camp_site_rank.weekend_exposure_cap.quota_allocator import (
    ExposureQuotaAllocator,
    allocate_largest_remainder,
)


class WeekendExposureCapService:
    """Enforces weekend hot-site exposure caps and exact Hamilton terrain slot conservation."""

    def __init__(self, policy: dict[str, Any] | None = None) -> None:
        full_policy = policy or {}
        cfg = full_policy.get("exposure_quota", {})
        terrain_cfg = full_policy.get("terrain_diversity", {})
        self._allocator = ExposureQuotaAllocator(cfg, terrain_config=terrain_cfg)

    def allocate_weekend_slots(
        self,
        diversity_report: DiversityRerankReport,
        edition_snapshot: InventoryEditionSnapshot,
        target_slots: int | None = None,
    ) -> FinalExposurePlan:
        """Apply impression frequency caps and produce the quota-conserved final ranking page."""
        return self._allocator.build_exposure_plan(
            diversity_report=diversity_report,
            edition_snapshot=edition_snapshot,
            target_slots=target_slots,
        )

    def simulate_hamilton_quotas(
        self,
        total_slots: int,
        target_shares: dict[str, float],
        available_counts: dict[str, int],
    ) -> dict[str, Any]:
        """Compute exact Largest Remainder integer terrain quotas directly."""
        alloc_map, audit_rows = allocate_largest_remainder(
            total_slots=total_slots,
            target_shares=target_shares,
            available_counts=available_counts,
        )
        effective_target = min(max(0, int(total_slots)), sum(max(0, v) for v in available_counts.values()))
        return {
            "requested_slots": total_slots,
            "effective_target_slots": effective_target,
            "allocated_sum": sum(alloc_map.values()),
            "conserved": sum(alloc_map.values()) == effective_target,
            "allocations": alloc_map,
            "audit": [row.to_dict() for row in audit_rows],
        }
