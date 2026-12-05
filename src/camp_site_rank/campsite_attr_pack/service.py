"""Service facade for M1 campsite attribute feature packing."""

from __future__ import annotations

from typing import Any

from camp_site_rank.campsite_attr_pack.contracts import (
    BatchPackSummary,
    PackedCampsiteVector,
    RawCampsiteRecord,
)
from camp_site_rank.campsite_attr_pack.feature_packer import CampsiteFeaturePacker


class CampsiteAttrPackService:
    """Orchestrates raw candidate ingestion, mask-safe batch packing, and invariance checks."""

    def __init__(self, policy: dict[str, Any] | None = None) -> None:
        cfg = (policy or {}).get("feature_packing", {})
        self._packer = CampsiteFeaturePacker(cfg)

    def pack_batch(
        self,
        request_id: str,
        raw_candidates: list[dict[str, Any]] | None,
    ) -> BatchPackSummary:
        """Pack a list of raw candidate dictionaries into normalized campsite vectors."""
        safe_list = raw_candidates if isinstance(raw_candidates, list) else []
        records = [
            RawCampsiteRecord.from_mapping(item, fallback_index=idx)
            for idx, item in enumerate(safe_list)
            if isinstance(item, dict)
        ]
        return self._packer.pack_records(request_id=request_id, records=records)

    def pack_single(self, request_id: str, raw_candidate: dict[str, Any]) -> PackedCampsiteVector | None:
        """Pack a single campsite candidate independently (batch size 1)."""
        summary = self.pack_batch(request_id=request_id, raw_candidates=[raw_candidate])
        if not summary.vectors:
            return None
        return summary.vectors[0]

    def verify_single_vs_batch_invariance(
        self,
        request_id: str,
        raw_candidates: list[dict[str, Any]],
        tolerance: float = 1e-9,
    ) -> dict[str, Any]:
        """Verify that every campsite's features match between batch-size-1 and mixed-length batch packing."""
        batch_summary = self.pack_batch(request_id=request_id, raw_candidates=raw_candidates)
        max_abs_diff = 0.0
        mismatches: list[str] = []

        for raw_item, batch_vec in zip(raw_candidates, batch_summary.vectors):
            single_vec = self.pack_single(request_id=f"{request_id}-single", raw_candidate=raw_item)
            if single_vec is None:
                mismatches.append(batch_vec.site_id)
                continue
            for key, b_val in batch_vec.features.items():
                s_val = single_vec.features.get(key, 0.0)
                diff = abs(b_val - s_val)
                if diff > max_abs_diff:
                    max_abs_diff = diff
                if diff > tolerance:
                    mismatches.append(f"{batch_vec.site_id}:{key}")

        return {
            "request_id": request_id,
            "checked_sites": len(batch_summary.vectors),
            "max_abs_diff": max_abs_diff,
            "invariant": len(mismatches) == 0 and max_abs_diff <= tolerance,
            "mismatches": mismatches,
        }
