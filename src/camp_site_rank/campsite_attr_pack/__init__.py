"""M1: Campsite attribute feature packing with mixed-length batch invariance and empty-set safety."""

from __future__ import annotations

from camp_site_rank.campsite_attr_pack.contracts import (
    BatchPackSummary,
    PackedCampsiteVector,
    RawCampsiteRecord,
)
from camp_site_rank.campsite_attr_pack.service import CampsiteAttrPackService

__all__ = [
    "BatchPackSummary",
    "CampsiteAttrPackService",
    "PackedCampsiteVector",
    "RawCampsiteRecord",
]
