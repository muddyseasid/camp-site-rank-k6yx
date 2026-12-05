"""M4: Multi-channel heterogeneous score calibration and sliding-window terrain diversity reranker."""

from __future__ import annotations

from camp_site_rank.terrain_diversity_opt.contracts import (
    ChannelScaleStats,
    DiversityRerankReport,
    RankedCampsiteCandidate,
)
from camp_site_rank.terrain_diversity_opt.diversity_solver import measure_window_diversity
from camp_site_rank.terrain_diversity_opt.service import TerrainDiversityOptService

__all__ = [
    "ChannelScaleStats",
    "DiversityRerankReport",
    "RankedCampsiteCandidate",
    "TerrainDiversityOptService",
    "measure_window_diversity",
]
