"""Public data contracts for campsite attribute packing."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class RawCampsiteRecord:
    """Raw weekend campsite candidate payload before sanitization and feature packing."""

    site_id: str
    name: str
    terrain: str
    altitude_m: Any
    has_potable_water: bool
    has_power_hookup: bool
    total_pitches: Any
    vacant_pitches: Any
    hours_to_checkin: Any
    historic_booking_rate: Any
    review_score: Any
    review_count: Any
    weekend_impressions: Any
    editorial_scenic_raw: Any
    nearby_drive_affinity_raw: Any
    amenity_tags: tuple[Any, ...]
    hourly_rain_mm: tuple[Any, ...]
    hourly_wind_mps: tuple[Any, ...]
    hazard_signals: tuple[dict[str, Any], ...]

    @classmethod
    def from_mapping(cls, payload: dict[str, Any], fallback_index: int = 0) -> RawCampsiteRecord:
        """Construct a raw record from an untrusted dictionary without raising on dirty values."""
        raw_site_id = str(payload.get("site_id") or f"camp-anon-{fallback_index:03d}").strip()
        raw_name = str(payload.get("name") or raw_site_id).strip()
        raw_terrain = str(payload.get("terrain") or "valley").strip().lower()
        tags = payload.get("amenity_tags")
        rain = payload.get("hourly_rain_mm")
        wind = payload.get("hourly_wind_mps")
        signals = payload.get("hazard_signals")
        return cls(
            site_id=raw_site_id,
            name=raw_name,
            terrain=raw_terrain,
            altitude_m=payload.get("altitude_m"),
            has_potable_water=bool(payload.get("has_potable_water", False)),
            has_power_hookup=bool(payload.get("has_power_hookup", False)),
            total_pitches=payload.get("total_pitches", 0),
            vacant_pitches=payload.get("vacant_pitches", 0),
            hours_to_checkin=payload.get("hours_to_checkin", 24.0),
            historic_booking_rate=payload.get("historic_booking_rate", 0.5),
            review_score=payload.get("review_score", 4.0),
            review_count=payload.get("review_count", 0),
            weekend_impressions=payload.get("weekend_impressions", 0),
            editorial_scenic_raw=payload.get("editorial_scenic_raw", 70.0),
            nearby_drive_affinity_raw=payload.get("nearby_drive_affinity_raw", 0.0),
            amenity_tags=tuple(tags) if isinstance(tags, (list, tuple)) else (),
            hourly_rain_mm=tuple(rain) if isinstance(rain, (list, tuple)) else (),
            hourly_wind_mps=tuple(wind) if isinstance(wind, (list, tuple)) else (),
            hazard_signals=tuple(
                item for item in (signals if isinstance(signals, (list, tuple)) else ())
                if isinstance(item, dict)
            ),
        )


@dataclass(frozen=True)
class PackedCampsiteVector:
    """Normalized, mask-safe campsite feature vector ready for downstream scoring and decay."""

    site_id: str
    name: str
    terrain: str
    altitude_m: float
    total_pitches: int
    vacant_pitches: int
    hours_to_checkin: float
    weekend_impressions: int
    editorial_scenic_raw: float
    nearby_drive_affinity_raw: float
    features: dict[str, float]
    feature_l2_norm: float
    valid_tag_count: int
    valid_forecast_steps: int
    hourly_rain_mm: tuple[float, ...]
    hourly_wind_mps: tuple[float, ...]
    hazard_signals: tuple[dict[str, Any], ...]
    sanitization_flags: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BatchPackSummary:
    """Batch packing output containing per-site vectors and padding/sanitization diagnostics."""

    request_id: str
    vectors: tuple[PackedCampsiteVector, ...]
    batch_max_tag_len: int
    batch_max_forecast_len: int
    empty_batch: bool
    degraded_site_count: int
    warnings: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "site_count": len(self.vectors),
            "batch_max_tag_len": self.batch_max_tag_len,
            "batch_max_forecast_len": self.batch_max_forecast_len,
            "empty_batch": self.empty_batch,
            "degraded_site_count": self.degraded_site_count,
            "warnings": list(self.warnings),
            "vectors": [vec.to_dict() for vec in self.vectors],
        }
