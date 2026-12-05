"""Mask-invariant campsite attribute feature packer and dirty-telemetry sanitizer."""

from __future__ import annotations

import math
from typing import Any

from camp_site_rank.campsite_attr_pack.contracts import (
    BatchPackSummary,
    PackedCampsiteVector,
    RawCampsiteRecord,
)

SUPPORTED_TERRAINS = frozenset({"valley", "lakeside", "grassland", "coastal", "woodland"})
DEFAULT_TAG_WEIGHTS: dict[str, float] = {
    "power_hookup": 1.00,
    "potable_water": 1.00,
    "hot_shower": 0.90,
    "rv_pad": 0.80,
    "stargazing": 0.75,
    "pet_friendly": 0.70,
    "fire_pit": 0.75,
    "cell_signal": 0.85,
    "shaded_canopy": 0.72,
    "lake_kayak": 0.78,
}


def _safe_float(
    raw: Any,
    default: float,
    low: float | None,
    high: float | None,
    flag_name: str,
    flags: list[str],
) -> float:
    """Parse an arbitrary value into a bounded finite float, logging sanitization flags."""
    if raw is None or isinstance(raw, bool):
        flags.append(f"{flag_name}_missing")
        return default
    try:
        val = float(raw)
    except (TypeError, ValueError):
        flags.append(f"{flag_name}_unparseable")
        return default
    if not math.isfinite(val):
        flags.append(f"{flag_name}_nonfinite")
        return default
    if low is not None and val < low:
        flags.append(f"{flag_name}_clamped_low")
        val = low
    if high is not None and val > high:
        flags.append(f"{flag_name}_clamped_high")
        val = high
    return val


def _safe_int(
    raw: Any,
    default: int,
    low: int,
    high: int,
    flag_name: str,
    flags: list[str],
) -> int:
    """Parse an arbitrary value into a bounded integer."""
    if raw is None or isinstance(raw, bool):
        flags.append(f"{flag_name}_missing")
        return default
    try:
        num = float(raw)
    except (TypeError, ValueError):
        flags.append(f"{flag_name}_unparseable")
        return default
    if not math.isfinite(num):
        flags.append(f"{flag_name}_nonfinite")
        return default
    ival = int(round(num))
    if ival < low:
        flags.append(f"{flag_name}_clamped_low")
        ival = low
    if ival > high:
        flags.append(f"{flag_name}_clamped_high")
        ival = high
    return ival


def _altitude_comfort_score(altitude_m: float, norm_max_m: float) -> float:
    """Compute comfort curve peaking around 600-1400m and tapering smoothly at extremes."""
    clipped = max(0.0, min(altitude_m, norm_max_m))
    # Comfort bell around 1000m elevation suitable for weekend tent/RV camping
    distance = abs(clipped - 1000.0) / 1600.0
    return max(0.05, min(1.0, math.exp(-0.65 * (distance ** 2))))


def _masked_mean(values: list[float], mask: list[bool], fallback: float) -> float:
    """Compute arithmetic mean strictly over positions where mask[i] is True."""
    total = 0.0
    valid = 0
    for val, is_valid in zip(values, mask):
        if is_valid:
            total += val
            valid += 1
    if valid == 0:
        return fallback
    return total / float(valid)


def _pad_sequence(seq: list[float], target_len: int) -> tuple[list[float], list[bool]]:
    """Pad a per-site numeric sequence to target_len and emit an explicit boolean mask."""
    valid_len = len(seq)
    if target_len <= valid_len:
        return list(seq), [True] * valid_len
    pad_count = target_len - valid_len
    return list(seq) + [0.0] * pad_count, [True] * valid_len + [False] * pad_count


class CampsiteFeaturePacker:
    """Packs variable-length campsite attributes into mask-invariant normalized feature vectors."""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        cfg = config or {}
        self._alt_min = float(cfg.get("altitude_norm_min_m", 0.0))
        self._alt_max = float(cfg.get("altitude_norm_max_m", 3800.0))
        self._default_alt = float(cfg.get("default_altitude_m", 450.0))
        vocab = cfg.get("max_tag_vocab") or list(DEFAULT_TAG_WEIGHTS.keys())
        self._tag_weights = {
            str(tag).strip().lower(): DEFAULT_TAG_WEIGHTS.get(str(tag).strip().lower(), 0.65)
            for tag in vocab
        }

    def _sanitize_tags(self, raw_tags: tuple[Any, ...], flags: list[str]) -> list[float]:
        """Convert raw equipment tag tokens to deduplicated known tag weights."""
        seen: set[str] = set()
        weights: list[float] = []
        for raw_tag in raw_tags:
            token = str(raw_tag or "").strip().lower()
            if not token or token in seen:
                continue
            seen.add(token)
            if token in self._tag_weights:
                weights.append(self._tag_weights[token])
            else:
                flags.append(f"unknown_tag:{token}")
        if not raw_tags:
            flags.append("empty_amenity_tags")
        return weights

    def _sanitize_forecast_series(
        self,
        raw_rain: tuple[Any, ...],
        raw_wind: tuple[Any, ...],
        flags: list[str],
    ) -> tuple[list[float], list[float], list[float]]:
        """Sanitize hourly rainfall and wind series and build per-step dryness scores."""
        horizon = max(len(raw_rain), len(raw_wind))
        if horizon == 0:
            flags.append("empty_forecast_series")
            return [], [], []
        clean_rain: list[float] = []
        clean_wind: list[float] = []
        dryness_steps: list[float] = []
        for idx in range(horizon):
            r_raw = raw_rain[idx] if idx < len(raw_rain) else 0.0
            w_raw = raw_wind[idx] if idx < len(raw_wind) else 0.0
            r_val = _safe_float(r_raw, 0.0, 0.0, 200.0, f"rain_h{idx}", flags)
            w_val = _safe_float(w_raw, 0.0, 0.0, 60.0, f"wind_h{idx}", flags)
            clean_rain.append(r_val)
            clean_wind.append(w_val)
            step_dryness = math.exp(-0.085 * r_val) * math.exp(-0.032 * max(0.0, w_val - 4.0))
            dryness_steps.append(max(0.0, min(1.0, step_dryness)))
        return clean_rain, clean_wind, dryness_steps

    def pack_records(self, request_id: str, records: list[RawCampsiteRecord]) -> BatchPackSummary:
        """Pack a batch of campsite records with strict padding-mask invariance."""
        if not records:
            # explicit empty candidate set safety without division by zero
            return BatchPackSummary(
                request_id=request_id,
                vectors=(),
                batch_max_tag_len=0,
                batch_max_forecast_len=0,
                empty_batch=True,
                degraded_site_count=0,
                warnings=("empty_candidate_batch",),
            )

        staged: list[dict[str, Any]] = []
        max_tag_len = 0
        max_forecast_len = 0

        for record in records:
            flags: list[str] = []
            terrain = record.terrain if record.terrain in SUPPORTED_TERRAINS else "valley"
            if terrain != record.terrain:
                flags.append(f"unknown_terrain:{record.terrain}")

            altitude = _safe_float(
                record.altitude_m, self._default_alt, self._alt_min, self._alt_max, "altitude", flags
            )
            total_pitches = _safe_int(record.total_pitches, 1, 0, 500, "total_pitches", flags)
            vacant_pitches = _safe_int(record.vacant_pitches, 0, 0, max(total_pitches, 0), "vacant_pitches", flags)
            hours_ahead = _safe_float(record.hours_to_checkin, 24.0, 0.5, 336.0, "hours_to_checkin", flags)
            booking_rate = _safe_float(record.historic_booking_rate, 0.5, 0.0, 1.0, "booking_rate", flags)
            review_score = _safe_float(record.review_score, 4.0, 1.0, 5.0, "review_score", flags)
            review_count = _safe_int(record.review_count, 0, 0, 100000, "review_count", flags)
            impressions = _safe_int(record.weekend_impressions, 0, 0, 1000000, "weekend_impressions", flags)
            editorial_raw = _safe_float(record.editorial_scenic_raw, 70.0, 0.0, 100.0, "editorial_raw", flags)
            drive_raw = _safe_float(record.nearby_drive_affinity_raw, 0.0, -20.0, 20.0, "drive_affinity", flags)

            tag_weights = self._sanitize_tags(record.amenity_tags, flags)
            clean_rain, clean_wind, dryness_steps = self._sanitize_forecast_series(
                record.hourly_rain_mm, record.hourly_wind_mps, flags
            )
            max_tag_len = max(max_tag_len, len(tag_weights))
            max_forecast_len = max(max_forecast_len, len(dryness_steps))

            staged.append(
                {
                    "record": record,
                    "terrain": terrain,
                    "altitude": altitude,
                    "total_pitches": total_pitches,
                    "vacant_pitches": vacant_pitches,
                    "hours_ahead": hours_ahead,
                    "booking_rate": booking_rate,
                    "review_score": review_score,
                    "review_count": review_count,
                    "impressions": impressions,
                    "editorial_raw": editorial_raw,
                    "drive_raw": drive_raw,
                    "tag_weights": tag_weights,
                    "clean_rain": clean_rain,
                    "clean_wind": clean_wind,
                    "dryness_steps": dryness_steps,
                    "flags": flags,
                }
            )

        packed_vectors: list[PackedCampsiteVector] = []
        degraded_count = 0
        warnings: list[str] = []

        for item in staged:
            record = item["record"]
            flags = item["flags"]

            # Build batch-padded tensors with explicit masks and apply masked reductions ONLY
            padded_tags, tag_mask = _pad_sequence(item["tag_weights"], max_tag_len)
            padded_dryness, dryness_mask = _pad_sequence(item["dryness_steps"], max_forecast_len)

            valid_tag_count = sum(1 for m in tag_mask if m)
            valid_forecast_steps = sum(1 for m in dryness_mask if m)

            # Amenity density combines masked mean tag utility with coverage over vocabulary
            mean_tag_util = _masked_mean(padded_tags, tag_mask, fallback=0.0)
            vocab_size = max(1, len(self._tag_weights))
            coverage = min(1.0, valid_tag_count / float(vocab_size))
            amenity_density = round(0.55 * mean_tag_util + 0.45 * coverage, 8)

            # Forecast dryness strictly ignores padded trailing zeros via dryness_mask
            forecast_dryness = round(_masked_mean(padded_dryness, dryness_mask, fallback=0.72), 8)

            altitude_comfort = round(_altitude_comfort_score(item["altitude"], self._alt_max), 8)
            water_power_score = round(
                (0.55 if record.has_potable_water else 0.0) + (0.45 if record.has_power_hookup else 0.0),
                8,
            )

            total_p = item["total_pitches"]
            vacant_p = item["vacant_pitches"]
            # guard against zero total_pitches
            vacancy_ratio = round((vacant_p / float(total_p)) if total_p > 0 else 0.0, 8)

            # Bayesian smoothed review trust prevents 1-review sites from saturating
            prior_mean = 4.2
            prior_weight = 25.0
            smoothed_rating = (
                item["review_score"] * item["review_count"] + prior_mean * prior_weight
            ) / (item["review_count"] + prior_weight)
            review_trust = round(max(0.0, min(1.0, (smoothed_rating - 1.0) / 4.0)), 8)

            features = {
                "altitude_comfort": altitude_comfort,
                "water_power_score": water_power_score,
                "amenity_density": amenity_density,
                "vacancy_ratio": vacancy_ratio,
                "historic_booking_rate": round(item["booking_rate"], 8),
                "forecast_dryness": forecast_dryness,
                "review_trust": review_trust,
            }
            l2_norm = round(math.sqrt(sum(v * v for v in features.values())), 8)

            if flags:
                degraded_count += 1

            packed_vectors.append(
                PackedCampsiteVector(
                    site_id=record.site_id,
                    name=record.name,
                    terrain=item["terrain"],
                    altitude_m=round(item["altitude"], 2),
                    total_pitches=total_p,
                    vacant_pitches=vacant_p,
                    hours_to_checkin=round(item["hours_ahead"], 2),
                    weekend_impressions=item["impressions"],
                    editorial_scenic_raw=round(item["editorial_raw"], 4),
                    nearby_drive_affinity_raw=round(item["drive_raw"], 4),
                    features=features,
                    feature_l2_norm=l2_norm,
                    valid_tag_count=valid_tag_count,
                    valid_forecast_steps=valid_forecast_steps,
                    hourly_rain_mm=tuple(round(x, 3) for x in item["clean_rain"]),
                    hourly_wind_mps=tuple(round(x, 3) for x in item["clean_wind"]),
                    hazard_signals=record.hazard_signals,
                    sanitization_flags=tuple(flags),
                )
            )

        if degraded_count > 0:
            warnings.append(f"sanitized_{degraded_count}_degraded_sites")

        return BatchPackSummary(
            request_id=request_id,
            vectors=tuple(packed_vectors),
            batch_max_tag_len=max_tag_len,
            batch_max_forecast_len=max_forecast_len,
            empty_batch=False,
            degraded_site_count=degraded_count,
            warnings=tuple(warnings),
        )
