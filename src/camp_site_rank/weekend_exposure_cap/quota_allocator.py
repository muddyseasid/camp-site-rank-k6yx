"""Weekend exposure frequency capper and capacity-bounded Largest Remainder quota allocator."""

from __future__ import annotations

import math
from typing import Any

from camp_site_rank.pitch_vacancy_guard.contracts import InventoryEditionSnapshot
from camp_site_rank.terrain_diversity_opt import measure_window_diversity
from camp_site_rank.terrain_diversity_opt.contracts import (
    DiversityRerankReport,
    RankedCampsiteCandidate,
)
from camp_site_rank.weekend_exposure_cap.contracts import (
    FinalCampsiteSlot,
    FinalExposurePlan,
    TerrainQuotaAllocation,
)

DEFAULT_TERRAIN_SHARES: dict[str, float] = {
    "valley": 0.24,
    "lakeside": 0.24,
    "grassland": 0.18,
    "coastal": 0.14,
    "woodland": 0.20,
}


def allocate_largest_remainder(
    total_slots: int,
    target_shares: dict[str, float],
    available_counts: dict[str, int],
) -> tuple[dict[str, int], list[TerrainQuotaAllocation]]:
    """Allocate integer terrain slots via Hamilton Largest Remainder Method with capacity caps."""
    active_terrains = sorted(t for t, cap in available_counts.items() if cap > 0)
    total_available = sum(available_counts[t] for t in active_terrains)
    effective_target = max(0, min(int(total_slots), total_available))

    if effective_target == 0 or not active_terrains:
        empty_allocs = [
            TerrainQuotaAllocation(
                terrain=t,
                target_share=round(float(target_shares.get(t, 0.0)), 6),
                available_candidates=int(available_counts.get(t, 0)),
                exact_fractional_quota=0.0,
                allocated_slots=0,
                remainder=0.0,
            )
            for t in sorted(set(target_shares) | set(available_counts))
        ]
        return {t: 0 for t in active_terrains}, empty_allocs

    # Normalize shares strictly across terrains that have at least one eligible candidate
    raw_weights: dict[str, float] = {}
    for terr in active_terrains:
        w = max(0.0, float(target_shares.get(terr, 0.0)))
        raw_weights[terr] = w
    if sum(raw_weights.values()) <= 0.0:
        for terr in active_terrains:
            raw_weights[terr] = 1.0

    # Iterative water-filling + Hamilton apportionment guarantees capacity bounds and exact conservation
    allocated: dict[str, int] = {terr: 0 for terr in active_terrains}
    exact_map: dict[str, float] = {terr: 0.0 for terr in active_terrains}
    remainder_map: dict[str, float] = {terr: 0.0 for terr in active_terrains}
    remaining_slots = effective_target
    uncapped = list(active_terrains)

    while remaining_slots > 0 and uncapped:
        weight_sum = sum(raw_weights[t] for t in uncapped)
        if weight_sum <= 0.0:
            weight_sum = float(len(uncapped))
            norm_shares = {t: 1.0 / weight_sum for t in uncapped}
        else:
            norm_shares = {t: raw_weights[t] / weight_sum for t in uncapped}

        round_exact = {t: remaining_slots * norm_shares[t] for t in uncapped}
        newly_capped: list[str] = []
        for t in uncapped:
            room = available_counts[t] - allocated[t]
            if round_exact[t] >= float(room) - 1e-12:
                newly_capped.append(t)

        if newly_capped:
            for t in newly_capped:
                room = available_counts[t] - allocated[t]
                allocated[t] += room
                exact_map[t] = float(allocated[t])
                remainder_map[t] = 0.0
                remaining_slots -= room
            uncapped = [t for t in uncapped if t not in newly_capped]
            continue

        # No terrain hits its capacity ceiling; apply exact Largest Remainder Method
        floors: dict[str, int] = {}
        remainders: dict[str, float] = {}
        for t in uncapped:
            exact_val = round_exact[t]
            fl = math.floor(exact_val + 1e-12)
            room = available_counts[t] - allocated[t]
            fl = min(fl, room)
            floors[t] = fl
            remainders[t] = max(0.0, exact_val - float(fl))
            exact_map[t] = allocated[t] + exact_val
            remainder_map[t] = remainders[t]

        floor_total = sum(floors.values())
        leftover = remaining_slots - floor_total
        for t in uncapped:
            allocated[t] += floors[t]

        # Deterministic tie-breaking: higher remainder first, then higher share, then terrain name
        ranked_for_extra = sorted(
            uncapped,
            key=lambda t: (-round(remainders[t], 12), -round(norm_shares[t], 12), t),
        )
        for t in ranked_for_extra:
            if leftover <= 0:
                break
            if allocated[t] < available_counts[t]:
                allocated[t] += 1
                leftover -= 1
        remaining_slots = leftover
        break

    # Safety conservation invariant check
    assert sum(allocated.values()) == effective_target, (
        f"Quota conservation violated: {sum(allocated.values())} != {effective_target}"
    )

    all_terrains = sorted(set(target_shares) | set(available_counts))
    total_raw_share = sum(max(0.0, float(target_shares.get(t, 0.0))) for t in all_terrains) or 1.0
    audit_rows = [
        TerrainQuotaAllocation(
            terrain=t,
            target_share=round(max(0.0, float(target_shares.get(t, 0.0))) / total_raw_share, 6),
            available_candidates=int(available_counts.get(t, 0)),
            exact_fractional_quota=round(exact_map.get(t, 0.0), 6),
            allocated_slots=int(allocated.get(t, 0)),
            remainder=round(remainder_map.get(t, 0.0), 6),
        )
        for t in all_terrains
    ]
    return allocated, audit_rows


class ExposureQuotaAllocator:
    """Applies weekend campsite impression capping and quota-conserved terrain page assembly."""

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        terrain_config: dict[str, Any] | None = None,
    ) -> None:
        cfg = config or {}
        terr_cfg = terrain_config or {}
        self._default_slots = max(1, int(cfg.get("default_page_slots", 10)))
        self._impression_cap = max(1, int(cfg.get("weekend_site_impression_cap", 1200)))
        self._soft_ratio = max(0.1, min(0.99, float(cfg.get("soft_throttle_ratio", 0.75))))
        # Post-cap final assembly must re-satisfy the same sliding-window contract as M4 fine ranking
        self._window_size = max(2, int(terr_cfg.get("window_size", 4)))
        self._min_distinct = max(1, int(terr_cfg.get("min_distinct_per_window", 3)))
        self._max_consecutive = max(1, int(terr_cfg.get("max_consecutive_same_terrain", 1)))
        raw_shares = cfg.get("terrain_target_shares")
        if isinstance(raw_shares, dict) and raw_shares:
            self._shares = {str(k).strip().lower(): max(0.0, float(v)) for k, v in raw_shares.items()}
        else:
            self._shares = dict(DEFAULT_TERRAIN_SHARES)

    def _throttle_factor(self, impressions: int) -> tuple[bool, float]:
        """Return (is_hard_capped, multiplier) for weekend campsite impression pacing."""
        if impressions >= self._impression_cap:
            return True, 0.0
        soft_start = self._impression_cap * self._soft_ratio
        if float(impressions) <= soft_start:
            return False, 1.0
        span = max(1.0, float(self._impression_cap) - soft_start)
        excess_ratio = (float(impressions) - soft_start) / span
        # Smooth linear throttle from 1.0 down to 0.72 as impressions approach cap
        factor = max(0.72, 1.0 - 0.28 * excess_ratio)
        return False, round(factor, 6)

    def _terminal_window_valid(self, full_sequence: tuple[str, ...]) -> bool:
        """Check the final sliding window against the configured floor (no future slots remain)."""
        if len(full_sequence) < self._window_size:
            return True
        window = list(full_sequence[-self._window_size :])
        page_distinct = len(set(full_sequence))
        required = min(self._min_distinct, page_distinct, self._window_size)
        return len(set(window)) >= required

    def _sequence_still_feasible(
        self,
        ordered_terrains: list[str],
        remaining_terrains: tuple[str, ...],
        budget: list[int] | None = None,
    ) -> bool:
        """Backtracking look-ahead: prove some completion of ``remaining_terrains`` keeps all windows valid.

        Greedy myopia can paint the assembler into a corner where the final four slots are forced
        into an alternating two-terrain pattern. The one-step feasibility test only fires when a
        window closes, so it cannot see a bad terminal window coming; this memoized search instead
        verifies each newly closing window incrementally (constant work per node) and validates the
        terminal window's configured floor at the leaf, guaranteeing the chosen next terrain leaves
        at least one completion satisfying the full 4-slot/3-terrain contract.

        Memoization keys on terrain counts plus the trailing window prefix, so interchangeable
        candidates of the same terrain collapse into one state. A shared node budget caps total
        backtracking work for an entire page assembly; once exhausted the caller switches to the
        deterministic max-remainder interleaving fallback.
        """
        remaining_counts: dict[str, int] = {}
        for terr in remaining_terrains:
            remaining_counts[terr] = remaining_counts.get(terr, 0) + 1
        local_budget = budget if budget is not None else [4000]
        memo: set[tuple[object, ...]] = set()

        def search(prefix: tuple[str, ...], counts: tuple[tuple[str, int], ...]) -> bool:
            if local_budget[0] <= 0:
                return False
            local_budget[0] -= 1
            if len(prefix) >= 2:
                # Consecutive cap applies from the second slot onward, even before a window closes
                tail_run = 1
                for k in range(len(prefix) - 2, -1, -1):
                    if prefix[k] == prefix[-1]:
                        tail_run += 1
                    else:
                        break
                if tail_run > self._max_consecutive:
                    return False
            if len(prefix) >= self._window_size:
                closing = prefix[-self._window_size :]
                prefix_terr = closing[:-1]
                future_terr = {terr for terr, cnt in counts if cnt > 0}
                reachable = set(prefix_terr) | future_terr
                required = min(self._min_distinct, len(reachable), self._window_size)
                if len(set(closing)) < required:
                    return False
            if not any(cnt > 0 for _, cnt in counts):
                return self._terminal_window_valid(prefix)
            tail = prefix[-(self._window_size - 1) :]
            key = (tail, counts)
            if key in memo:
                return False
            for idx, (terr, cnt) in enumerate(counts):
                if cnt <= 0:
                    continue
                next_counts_list = list(counts)
                next_counts_list[idx] = (terr, cnt - 1)
                if search(prefix + (terr,), tuple(next_counts_list)):
                    return True
            memo.add(key)
            return False

        initial_counts = tuple(sorted(remaining_counts.items()))
        return search(tuple(ordered_terrains), initial_counts)

    def _interleave_max_remainder(
        self,
        remaining: list[tuple[RankedCampsiteCandidate, float, float]],
        last_terrain: str | None,
    ) -> tuple[RankedCampsiteCandidate, float, float] | None:
        """Deterministic fallback: highest remaining-count terrain (then score), never adjacent-equal.

        Consuming the most abundant terrain first is the classic rearrangement that avoids forcing
        adjacent duplicates when a terrain holds more than half the residual slots.
        """
        terrain_counts: dict[str, int] = {}
        for entry in remaining:
            terrain_counts[entry[0].terrain] = terrain_counts.get(entry[0].terrain, 0) + 1
        candidates = [entry for entry in remaining if entry[0].terrain != last_terrain]
        if not candidates:
            # Only the last terrain remains: an adjacent duplicate is unavoidable, return it
            return remaining[0] if remaining else None
        candidates.sort(
            key=lambda entry: (
                -terrain_counts[entry[0].terrain],
                -entry[2],
                entry[0].rank,
                entry[0].site_id,
            )
        )
        return candidates[0]

    def _assemble_window_aware(
        self,
        picked_items: list[tuple[RankedCampsiteCandidate, float, float]],
    ) -> list[tuple[RankedCampsiteCandidate, float, float]]:
        """Re-assemble quota-picked campsites so the final page re-satisfies the 4-slot/3-terrain window.

        Capping removes viral top entries and invalidates the pre-cap M4 ordering, so the final
        sequence is rebuilt from the post-cap eligible pool. Per-terrain Hamilton quotas are already
        fixed by ``picked_items``; this routine only reorders, never adds or removes entries. Each
        next slot is the highest post-cap score candidate (then pre-cap rank, then site id) whose
        choice leaves a look-ahead-provable valid completion. If the shared backtracking budget is
        exhausted, assembly deterministically switches to max-remainder terrain interleaving, which
        still guarantees no adjacent duplicate terrains.
        """
        remaining = sorted(
            picked_items,
            key=lambda entry: (-entry[2], entry[0].rank, entry[0].site_id),
        )
        budget = [20000]
        ordered: list[tuple[RankedCampsiteCandidate, float, float]] = []
        ordered_terrains: list[str] = []
        fallback_mode = False
        while remaining:
            chosen: tuple[RankedCampsiteCandidate, float, float] | None = None
            if not fallback_mode:
                viable: list[tuple[RankedCampsiteCandidate, float, float]] = []
                for entry in remaining:
                    terr = entry[0].terrain
                    rest_terrains = tuple(
                        e[0].terrain for e in remaining if e[0].site_id != entry[0].site_id
                    )
                    if self._sequence_still_feasible(
                        ordered_terrains + [terr], rest_terrains, budget
                    ):
                        viable.append(entry)
                if viable:
                    chosen = viable[0]
                else:
                    # Either the shared budget is exhausted or the residual multiset admits no fully
                    # valid completion: switch to deterministic max-remainder interleaving to spread
                    # terrains as evenly as the hard quota counts allow.
                    fallback_mode = True
            if chosen is None:
                chosen = self._interleave_max_remainder(
                    remaining, ordered_terrains[-1] if ordered_terrains else None
                )
            assert chosen is not None
            ordered.append(chosen)
            ordered_terrains.append(chosen[0].terrain)
            remaining = [entry for entry in remaining if entry[0].site_id != chosen[0].site_id]
        return ordered

    def build_exposure_plan(
        self,
        diversity_report: DiversityRerankReport,
        edition_snapshot: InventoryEditionSnapshot,
        target_slots: int | None = None,
    ) -> FinalExposurePlan:
        """Apply frequency caps, allocate exact terrain quotas, and assemble final page slots."""
        requested = max(0, int(target_slots if target_slots is not None else self._default_slots))
        capped_ids: list[str] = []
        throttled_ids: list[str] = []
        blocked_ids = set(diversity_report.blocked_excluded_ids)
        abstained_ids = set(diversity_report.abstained_excluded_ids)

        eligible_by_terrain: dict[str, list[tuple[RankedCampsiteCandidate, float, float]]] = {}

        for cand in diversity_report.ranked_candidates:
            # Re-verify authoritative M5 WAL edition block status
            wal_snap = edition_snapshot.snapshots.get(cand.site_id)
            if wal_snap is not None and wal_snap.hard_blocked:
                blocked_ids.add(cand.site_id)
                continue

            is_capped, factor = self._throttle_factor(cand.weekend_impressions)
            if is_capped:
                capped_ids.append(cand.site_id)
                continue
            if factor < 1.0:
                throttled_ids.append(cand.site_id)

            final_score = round(cand.diversity_adjusted_score * factor, 6)
            eligible_by_terrain.setdefault(cand.terrain, []).append((cand, factor, final_score))

        for terr in eligible_by_terrain:
            eligible_by_terrain[terr].sort(
                key=lambda entry: (-entry[2], entry[0].rank, entry[0].site_id)
            )

        available_counts = {terr: len(items) for terr, items in eligible_by_terrain.items()}
        effective_target = min(requested, sum(available_counts.values()))

        # Largest Remainder exact integer quota allocation
        quota_map, quota_audit = allocate_largest_remainder(
            total_slots=effective_target,
            target_shares=self._shares,
            available_counts=available_counts,
        )

        picked: list[tuple[RankedCampsiteCandidate, float, float]] = []
        for terr, slot_quota in sorted(quota_map.items()):
            if slot_quota <= 0:
                continue
            picked.extend(eligible_by_terrain.get(terr, [])[:slot_quota])

        # The pre-cap fine-rank ordering is invalid once viral entries are throttled away: rebuild
        # the final sequence over the post-cap pool so every 4-slot window covers >= 3 terrains.
        interleaved = self._assemble_window_aware(picked)
        final_slots = tuple(
            FinalCampsiteSlot(
                final_rank=pos,
                site_id=cand.site_id,
                name=cand.name,
                terrain=cand.terrain,
                state_edition=edition_snapshot.state_edition,
                vacant_pitches=cand.vacant_pitches,
                weekend_impressions=cand.weekend_impressions,
                exposure_throttle_factor=factor,
                diversity_adjusted_score=cand.diversity_adjusted_score,
                final_exposure_score=final_score,
                booking_probability=cand.booking_probability,
                net_weather_vacancy_score=cand.net_weather_vacancy_score,
                alert_level=cand.alert_level,
            )
            for pos, (cand, factor, final_score) in enumerate(interleaved, start=1)
        )

        conserved = (
            sum(quota_map.values()) == effective_target
            and len(final_slots) == effective_target
        )

        ordered_terrains = [slot.terrain for slot in final_slots]
        obs_max_consec, obs_min_distinct = measure_window_diversity(
            ordered_terrains, self._window_size
        )
        total_distinct = len(set(ordered_terrains))
        # Evaluate each completed window: non-terminal floors come from M4's remaining-pool-union-
        # prefix reachability, while the terminal window must meet the configured distinct floor
        # outright because no later slots can repair its composition.
        eff_window = min(self._window_size, len(ordered_terrains))
        page_distinct = len(set(ordered_terrains))
        window_floor_ok = True
        if ordered_terrains:
            for start in range(0, len(ordered_terrains) - eff_window + 1):
                window = ordered_terrains[start : start + eff_window]
                is_terminal = start + eff_window == len(ordered_terrains)
                if is_terminal:
                    required = min(self._min_distinct, page_distinct, eff_window)
                else:
                    prefix = ordered_terrains[start : start + eff_window - 1]
                    future_slots = ordered_terrains[start + eff_window :]
                    reachable = set(prefix) | set(future_slots)
                    required = min(self._min_distinct, len(reachable), eff_window)
                if len(set(window)) < required:
                    window_floor_ok = False
                    break
        window_satisfied = (
            not ordered_terrains
            or ((obs_max_consec <= self._max_consecutive or total_distinct <= 1) and window_floor_ok)
        )
        # Pre-cap M4 conclusions are invalidated when M6's own gating removes entries (hard cap or
        # a fresh WAL block), so the window-aware rebuild above is the authoritative final order.
        post_cap_rerank_applied = bool(capped_ids) or any(
            sid not in set(diversity_report.blocked_excluded_ids) for sid in blocked_ids
        )

        return FinalExposurePlan(
            request_id=diversity_report.request_id,
            state_edition=edition_snapshot.state_edition,
            requested_slots=requested,
            effective_target_slots=effective_target,
            final_slots=final_slots,
            terrain_quotas=tuple(quota_audit),
            quota_sum_conserved=conserved,
            exposure_capped_ids=tuple(sorted(capped_ids)),
            soft_throttled_ids=tuple(sorted(throttled_ids)),
            blocked_excluded_ids=tuple(sorted(blocked_ids)),
            abstained_excluded_ids=tuple(sorted(abstained_ids)),
            window_size=self._window_size,
            min_distinct_per_window=self._min_distinct,
            max_consecutive_same_terrain=self._max_consecutive,
            observed_max_consecutive=obs_max_consec,
            observed_min_window_distinct=obs_min_distinct,
            window_diversity_satisfied=window_satisfied,
            post_cap_rerank_applied=post_cap_rerank_applied,
        )
