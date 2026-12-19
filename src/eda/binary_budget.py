import numpy as np


def _prefix_length(cost, banks, counts, cap, direction):
    low, high = 0, len(banks)
    while low < high:
        middle = (low + high + (direction == 1)) // 2
        updated = counts + direction * np.bincount(banks[:middle], minlength=len(counts))
        feasible = cost(updated) <= cap
        if direction == 1:
            low, high = (middle, high) if feasible else (low, middle - 1)
        else:
            low, high = (low, middle) if feasible else (middle + 1, high)
    return low


def project_binary(mask, layout, priority, cap):
    """Keep at least one unit per bank, then fill until no single addition fits."""
    out = mask.copy()
    banks = layout.bank_ids
    counts = layout.counts(out)
    keep_order = np.argsort(-priority, kind="stable")
    sorted_banks = banks[keep_order]

    empty = counts == 0
    if empty.any():
        _, first = np.unique(sorted_banks, return_index=True)
        chosen = keep_order[first[empty]]
        out[chosen] = 1
        counts[empty] = 1

    if layout.cost(counts) > cap:
        active = keep_order[out[keep_order] == 1]
        _, protected = np.unique(banks[active], return_index=True)
        removable = np.ones(len(active), dtype=bool)
        removable[protected] = False
        candidates = active[removable][::-1]
        n = _prefix_length(layout.cost, banks[candidates], counts, cap, -1)
        removed = candidates[:n]
        out[removed] = 0
        counts -= np.bincount(banks[removed], minlength=len(counts))

    inactive = keep_order[out[keep_order] == 0]
    while inactive.size:
        affordable = layout.addition_costs(counts) <= cap - layout.cost(counts)
        inactive = inactive[affordable[banks[inactive]]]
        if not inactive.size:
            break
        n = _prefix_length(layout.cost, banks[inactive], counts, cap, 1)
        added = inactive[:n]
        out[added] = 1
        counts += np.bincount(banks[added], minlength=len(counts))
        inactive = inactive[n:]
    return out


def min_bank_counts(layout, cap: int, min_ratio: float = 0.05) -> np.ndarray:
    """Compute a feasible hard layer-collapse barrier (>= 1 unit per bank)."""
    widths = np.asarray(layout.widths, dtype=np.int64)
    ratio = max(0.0, float(min_ratio))
    while ratio > 0.0:
        counts = np.minimum(widths, np.maximum(1, np.ceil(widths * ratio).astype(np.int64)))
        if layout.cost(counts) <= cap:
            return counts
        ratio *= 0.5
        if ratio < 1e-4:
            break
    return np.ones_like(widths)


def _removal_savings(layout, counts: np.ndarray) -> np.ndarray:
    """Exact FLOPs saved by removing one active unit from each bank."""
    # addition_costs(c) = fixed_marginal + fan_in @ c; removing 1 unit from bank b
    # reduces self-quadratic terms by an extra fan_in[b, b] compared to adding 1.
    return np.maximum(1, layout.addition_costs(counts) - np.diag(layout.fan_in))


def knapsack_project_binary(
    mask: np.ndarray,
    layout,
    values: np.ndarray,
    cap: int,
    *,
    min_ratio: float = 0.05,
) -> np.ndarray:
    """Project a binary mask via fractional 0-1 Knapsack (value/FLOP) with a hard collapse barrier."""
    out = np.asarray(mask, dtype=np.int32).copy()
    banks = layout.bank_ids
    counts = layout.counts(out)
    pos_values = np.maximum(np.asarray(values, dtype=np.float64), 1e-12)
    barrier = min_bank_counts(layout, cap, min_ratio=min_ratio)

    # 1. Hard layer-collapse barrier: restore highest-value units in any bank below barrier.
    for bank_idx in np.flatnonzero(counts < barrier):
        need = int(barrier[bank_idx] - counts[bank_idx])
        inactive_in_bank = np.flatnonzero((banks == bank_idx) & (out == 0))
        order = inactive_in_bank[np.argsort(-pos_values[inactive_in_bank], kind="stable")]
        chosen = order[:need]
        out[chosen] = 1
        counts[bank_idx] += len(chosen)

    # 2. Over-budget trim: iteratively drop lowest value-per-FLOP-saved units above barrier.
    while layout.cost(counts) > cap:
        savings = _removal_savings(layout, counts)
        # Keep top barrier[b] highest-value active units in each bank protected.
        active = np.flatnonzero(out == 1)
        active_sorted = active[np.argsort(-pos_values[active], kind="stable")]
        protected = np.zeros(len(out), dtype=bool)
        for bank_idx in range(len(barrier)):
            in_bank = active_sorted[banks[active_sorted] == bank_idx]
            protected[in_bank[: int(barrier[bank_idx])]] = True

        removable = active[~protected[active]]
        if not removable.size:
            break
        densities = pos_values[removable] / savings[banks[removable]]
        drop_order = removable[np.argsort(densities, kind="stable")]

        # Remove an adaptive prefix respecting per-bank slack so densities refresh near cap.
        over = layout.cost(counts) - cap
        cum_savings = np.cumsum(savings[banks[drop_order]])
        max_k = int(np.searchsorted(cum_savings, over, side="left")) + 1
        max_k = max(1, min(max_k, len(drop_order), max(1, len(drop_order) // 4)))

        slack = (counts - barrier).copy()
        chosen_drop = []
        for idx in drop_order:
            b = int(banks[idx])
            if slack[b] > 0:
                slack[b] -= 1
                chosen_drop.append(int(idx))
                if len(chosen_drop) >= max_k:
                    break
        if not chosen_drop:
            break
        drop_arr = np.asarray(chosen_drop, dtype=np.int64)
        out[drop_arr] = 0
        counts -= np.bincount(banks[drop_arr], minlength=len(counts))

    # 3. Under-budget 0-1 Knapsack packing: greedily add highest value-per-FLOP-cost units.
    while True:
        remaining_cap = cap - layout.cost(counts)
        if remaining_cap <= 0:
            break
        add_costs = np.maximum(1, layout.addition_costs(counts))
        inactive = np.flatnonzero(out == 0)
        if not inactive.size:
            break
        affordable = add_costs[banks[inactive]] <= remaining_cap
        inactive = inactive[affordable]
        if not inactive.size:
            break
        densities = pos_values[inactive] / add_costs[banks[inactive]]
        pack_order = inactive[np.argsort(-densities, kind="stable")]
        n = _prefix_length(layout.cost, banks[pack_order], counts, cap, 1)
        if n == 0:
            break
        added = pack_order[:n]
        out[added] = 1
        counts += np.bincount(banks[added], minlength=len(counts))

    return out


def budget_swap(mask, layout, cap, rng):
    banks = layout.bank_ids
    counts = layout.counts(mask)
    inactive = np.flatnonzero(mask == 0)
    if not inactive.size:
        return None
    inactive_banks = banks[inactive]
    active = np.flatnonzero(mask == 1)
    for bank in rng.permutation(np.flatnonzero(counts)):
        available = inactive_banks == bank
        if counts[bank] > 1:
            reduced = counts.copy()
            reduced[bank] -= 1
            affordable = layout.addition_costs(reduced) <= cap - layout.cost(reduced)
            available |= affordable[inactive_banks]
        if available.any():
            removed = rng.choice(active[banks[active] == bank])
            added = rng.choice(inactive[available])
            out = mask.copy()
            out[removed], out[added] = 0, 1
            return out
    return None
