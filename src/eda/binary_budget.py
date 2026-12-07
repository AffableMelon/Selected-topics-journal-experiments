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
