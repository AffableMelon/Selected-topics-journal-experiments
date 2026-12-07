"""Paired comparisons and charged-evaluation convergence summaries."""

from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.stats import wilcoxon


def paired_wilcoxon(differences):
  """Two-sided signed-rank test on paired differences."""
  differences = np.asarray(differences, dtype=float)
  if differences.size < 2:
    return np.nan
  if np.all(differences == 0):
    return 1.0
  return float(wilcoxon(differences, alternative="two-sided", zero_method="wilcox").pvalue)


def stepwise_trajectory(
    runs: List[Dict[str, Any]],
    x_column: str,
    hold_finished: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
  """Mean and sample SD of last-observed scores, with a fixed cohort of seeds.

  Start only when every seed has a recorded score. Budget curves stop at the
  smallest final budget. Time curves may retain a completed run's final score
  until the last seed finishes, representing the best result already available.
  Use actual change points rather than a sampling grid that could miss a jump.
  """
  traces = []
  for run in runs:
    frame = run["df"][[x_column, "best_so_far_fitness"]]
    frame = frame.sort_values(x_column, kind="stable").drop_duplicates(x_column, keep="last")
    if frame.empty:
      return np.array([]), np.array([]), np.array([])
    x = frame[x_column].to_numpy(dtype=float)
    y = frame["best_so_far_fitness"].to_numpy(dtype=float)
    # Retain boundaries and fitness changes to avoid large flat time grids.
    keep = np.r_[True, y[1:] != y[:-1]]
    keep[-1] = True
    traces.append((x[keep], y[keep]))
  if not traces:
    return np.array([]), np.array([]), np.array([])

  start = max(x[0] for x, _ in traces)
  end = (max if hold_finished else min)(x[-1] for x, _ in traces)
  if start > end:
    return np.array([]), np.array([]), np.array([])
  grid = np.unique(np.concatenate(
      [np.array([start, end])] + [x[(x >= start) & (x <= end)] for x, _ in traces]
  ))
  values = np.array([y[np.searchsorted(x, grid, side="right") - 1] for x, y in traces])
  mean = values.mean(axis=0)
  std = values.std(axis=0, ddof=1) if len(traces) > 1 else np.zeros_like(mean)
  return grid, mean, std
