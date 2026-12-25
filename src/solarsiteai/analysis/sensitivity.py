"""Weight sensitivity analysis for Stage 2 AHP suitability.

Evaluates stability of the top-ranked eligible land under:
    - One-at-a-time weight perturbations (removed, x0.5, x1.5, x2.0)
    - Monte Carlo log-normal weight perturbations (default 200 runs)

Overlap with the baseline best set is measured via the Jaccard index (1 = identical, 0 = no overlap).
"""
import numpy as np
import pandas as pd

from solarsiteai.core.suitability import scaled_criteria


def sensitivity_analysis(layers, eligible, weights, top_fraction, n_random=200, seed=42, cfg=None):
    """How stable is the 'best land' set when the weights change? Weights are renormalised to sum to 1 after every change.

    Returns (one_at_a_time_df, summary_dict, selection_frequency_array).
    """
    eligible_b = np.asarray(eligible, dtype=bool)
    scaled = scaled_criteria(layers, eligible_b, cfg=cfg)
    names = list(weights)
    stack = np.stack([scaled[n][eligible_b] for n in names], axis=1)
    base_w = np.array([weights[n] for n in names], dtype=float)
    k = max(1, int(round(top_fraction * len(stack))))

    def best_mask(w):
        w_sum = np.sum(w)
        w = np.asarray(w, dtype=float) / (w_sum if w_sum > 0 else 1.0)
        mask = np.zeros(len(stack), bool)
        mask[np.argsort(stack @ w)[-k:]] = True
        return mask

    base = best_mask(base_w)
    jaccard = lambda m: float((m & base).sum() / max((m | base).sum(), 1))

    rows = []
    for i, n in enumerate(names):
        for factor in (0.0, 0.5, 1.5, 2.0):
            w = base_w.copy()
            w[i] *= factor
            rows.append({
                "criterion": n,
                "weight_change": "removed" if factor == 0 else f"x{factor}",
                "top_area_overlap_jaccard": jaccard(best_mask(w)),
            })
    rng = np.random.default_rng(seed)
    freq, runs = np.zeros(len(stack)), []
    for _ in range(n_random):
        m = best_mask(base_w * rng.lognormal(0, 0.25, len(names)))
        freq += m
        runs.append(jaccard(m))
    summary = {
        "random_weight_runs": n_random,
        "mean_jaccard": float(np.mean(runs)),
        "min_jaccard": float(np.min(runs)),
    }
    return pd.DataFrame(rows), summary, freq / n_random
