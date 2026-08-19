"""Inter-rater agreement metrics for categorical judgements.

The winner of a pairwise comparison is a nominal label in {"a", "b", "tie"},
so the appropriate agreement statistics are the nominal-scale ones:

* percent agreement          - intuitive but not chance-corrected
* Cohen's kappa              - two fixed raters, chance-corrected
* Fleiss' kappa              - many raters, fixed number per item
* Krippendorff's alpha       - many raters, tolerates missing ratings

Cohen's and Fleiss' kappa are delegated to well-tested library
implementations. Krippendorff's alpha (nominal) is implemented here from the
coincidence-matrix definition so the maths is explicit and unit-tested.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score
from statsmodels.stats.inter_rater import aggregate_raters, fleiss_kappa

LABELS = ("a", "b", "tie")


def _overlap_matrix(comparisons: pd.DataFrame) -> pd.DataFrame:
    """Return an item x annotator table of winners for overlap comparisons only.

    Rows are comparison ids that were judged by more than one annotator;
    columns are annotator ids; cells hold the winner label or NaN when that
    annotator did not judge that item.
    """
    overlap = comparisons[comparisons["is_overlap"]]
    wide = overlap.pivot_table(
        index="comparison_id",
        columns="annotator_id",
        values="winner",
        aggfunc="first",
    )
    # Keep only items with at least two ratings.
    return wide[wide.notna().sum(axis=1) >= 2]


def percent_agreement(comparisons: pd.DataFrame) -> float:
    """Mean pairwise percent agreement across all co-rated items."""
    wide = _overlap_matrix(comparisons)
    agree, total = 0, 0
    for _, row in wide.iterrows():
        labels = [v for v in row.tolist() if isinstance(v, str)]
        for x, y in combinations(labels, 2):
            total += 1
            agree += int(x == y)
    return agree / total if total else float("nan")


def cohen_kappa_pair(comparisons: pd.DataFrame, ann_x: str, ann_y: str) -> float:
    """Cohen's kappa between two annotators over the items they both rated."""
    wide = _overlap_matrix(comparisons)
    if ann_x not in wide.columns or ann_y not in wide.columns:
        return float("nan")
    both = wide[[ann_x, ann_y]].dropna()
    if both.empty:
        return float("nan")
    return float(cohen_kappa_score(both[ann_x], both[ann_y], labels=list(LABELS)))


def pairwise_cohen_matrix(comparisons: pd.DataFrame) -> pd.DataFrame:
    """Symmetric matrix of Cohen's kappa for every annotator pair."""
    wide = _overlap_matrix(comparisons)
    anns = sorted(wide.columns)
    mat = pd.DataFrame(np.eye(len(anns)), index=anns, columns=anns)
    for x, y in combinations(anns, 2):
        k = cohen_kappa_pair(comparisons, x, y)
        mat.loc[x, y] = mat.loc[y, x] = k
    return mat


def fleiss(comparisons: pd.DataFrame) -> float:
    """Fleiss' kappa over items rated by the same number of raters.

    Fleiss' statistic requires a fixed number of ratings per item, so this
    restricts to the modal rater count among overlap items.
    """
    wide = _overlap_matrix(comparisons)
    counts = wide.notna().sum(axis=1)
    if counts.empty:
        return float("nan")
    modal = int(counts.mode().iloc[0])
    subset = wide[counts == modal]
    ratings = [
        [v for v in row.tolist() if isinstance(v, str)]
        for _, row in subset.iterrows()
    ]
    table, _ = aggregate_raters(np.array(ratings))
    return float(fleiss_kappa(table))


def krippendorff_alpha_nominal(comparisons: pd.DataFrame) -> float:
    """Krippendorff's alpha for nominal data, from the coincidence matrix.

    alpha = 1 - D_observed / D_expected, computed over all co-ratings. Unlike
    Fleiss' kappa this handles a variable number of raters per item and is the
    right default when overlap coverage is uneven.
    """
    wide = _overlap_matrix(comparisons)
    labels = list(LABELS)
    idx = {lab: i for i, lab in enumerate(labels)}
    k = len(labels)
    coincidence = np.zeros((k, k), dtype=float)

    for _, row in wide.iterrows():
        vals = [v for v in row.tolist() if isinstance(v, str)]
        m = len(vals)
        if m < 2:
            continue
        # Each ordered pair within the unit contributes 1/(m-1).
        for c in range(m):
            for d in range(m):
                if c == d:
                    continue
                coincidence[idx[vals[c]], idx[vals[d]]] += 1.0 / (m - 1)

    n_total = coincidence.sum()
    if n_total == 0:
        return float("nan")

    marginals = coincidence.sum(axis=1)
    # Observed disagreement: off-diagonal mass (nominal metric).
    observed = n_total - np.trace(coincidence)
    # Expected disagreement under independence.
    expected = (n_total - (marginals ** 2).sum() / (n_total - 1)) \
        if n_total > 1 else 0.0
    # Rescale observed to match the alpha convention.
    d_o = observed / n_total
    d_e = expected / n_total
    if d_e == 0:
        return float("nan")
    return float(1.0 - d_o / d_e)


def agreement_summary(comparisons: pd.DataFrame) -> pd.DataFrame:
    """One-row-per-metric summary table for a quick readout."""
    return pd.DataFrame(
        [
            ("percent_agreement", percent_agreement(comparisons)),
            ("fleiss_kappa", fleiss(comparisons)),
            ("krippendorff_alpha", krippendorff_alpha_nominal(comparisons)),
        ],
        columns=["metric", "value"],
    )
