"""Annotator-level diagnostics.

Aggregate agreement statistics tell you whether raters agree; they do not tell
you *which* rater is the problem or *why*. These per-annotator diagnostics
surface three common failure modes in preference annotation:

* position bias   - favouring whichever response is shown first, independent of
                    quality. Tested with a two-proportion z-test on the
                    first-shown win rate.
* excessive ties  - leaning on "tie" to avoid committing to a judgement.
* low consensus   - disagreeing with the majority of co-raters on shared items.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm


def position_bias(comparisons: pd.DataFrame) -> pd.DataFrame:
    """Per-annotator tendency to pick the first-shown response.

    For each decisive judgement, records whether the winner was the response
    displayed first. Under no position bias this rate is 0.5; a two-proportion
    z-test against 0.5 gives a p-value.
    """
    df = comparisons[comparisons["winner"].isin(["a", "b"])].copy()
    df["picked_first"] = df["winner"] == df["first_shown"]
    rows = []
    for ann, g in df.groupby("annotator_id"):
        n = len(g)
        p = g["picked_first"].mean()
        se = np.sqrt(0.25 / n) if n else np.nan
        z = (p - 0.5) / se if se else np.nan
        pval = 2 * (1 - norm.cdf(abs(z))) if np.isfinite(z) else np.nan
        rows.append(dict(annotator_id=ann, n_decisive=n,
                         first_win_rate=p, z=z, p_value=pval))
    return (pd.DataFrame(rows)
            .sort_values("first_win_rate", ascending=False)
            .reset_index(drop=True))


def tie_rates(comparisons: pd.DataFrame) -> pd.DataFrame:
    """Per-annotator share of judgements called a tie."""
    rows = []
    for ann, g in comparisons.groupby("annotator_id"):
        rows.append(dict(annotator_id=ann, n=len(g),
                         tie_rate=(g["winner"] == "tie").mean()))
    return (pd.DataFrame(rows)
            .sort_values("tie_rate", ascending=False)
            .reset_index(drop=True))


def consensus_agreement(comparisons: pd.DataFrame) -> pd.DataFrame:
    """How often each annotator matches the majority on co-rated items.

    For every overlap item the majority label among its raters is the
    consensus (ties in the vote are skipped). The score is the share of an
    annotator's overlap judgements that match consensus.
    """
    overlap = comparisons[comparisons["is_overlap"]]
    consensus = {}
    for comp_id, g in overlap.groupby("comparison_id"):
        counts = g["winner"].value_counts()
        if len(counts) and (counts.iloc[0] != counts).any():
            top = counts.idxmax()
            # Require a strict majority (no first-place tie in the vote).
            if (counts == counts.iloc[0]).sum() == 1:
                consensus[comp_id] = top

    rows = []
    for ann, g in overlap.groupby("annotator_id"):
        matches, total = 0, 0
        for comp_id, w in zip(g["comparison_id"], g["winner"]):
            if comp_id in consensus:
                total += 1
                matches += int(w == consensus[comp_id])
        rows.append(dict(annotator_id=ann, n_scored=total,
                         consensus_rate=(matches / total if total else np.nan)))
    return (pd.DataFrame(rows)
            .sort_values("consensus_rate", ascending=True)
            .reset_index(drop=True))


def annotator_scorecard(comparisons: pd.DataFrame) -> pd.DataFrame:
    """Join the three diagnostics into a single reviewable scorecard."""
    pb = position_bias(comparisons)[["annotator_id", "first_win_rate", "p_value"]]
    pb = pb.rename(columns={"p_value": "position_bias_p"})
    tr = tie_rates(comparisons)[["annotator_id", "tie_rate"]]
    ca = consensus_agreement(comparisons)[["annotator_id", "consensus_rate"]]
    return (pb.merge(tr, on="annotator_id")
              .merge(ca, on="annotator_id")
              .sort_values("consensus_rate", ascending=False)
              .reset_index(drop=True))
