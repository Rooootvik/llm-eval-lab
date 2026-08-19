"""Model ranking from pairwise outcomes.

Two complementary views:

* win_rates      - descriptive: share of comparisons each model wins, with a
                   bootstrap confidence interval. Ties count as half.
* bradley_terry  - a model: fit latent strengths so that
                   P(a beats b) = sigmoid(strength_a - strength_b), giving a
                   single coherent ranking that accounts for who played whom.

Bradley-Terry is fitted by logistic regression on decisive judgements. Ties
are excluded from the model fit (the standard simplification); they are still
reflected in the descriptive win rates.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression


def win_rates(comparisons: pd.DataFrame, n_boot: int = 2000,
              seed: int = 0) -> pd.DataFrame:
    """Per-model win rate with a bootstrap 95% CI (ties = 0.5)."""
    df = comparisons
    models = sorted(set(df["model_a"]) | set(df["model_b"]))
    rng = np.random.default_rng(seed)

    def _rates(frame: pd.DataFrame) -> dict[str, float]:
        wins = {m: 0.0 for m in models}
        games = {m: 0 for m in models}
        for a, b, w in zip(frame["model_a"], frame["model_b"], frame["winner"]):
            games[a] += 1
            games[b] += 1
            if w == "a":
                wins[a] += 1
            elif w == "b":
                wins[b] += 1
            else:  # tie
                wins[a] += 0.5
                wins[b] += 0.5
        return {m: (wins[m] / games[m] if games[m] else np.nan) for m in models}

    point = _rates(df)
    idx = df.index.to_numpy()
    boot = {m: [] for m in models}
    for _ in range(n_boot):
        sample = df.loc[rng.choice(idx, size=len(idx), replace=True)]
        r = _rates(sample)
        for m in models:
            boot[m].append(r[m])

    out = []
    for m in models:
        arr = np.array(boot[m], dtype=float)
        lo, hi = np.nanpercentile(arr, [2.5, 97.5])
        out.append(dict(model=m, win_rate=point[m], ci_low=lo, ci_high=hi))
    return (pd.DataFrame(out)
            .sort_values("win_rate", ascending=False)
            .reset_index(drop=True))


def bradley_terry(comparisons: pd.DataFrame, C: float = 1e4) -> pd.DataFrame:
    """Fit Bradley-Terry strengths via logistic regression.

    Returns a frame of model, bt_strength (centred), and bt_rank. The large
    ``C`` makes the L2 penalty negligible so the fit approximates the maximum
    likelihood estimate while staying numerically stable.
    """
    decisive = comparisons[comparisons["winner"].isin(["a", "b"])]
    models = sorted(set(decisive["model_a"]) | set(decisive["model_b"]))
    col = {m: i for i, m in enumerate(models)}

    X = np.zeros((len(decisive), len(models)))
    y = np.zeros(len(decisive), dtype=int)
    for r, (a, b, w) in enumerate(
        zip(decisive["model_a"], decisive["model_b"], decisive["winner"])
    ):
        X[r, col[a]] += 1.0
        X[r, col[b]] -= 1.0
        y[r] = 1 if w == "a" else 0

    clf = LogisticRegression(fit_intercept=False, C=C, max_iter=5000)
    clf.fit(X, y)
    strength = clf.coef_.ravel()
    strength -= strength.mean()  # identifiability

    out = pd.DataFrame({"model": models, "bt_strength": strength})
    out = out.sort_values("bt_strength", ascending=False).reset_index(drop=True)
    out["bt_rank"] = np.arange(1, len(out) + 1)
    return out


def recovery_check(bt: pd.DataFrame, truth: pd.DataFrame) -> dict:
    """Compare recovered Bradley-Terry ranking to the ground-truth strengths.

    Returns Spearman rank correlation and Pearson correlation of the strength
    estimates. Only meaningful on synthetic data where truth is known.
    """
    from scipy.stats import pearsonr, spearmanr

    merged = bt.merge(truth, on="model")
    sp = spearmanr(merged["bt_strength"], merged["true_strength"]).statistic
    pe = pearsonr(merged["bt_strength"], merged["true_strength"]).statistic
    return {"spearman_rank": float(sp), "pearson_strength": float(pe)}
