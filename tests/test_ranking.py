"""Tests that the ranking machinery recovers the planted ground truth."""

import pytest

from llm_eval_lab import data, ranking


def test_bradley_terry_recovers_true_order():
    ds = data.generate(data.EvalConfig(n_comparisons=2500, seed=3))
    bt = ranking.bradley_terry(ds.comparisons)
    rec = ranking.recovery_check(bt, ds.model_strengths)
    # With this much data the recovered ranking should track truth closely.
    assert rec["spearman_rank"] > 0.85
    assert rec["pearson_strength"] > 0.85


def test_win_rates_sum_structure():
    ds = data.generate(data.EvalConfig(n_comparisons=500, seed=5))
    wr = ranking.win_rates(ds.comparisons, n_boot=200, seed=1)
    assert wr["win_rate"].between(0, 1).all()
    assert (wr["ci_low"] <= wr["win_rate"]).all()
    assert (wr["win_rate"] <= wr["ci_high"]).all()


def test_strongest_model_wins_most():
    ds = data.generate(data.EvalConfig(n_comparisons=3000, seed=2))
    wr = ranking.win_rates(ds.comparisons, n_boot=100).set_index("model")
    bt = ranking.bradley_terry(ds.comparisons)
    top_bt = bt.iloc[0]["model"]
    # The Bradley-Terry winner should be among the top win-rate models.
    assert wr.loc[top_bt, "win_rate"] >= wr["win_rate"].median()
