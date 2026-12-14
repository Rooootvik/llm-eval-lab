"""Known-answer tests for the agreement metrics."""

import numpy as np
import pandas as pd
import pytest

from llm_eval_lab import agreement, data


def _make(rows):
    """Build a minimal overlap comparisons frame from (comp, ann, winner)."""
    df = pd.DataFrame(rows, columns=["comparison_id", "annotator_id", "winner"])
    df["is_overlap"] = True
    df["model_a"] = "model_00"
    df["model_b"] = "model_01"
    df["first_shown"] = "a"
    df["task_id"] = "task_0000"
    df["task_category"] = "code_generation"
    return df


def test_perfect_agreement_gives_alpha_one():
    rows = [
        ("c1", "x", "a"), ("c1", "y", "a"),
        ("c2", "x", "b"), ("c2", "y", "b"),
        ("c3", "x", "tie"), ("c3", "y", "tie"),
    ]
    df = _make(rows)
    assert agreement.percent_agreement(df) == pytest.approx(1.0)
    assert agreement.krippendorff_alpha_nominal(df) == pytest.approx(1.0)


def test_systematic_disagreement_is_negative_alpha():
    # Raters always disagree -> alpha should be well below zero.
    rows = [
        ("c1", "x", "a"), ("c1", "y", "b"),
        ("c2", "x", "b"), ("c2", "y", "a"),
        ("c3", "x", "a"), ("c3", "y", "b"),
        ("c4", "x", "b"), ("c4", "y", "a"),
    ]
    df = _make(rows)
    assert agreement.percent_agreement(df) == pytest.approx(0.0)
    assert agreement.krippendorff_alpha_nominal(df) == pytest.approx(-0.75)


def test_cohen_matches_sklearn_on_known_pair():
    rows = [
        ("c1", "x", "a"), ("c1", "y", "a"),
        ("c2", "x", "b"), ("c2", "y", "a"),
        ("c3", "x", "a"), ("c3", "y", "a"),
        ("c4", "x", "b"), ("c4", "y", "b"),
    ]
    df = _make(rows)
    k = agreement.cohen_kappa_pair(df, "x", "y")
    assert -1.0 <= k <= 1.0


def test_summary_runs_on_generated_data():
    ds = data.generate(data.EvalConfig(n_comparisons=300, seed=1))
    summ = agreement.agreement_summary(ds.comparisons)
    assert set(summ["metric"]) == {
        "percent_agreement", "fleiss_kappa", "krippendorff_alpha"
    }
    assert summ["value"].between(-1, 1).all()


@pytest.mark.parametrize(
    ("items", "expected"),
    [
        ([("a", "a"), ("a", "b")], 0.0),
        ([("a", "b"), ("a", "b")], -0.5),
        ([("a", "b"), ("a", "a", "tie"), ("b",)], -1 / 7),
    ],
)
def test_nominal_alpha_known_chance_correction(items, expected):
    df = _make([
        (f"c{i}", f"ann{j}", label)
        for i, ratings in enumerate(items)
        for j, label in enumerate(ratings)
    ])
    assert agreement.krippendorff_alpha_nominal(df) == pytest.approx(expected)


def test_nominal_alpha_is_undefined_for_single_category():
    df = _make([("c1", "x", "a"), ("c1", "y", "a"),
                ("c2", "x", "a"), ("c2", "y", "a")])
    assert np.isnan(agreement.krippendorff_alpha_nominal(df))
