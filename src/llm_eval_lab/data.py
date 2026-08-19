"""Synthetic data generator for pairwise LLM evaluations.

The generator produces a tidy table of head-to-head model comparisons that
mimics the structure of a real preference-annotation pipeline: several models
of differing (latent) quality are judged by several annotators of differing
reliability, across tasks of differing difficulty. A configurable subset of
comparisons is rated by more than one annotator so that inter-rater agreement
can be measured.

Ground-truth model strengths and annotator parameters are returned alongside
the observations so that recovered estimates can be validated against the
values used to simulate the data. No real evaluation data is used anywhere.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import pandas as pd

CATEGORIES = ("code_generation", "code_review", "refactor", "debugging", "docs")


def _sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-x))


@dataclass
class Annotator:
    """A synthetic rater.

    reliability   Higher is better. Scales the decision signal; low values make
                  the annotator noisier and closer to random.
    position_bias Log-odds nudge toward whichever response is shown first.
                  Used to plant a detectable ordering artefact.
    tie_rate      Baseline propensity to call a comparison a tie.
    """

    annotator_id: str
    reliability: float = 1.0
    position_bias: float = 0.0
    tie_rate: float = 0.10


@dataclass
class EvalConfig:
    n_models: int = 6
    n_tasks: int = 220
    n_comparisons: int = 1400
    overlap_fraction: float = 0.25  # share of comparisons rated by >1 annotator
    raters_per_overlap: int = 3
    strength_spread: float = 1.6    # std of latent model strengths (logit units)
    seed: int = 7
    annotators: Sequence[Annotator] = field(default_factory=lambda: (
        Annotator("ann_reliable", reliability=2.4, position_bias=0.00, tie_rate=0.05),
        Annotator("ann_average", reliability=1.8, position_bias=0.05, tie_rate=0.08),
        Annotator("ann_noisy", reliability=0.5, position_bias=0.10, tie_rate=0.17),
        Annotator("ann_position_biased", reliability=1.4, position_bias=0.90, tie_rate=0.07),
    ))


@dataclass
class EvalDataset:
    comparisons: pd.DataFrame
    model_strengths: pd.DataFrame      # ground-truth latent strengths
    annotators: pd.DataFrame           # ground-truth annotator parameters
    config: EvalConfig


def generate(config: EvalConfig | None = None) -> EvalDataset:
    """Simulate a pairwise-evaluation dataset.

    Returns an :class:`EvalDataset` whose ``comparisons`` frame has one row per
    (comparison, annotator) judgement with columns:

        comparison_id, task_id, task_category, model_a, model_b,
        first_shown, annotator_id, winner  (one of {"a", "b", "tie"}),
        is_overlap
    """
    cfg = config or EvalConfig()
    rng = np.random.default_rng(cfg.seed)

    models = [f"model_{i:02d}" for i in range(cfg.n_models)]
    strengths = rng.normal(0.0, cfg.strength_spread, size=cfg.n_models)
    strengths -= strengths.mean()  # identifiability: centre the scale
    strength_by_model = dict(zip(models, strengths))

    task_ids = [f"task_{i:04d}" for i in range(cfg.n_tasks)]
    task_category = {t: CATEGORIES[rng.integers(len(CATEGORIES))] for t in task_ids}
    # Difficulty inflates decision noise for a task (>=0).
    task_difficulty = {t: float(rng.gamma(1.5, 0.20)) for t in task_ids}

    annotators = list(cfg.annotators)
    ann_ids = [a.annotator_id for a in annotators]
    ann_by_id = {a.annotator_id: a for a in annotators}

    n_overlap = int(round(cfg.n_comparisons * cfg.overlap_fraction))
    rows: list[dict] = []

    for c in range(cfg.n_comparisons):
        comp_id = f"cmp_{c:05d}"
        a_model, b_model = rng.choice(models, size=2, replace=False)
        task = task_ids[rng.integers(cfg.n_tasks)]
        difficulty = task_difficulty[task]
        # Which response is displayed first (position that bias attaches to).
        first_is_a = bool(rng.integers(2))
        first_shown = "a" if first_is_a else "b"

        margin = strength_by_model[a_model] - strength_by_model[b_model]

        is_overlap = c < n_overlap
        if is_overlap:
            raters = list(rng.choice(ann_ids, size=cfg.raters_per_overlap, replace=False))
        else:
            raters = [ann_ids[rng.integers(len(ann_ids))]]

        for ann_id in raters:
            ann = ann_by_id[ann_id]
            noise_scale = 1.0 + difficulty
            signal = ann.reliability * margin / noise_scale
            # Position bias pushes the log-odds toward the first-shown response.
            if first_is_a:
                signal += ann.position_bias
            else:
                signal -= ann.position_bias

            p_a = _sigmoid(signal)
            # Ties are more likely when the latent margin is small.
            closeness = float(np.exp(-abs(signal)))
            p_tie = min(0.6, ann.tie_rate * (0.5 + closeness))
            u = rng.random()
            if u < p_tie:
                winner = "tie"
            else:
                winner = "a" if rng.random() < p_a else "b"

            rows.append(dict(
                comparison_id=comp_id,
                task_id=task,
                task_category=task_category[task],
                model_a=a_model,
                model_b=b_model,
                first_shown=first_shown,
                annotator_id=ann_id,
                winner=winner,
                is_overlap=is_overlap,
            ))

    comparisons = pd.DataFrame(rows)

    model_strengths = (
        pd.DataFrame({"model": models, "true_strength": strengths})
        .sort_values("true_strength", ascending=False)
        .reset_index(drop=True)
    )
    ann_frame = pd.DataFrame([
        dict(annotator_id=a.annotator_id, reliability=a.reliability,
             position_bias=a.position_bias, tie_rate=a.tie_rate)
        for a in annotators
    ])

    return EvalDataset(
        comparisons=comparisons,
        model_strengths=model_strengths,
        annotators=ann_frame,
        config=cfg,
    )


if __name__ == "__main__":  # pragma: no cover
    ds = generate()
    print(ds.comparisons.head())
    print(f"\n{len(ds.comparisons):,} judgements over "
          f"{ds.comparisons.comparison_id.nunique():,} comparisons")
    print(f"overlap judgements: {int(ds.comparisons.is_overlap.sum()):,}")
