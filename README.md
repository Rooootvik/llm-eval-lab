# llm-eval-lab

A small, tested toolkit for analysing **pairwise LLM evaluation data** — the
kind of head-to-head preference judgements produced when human raters compare
two model responses to the same prompt. It answers the two questions that
matter before such data is used to make a decision:

1. **Can we trust the labels?** — inter-rater agreement and per-annotator
   calibration.
2. **What do they say about model quality?** — win rates and a Bradley-Terry
   ranking, validated against ground truth.

The dataset is fully synthetic and generated in-repo, so ground-truth model
strengths and annotator behaviour are known and every estimate can be checked
against them. No proprietary or real evaluation data is used.

## Why this exists

Preference data is noisy. Raters disagree, some favour whichever response they
see first, and aggregate agreement scores hide which rater is the problem. This
toolkit separates the signal (a recoverable model ranking) from the noise
(annotator artefacts) and makes the second measurable rather than anecdotal.

## Results at a glance

Running the analysis on the default synthetic dataset (1,400 comparisons, 2,100
judgements, 4 annotators, 6 models):

| Question | Method | Result |
|---|---|---|
| Do raters agree? | Krippendorff's α (nominal) | **0.20** — only fair |
| Is the ranking recoverable anyway? | Bradley-Terry vs truth | Spearman **1.00**, Pearson **0.999** |
| Which raters are unreliable? | position-bias test + consensus rate | one position-biased rater (p ≈ 2e-7), one noisy rater (lowest consensus) |
| Does removing them help? | α on the same 167 co-rated comparisons | **0.289 → 0.357** |

The headline point is deliberate: **low agreement did not mean the ranking was
meaningless.** Aggregating many noisy pairwise judgements still pins down the
model order. The rater-removal check keeps the comparison set fixed: 183 of the
350 original co-rated comparisons have fewer than two ratings after filtering.
The all-items α is shown for context, not used as the matched baseline.

![Model win rates](reports/figures/win_rates.png)
![Ranking recovery](reports/figures/strength_recovery.png)

## Layout

```
src/llm_eval_lab/
  data.py         synthetic pairwise-comparison generator (ground truth included)
  agreement.py    percent agreement, Cohen's / Fleiss' kappa, Krippendorff's alpha
  ranking.py      win rates with bootstrap CIs, Bradley-Terry MLE, recovery check
  calibration.py  position-bias test, tie rates, consensus agreement, scorecard
  report.py       matplotlib plotting helpers
tests/            known-answer tests for agreement + ranking recovery
scripts/          generate_data.py, run_analysis.py, build_notebook.py
notebooks/        analysis.ipynb (executed, narrated end-to-end walkthrough)
reports/          methodology.md and figures
```

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

python scripts/generate_data.py     # writes data/evaluations.csv
python scripts/run_analysis.py      # prints the readout, saves figures
python -m pytest -q                  # run regression tests
python scripts/build_notebook.py    # re-execute the notebook from source
```

Or use the pieces directly:

```python
from llm_eval_lab import data, agreement, ranking

ds = data.generate()
print(agreement.agreement_summary(ds.comparisons))
print(ranking.bradley_terry(ds.comparisons))
```

## Method notes

* **Agreement metrics** are the nominal-scale ones, because the label
  (`a` / `b` / `tie`) is categorical. Krippendorff's α is the primary statistic
  since annotator overlap is uneven; Fleiss' κ is reported on the modal
  rater-count subset. See [`reports/methodology.md`](reports/methodology.md) for
  the derivation of the α implementation.
* **Bradley-Terry** is fitted by logistic regression on decisive judgements with
  a negligible L2 penalty (approximate MLE). Strengths are centred for
  identifiability. Ties are excluded from the fit and reflected only in the
  descriptive win rates.
* **Position bias** is tested per annotator with a two-proportion z-test of the
  first-shown win rate against 0.5.

## Limitations

The data is synthetic, so absolute numbers are illustrative; the point is the
method, not the values. The Bradley-Terry fit assumes transitivity and no
strong context effects, and ties are handled descriptively rather than with a
Rao-Kupper tie model. These are called out in the methodology writeup.

## License

MIT — see [LICENSE](LICENSE).
