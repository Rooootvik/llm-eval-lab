# Methodology

This note documents the statistical choices behind `llm-eval-lab` so the
analysis is reproducible and auditable rather than a black box.

## 1. Data-generating process

Each model `m` has a latent strength `theta_m`, drawn `N(0, sigma^2)` and then
centred (the Bradley-Terry scale is only identified up to an additive constant).
For a comparison of models `a` and `b` on task `t`, the decision signal seen by
annotator `j` is

```
signal = reliability_j * (theta_a - theta_b) / (1 + difficulty_t)  ± position_bias_j
```

The sign of the position-bias term depends on which response was shown first.
The winner is drawn as:

* a **tie** with probability `tie_rate_j * (0.5 + exp(-|signal|))`, capped at
  0.6 — ties are more likely when the latent margin is small;
* otherwise `a` with probability `sigmoid(signal)`, else `b`.

Ground-truth strengths and annotator parameters are returned with the data so
every downstream estimate can be validated.

## 2. Agreement statistics

The judgement label is nominal (`a` / `b` / `tie`), so ordinal or interval
statistics do not apply. Three are reported:

* **Percent agreement** — mean pairwise agreement over co-rated items. Reported
  only for intuition; it is not chance-corrected and inflates when one label
  dominates.
* **Fleiss' kappa** — chance-corrected agreement for many raters, but it
  requires a fixed number of ratings per item, so it is computed on the modal
  rater-count subset of overlap items (via `statsmodels`).
* **Krippendorff's alpha (nominal)** — the primary statistic, because it
  tolerates a variable number of raters per item, which matches how overlap is
  actually distributed here.

### Krippendorff's alpha implementation

`alpha = 1 - D_observed / D_expected`, computed from the coincidence matrix `O`.
For each unit with `m` ratings, every ordered pair of ratings within the unit
contributes `1/(m-1)` to the corresponding cell of `O`, so the unit contributes
total coincidence mass `m`. Units with fewer than two ratings contribute nothing.

With `n` the total mass of `O` and `n_c` the marginal for label `c`:

```
D_observed = n - trace(O)
D_expected = (n^2 - sum_c n_c^2) / (n - 1)
alpha      = 1 - (D_observed / n) / (D_expected / n)
```

Known-answer behaviour is unit-tested: perfect agreement gives `alpha = 1`, and
systematic disagreement in the balanced four-item fixture gives `alpha = -0.75`.
When the expected disagreement is zero, alpha is undefined. The rater-removal
comparison holds the item set fixed: both alphas use only comparisons with
at least two retained ratings.

## 3. Ranking

**Win rate** is the share of a model's comparisons that it wins, with ties
counting as 0.5. The 95% interval is a nonparametric bootstrap over comparisons
(resample rows with replacement, recompute, take the 2.5/97.5 percentiles).

**Bradley-Terry** models `P(a beats b) = sigmoid(theta_a - theta_b)`. It is
fitted by logistic regression on decisive judgements: each row is encoded as a
sparse contrast vector (`+1` for model `a`, `-1` for model `b`, zero elsewhere)
with target 1 when `a` wins. A large inverse-regularisation constant makes the
L2 penalty negligible, approximating the maximum-likelihood estimate while
staying numerically stable. Recovered strengths are centred and compared to
ground truth by Spearman (rank) and Pearson (strength) correlation.

Why fit a model at all, rather than trusting win rates? Win rates are
confounded by schedule: a model that happened to face weak opponents looks
better than it is. Bradley-Terry conditions on who played whom and returns a
single coherent ranking.

## 4. Annotator calibration

Aggregate agreement cannot say *which* rater is unreliable. Three per-annotator
diagnostics do:

* **Position bias** — the first-shown win rate should be 0.5 under no bias. A
  two-proportion z-test flags departures. This is the artefact most often missed
  because it is invisible in overall accuracy.
* **Tie rate** — an unusually high tie rate signals a rater leaning on "tie" to
  avoid committing.
* **Consensus agreement** — the share of a rater's overlap judgements that match
  the strict majority of co-raters. Low values isolate the noisiest rater.

## 5. From diagnosis to decision

The diagnostics are only useful if they change what you do. The final step
recomputes Krippendorff's alpha after excluding the position-biased and noisiest
raters; the substantial rise confirms the disagreement was concentrated rather
than diffuse. The corresponding pipeline actions are: keep the ranking,
retrain or re-weight the two flagged annotators, and randomise response order to
neutralise position bias.

## 6. Limitations

* Synthetic data: absolute numbers are illustrative; the method transfers, the
  values do not.
* Bradley-Terry assumes transitivity and no strong context effects.
* Ties are handled descriptively (win rate) and excluded from the model fit,
  rather than modelled explicitly (e.g. Rao-Kupper). Adding a tie model is the
  natural next extension.
