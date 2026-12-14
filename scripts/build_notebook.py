"""Build and execute notebooks/analysis.ipynb from source cells.

Keeping the notebook under version control as generated-from-source avoids the
usual problem of stale, hand-edited notebooks. Run this whenever the analysis
changes:

    python scripts/build_notebook.py
"""

from pathlib import Path

import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "analysis.ipynb"

md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell

cells = [
    md(
        "# Pairwise LLM evaluation: agreement, ranking, and annotator calibration\n"
        "\n"
        "This notebook works through a realistic question a reviewer of model-"
        "evaluation data has to answer: **do we trust this preference dataset, "
        "and what does it say about model quality?**\n"
        "\n"
        "The data is synthetic (see `llm_eval_lab.data`), so the ground-truth "
        "model strengths and annotator behaviour are known and every estimate "
        "can be checked against them. The workflow is the same one that applies "
        "to real preference data:\n"
        "\n"
        "1. Measure inter-rater agreement.\n"
        "2. Rank models with win rates and a Bradley-Terry model.\n"
        "3. Diagnose annotators individually.\n"
        "4. Show how removing problem raters changes the agreement picture."
    ),
    code(
        "import pandas as pd\n"
        "from llm_eval_lab import data, agreement, ranking, calibration, report\n"
        "\n"
        "ds = data.generate()\n"
        "comps = ds.comparisons\n"
        "print(f'{len(comps):,} judgements across "
        "{comps.comparison_id.nunique():,} comparisons '\n"
        "      f'by {comps.annotator_id.nunique()} annotators')\n"
        "comps.head()"
    ),
    md(
        "## 1. Inter-rater agreement\n"
        "\n"
        "Percent agreement is easy to read but not chance-corrected. For nominal "
        "labels ({a, b, tie}) the defensible statistics are Fleiss' kappa and "
        "Krippendorff's alpha. Values here are modest, which is the honest "
        "starting signal: the pool as a whole is only in fair agreement."
    ),
    code("agreement.agreement_summary(comps)"),
    code(
        "# Pairwise Cohen's kappa exposes *where* the disagreement sits.\n"
        "report.plot_cohen_heatmap(agreement.pairwise_cohen_matrix(comps))"
    ),
    md(
        "## 2. Ranking the models\n"
        "\n"
        "Win rate is descriptive. Bradley-Terry is a model: it fits latent "
        "strengths so that `P(a beats b) = sigmoid(strength_a - strength_b)`, "
        "which corrects for schedule imbalance (who was compared against whom). "
        "Because the data is synthetic we can check the recovered ranking "
        "against the truth."
    ),
    code(
        "wr = ranking.win_rates(comps)\n"
        "report.plot_win_rates(wr)"
    ),
    code(
        "bt = ranking.bradley_terry(comps)\n"
        "rec = ranking.recovery_check(bt, ds.model_strengths)\n"
        "print('Spearman rank corr vs truth:', round(rec['spearman_rank'], 3))\n"
        "print('Pearson strength corr vs truth:', round(rec['pearson_strength'], 3))\n"
        "report.plot_strength_recovery(bt, ds.model_strengths)"
    ),
    md(
        "The ranking is recovered cleanly even though agreement is only fair: "
        "aggregating many noisy pairwise judgements still pins down the ordering. "
        "That is worth stating explicitly, because low agreement is often "
        "misread as 'the rankings are meaningless'."
    ),
    md(
        "## 3. Annotator calibration\n"
        "\n"
        "Aggregate agreement hides individual behaviour. The scorecard combines a "
        "position-bias test (does the rater favour the first-shown response?), "
        "the tie rate, and how often the rater matches consensus on shared items."
    ),
    code(
        "scorecard = calibration.annotator_scorecard(comps)\n"
        "scorecard"
    ),
    code("report.plot_position_bias(scorecard)"),
    md(
        "Two raters stand out: one with a first-shown win rate well above 0.5 "
        "(a significant position artefact) and one with a high tie rate and the "
        "lowest consensus agreement. These are exactly the raters a review pass "
        "would flag."
    ),
    md(
        "## 4. What happens if we drop the problem raters?\n"
        "\n"
        "Removing raters can also remove comparisons from the overlap set. "
        "Report the full baseline for context, then hold comparisons fixed "
        "to see how agreement changes on the same items."
    ),
    code(
        "clean = comps[~comps.annotator_id.isin(['ann_position_biased', 'ann_noisy'])]\n"
        "overlap = comps.loc[comps.is_overlap]\n"
        "retained = clean.loc[clean.is_overlap]\n"
        "retained_counts = retained.groupby('comparison_id').annotator_id.nunique()\n"
        "shared_ids = retained_counts[retained_counts.ge(2)].index\n"
        "matched_all = overlap[overlap.comparison_id.isin(shared_ids)]\n"
        "matched_clean = retained[retained.comparison_id.isin(shared_ids)]\n"
        "subsets = [('All co-rated items', overlap),\n"
        "           ('Shared items: original ratings', matched_all),\n"
        "           ('Shared items: retained ratings', matched_clean)]\n"
        "pd.DataFrame([{'subset': name,\n"
        "               'items': frame.comparison_id.nunique(),\n"
        "               'ratings': len(frame),\n"
        "               'krippendorff_alpha': round(agreement.krippendorff_alpha_nominal(frame), 3)}\n"
        "              for name, frame in subsets])"
    ),
    md(
        "## Takeaways\n"
        "\n"
        "* Fair aggregate agreement, but the ranking is still recovered "
        "essentially perfectly.\n"
        "* Removing two flagged raters raises alpha on the same co-rated items in "
        "this simulation; the full baseline also includes items lost after filtering.\n"
        "* Position bias is a real, testable artefact and is present in one rater "
        "here.\n"
        "\n"
        "The practical recommendation for a pipeline like this: keep the ranking, "
        "retrain or re-weight the two flagged annotators, and enforce response-"
        "order randomisation to neutralise position bias."
    ),
]

nb = nbf.v4.new_notebook()
nb.cells = cells
nb.metadata["kernelspec"] = {
    "display_name": "Python 3", "language": "python", "name": "python3"
}

ep = ExecutePreprocessor(timeout=300, kernel_name="python3")
ep.preprocess(nb, {"metadata": {"path": str(ROOT / "notebooks")}})
OUT.parent.mkdir(exist_ok=True)
nbf.write(nb, OUT)
print(f"Executed and wrote {OUT}")
