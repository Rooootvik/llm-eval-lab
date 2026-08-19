"""Run the full analysis and save figures to reports/figures/.

Usage:
    python scripts/run_analysis.py
"""

from pathlib import Path

from llm_eval_lab import agreement, calibration, data, ranking, report

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "reports" / "figures"


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    ds = data.generate()
    comps = ds.comparisons

    print("=" * 60)
    print("PAIRWISE LLM EVALUATION - ANALYSIS READOUT")
    print("=" * 60)
    print(f"{len(comps):,} judgements | {comps.comparison_id.nunique():,} "
          f"comparisons | {comps.annotator_id.nunique()} annotators")

    print("\n[1] Inter-rater agreement")
    print(agreement.agreement_summary(comps).to_string(index=False))

    print("\n[2] Win rates (ties = 0.5)")
    wr = ranking.win_rates(comps)
    print(wr.to_string(index=False))

    print("\n[3] Bradley-Terry ranking vs ground truth")
    bt = ranking.bradley_terry(comps)
    rec = ranking.recovery_check(bt, ds.model_strengths)
    print(bt.to_string(index=False))
    print(f"Spearman rank corr with truth: {rec['spearman_rank']:.3f} | "
          f"Pearson strength corr: {rec['pearson_strength']:.3f}")

    print("\n[4] Annotator scorecard")
    scorecard = calibration.annotator_scorecard(comps)
    print(scorecard.to_string(index=False))

    # Figures
    report.plot_win_rates(wr).savefig(FIG / "win_rates.png", bbox_inches="tight")
    report.plot_strength_recovery(bt, ds.model_strengths).savefig(
        FIG / "strength_recovery.png", bbox_inches="tight")
    report.plot_cohen_heatmap(agreement.pairwise_cohen_matrix(comps)).savefig(
        FIG / "cohen_heatmap.png", bbox_inches="tight")
    report.plot_position_bias(scorecard).savefig(
        FIG / "position_bias.png", bbox_inches="tight")
    print(f"\nSaved 4 figures to {FIG}")


if __name__ == "__main__":
    main()
