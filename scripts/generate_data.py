"""Generate the sample evaluation dataset and write it to data/.

Usage:
    python scripts/generate_data.py
"""

from pathlib import Path

from llm_eval_lab import data

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ds = data.generate()
    out = ROOT / "data"
    out.mkdir(exist_ok=True)
    ds.comparisons.to_csv(out / "evaluations.csv", index=False)
    ds.model_strengths.to_csv(out / "model_strengths_truth.csv", index=False)
    ds.annotators.to_csv(out / "annotators_truth.csv", index=False)
    print(f"Wrote {len(ds.comparisons):,} judgements to {out/'evaluations.csv'}")


if __name__ == "__main__":
    main()
