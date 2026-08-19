"""llm-eval-lab: analysis toolkit for pairwise LLM evaluation data.

Public API:
    data          synthetic dataset generation
    agreement     inter-rater agreement metrics
    ranking       Bradley-Terry ranking and win rates
    calibration   per-annotator bias and calibration diagnostics
"""

from . import agreement, calibration, data, ranking

__all__ = ["data", "agreement", "ranking", "calibration"]
__version__ = "0.1.0"
