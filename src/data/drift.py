"""
Data drift detection using Population Stability Index (PSI) and KS test.
Compares current data distribution against the reference (training) distribution.
"""

import numpy as np
import pandas as pd
import json
import logging
from pathlib import Path
from scipy import stats
from typing import Tuple, Dict

logger = logging.getLogger(__name__)

RAW_DATA_PATH = Path("data/raw/credit_data.csv")
REFERENCE_STATS_PATH = Path("data/reference_stats.json")

NUMERIC_FEATURES = [
    "loan_amnt", "funded_amnt", "int_rate", "annual_inc",
    "dti", "fico_range_low", "fico_range_high", "revol_util",
]
PSI_THRESHOLD = 0.2      # >0.2 = significant drift
KS_P_THRESHOLD = 0.05    # p < 0.05 = distribution shift


def compute_psi(expected: np.ndarray, actual: np.ndarray, buckets: int = 10) -> float:
    """Population Stability Index. 0–0.1 = stable, 0.1–0.2 = moderate, >0.2 = drift."""
    expected = expected[~np.isnan(expected)]
    actual = actual[~np.isnan(actual)]

    breakpoints = np.percentile(expected, np.linspace(0, 100, buckets + 1))
    breakpoints[0] = -np.inf
    breakpoints[-1] = np.inf

    exp_counts = np.histogram(expected, bins=breakpoints)[0]
    act_counts = np.histogram(actual, bins=breakpoints)[0]

    exp_pct = np.where(exp_counts == 0, 1e-4, exp_counts / len(expected))
    act_pct = np.where(act_counts == 0, 1e-4, act_counts / len(actual))

    psi_values = (act_pct - exp_pct) * np.log(act_pct / exp_pct)
    return float(np.sum(psi_values))


class DriftDetector:
    """Detects data drift vs reference statistics saved after initial training."""

    def __init__(self, psi_threshold: float = PSI_THRESHOLD):
        self.psi_threshold = psi_threshold

    def run(self) -> Tuple[float, bool]:
        """
        Returns (drift_score, drifted).
        drift_score is the mean PSI across monitored features.
        """
        current_df = pd.read_csv(RAW_DATA_PATH, low_memory=False)

        if not REFERENCE_STATS_PATH.exists():
            logger.warning("No reference stats found — saving current as reference.")
            self._save_reference(current_df)
            return 0.0, False

        reference = self._load_reference()
        drift_report: Dict[str, float] = {}

        for feature in NUMERIC_FEATURES:
            if feature not in current_df.columns:
                continue
            ref_values = np.array(reference[feature])
            cur_values = current_df[feature].dropna().values

            psi = compute_psi(ref_values, cur_values)
            ks_stat, ks_p = stats.ks_2samp(ref_values, cur_values)

            drift_report[feature] = {
                "psi": round(psi, 4),
                "ks_stat": round(ks_stat, 4),
                "ks_p": round(ks_p, 4),
                "drifted": psi > self.psi_threshold or ks_p < KS_P_THRESHOLD,
            }
            logger.info(
                "%-20s PSI=%.4f  KS_p=%.4f  drift=%s",
                feature, psi, ks_p, drift_report[feature]["drifted"]
            )

        mean_psi = float(np.mean([v["psi"] for v in drift_report.values()]))
        any_drifted = any(v["drifted"] for v in drift_report.values())

        self._save_drift_report(drift_report)
        return mean_psi, any_drifted

    def _save_reference(self, df: pd.DataFrame):
        REFERENCE_STATS_PATH.parent.mkdir(parents=True, exist_ok=True)
        stats_dict = {
            col: df[col].dropna().tolist()
            for col in NUMERIC_FEATURES if col in df.columns
        }
        with open(REFERENCE_STATS_PATH, "w") as f:
            json.dump(stats_dict, f)

    def _load_reference(self) -> dict:
        with open(REFERENCE_STATS_PATH) as f:
            return json.load(f)

    def _save_drift_report(self, report: dict):
        out = Path("data/drift_report.json")
        with open(out, "w") as f:
            json.dump(report, f, indent=2)
        logger.info("Drift report saved → %s", out)
