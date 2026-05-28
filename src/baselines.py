"""Temporal baseline computation for anomaly detection."""

import numpy as np
import pandas as pd
from typing import Dict, Optional


class TemporalBaseline:
    """Compute baselines for each of 168 hour-day combinations in a week.

    For each (hour, dayofweek) pair, maintains a running mean and standard
    deviation from historical data. New observations are scored as the number
    of standard deviations from the expected baseline for that time slot.
    """

    def __init__(self, min_observations: int = 4):
        self.min_observations = min_observations
        self.baselines: Dict[int, Dict[str, float]] = {}

    def fit(self, df: pd.DataFrame, value_col: str = "value") -> "TemporalBaseline":
        """Compute baselines from historical data."""
        df = df.copy()
        if "hour_day" not in df.columns:
            df["hour_day"] = df["timestamp"].dt.hour * 10 + df["timestamp"].dt.dayofweek

        for hd, group in df.groupby("hour_day"):
            values = group[value_col].values
            if len(values) >= self.min_observations:
                self.baselines[hd] = {
                    "mean": float(np.mean(values)),
                    "std": float(max(np.std(values), 1e-6)),
                    "count": len(values),
                    "p25": float(np.percentile(values, 25)),
                    "p75": float(np.percentile(values, 75)),
                }
        return self

    def score(self, value: float, hour_day: int) -> Optional[float]:
        """Return z-score relative to temporal baseline. None if no baseline exists."""
        if hour_day not in self.baselines:
            return None
        bl = self.baselines[hour_day]
        return abs(value - bl["mean"]) / bl["std"]

    def score_series(self, df: pd.DataFrame, value_col: str = "value") -> pd.Series:
        """Score an entire series against baselines."""
        df = df.copy()
        if "hour_day" not in df.columns:
            df["hour_day"] = df["timestamp"].dt.hour * 10 + df["timestamp"].dt.dayofweek

        scores = df.apply(
            lambda row: self.score(row[value_col], row["hour_day"]), axis=1
        )
        return scores

    def get_expected(self, hour_day: int) -> Optional[float]:
        """Get expected value for a given hour-day combination."""
        if hour_day in self.baselines:
            return self.baselines[hour_day]["mean"]
        return None
