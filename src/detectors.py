"""Anomaly detection algorithms."""

import numpy as np
import pandas as pd
from typing import List, Optional
from src.baselines import TemporalBaseline


class TemporalBaselineDetector:
    """Detect anomalies using temporal baselines (168 hour-day combinations).

    Each hour-day slot gets its own mean/std baseline. Anomalies are points
    that deviate beyond threshold_sigma standard deviations from their
    time-specific baseline.
    """

    def __init__(
        self,
        seasonality_hours: int = 168,
        threshold_sigma: float = 2.5,
        min_baseline_days: int = 14,
    ):
        self.seasonality_hours = seasonality_hours
        self.threshold_sigma = threshold_sigma
        self.min_baseline_days = min_baseline_days
        self.baseline = TemporalBaseline(min_observations=min_baseline_days)

    def fit(self, df: pd.DataFrame, value_col: str = "value") -> "TemporalBaselineDetector":
        self.baseline.fit(df, value_col=value_col)
        return self

    def detect(self, df: pd.DataFrame, value_col: str = "value") -> pd.DataFrame:
        """Detect anomalies in new data. Returns DataFrame with anomaly scores."""
        scores = self.baseline.score_series(df, value_col=value_col)
        result = df.copy()
        result["anomaly_score"] = scores
        result["is_anomaly"] = scores > self.threshold_sigma
        result["threshold"] = self.threshold_sigma
        return result

    def fit_detect(
        self, df: pd.DataFrame, timestamp_col: str = "timestamp", value_col: str = "value"
    ) -> pd.DataFrame:
        """Fit baselines and detect anomalies in one step."""
        df = df.copy()
        if "hour_day" not in df.columns:
            df["hour_day"] = df[timestamp_col].dt.hour * 10 + df[timestamp_col].dt.dayofweek
        self.fit(df, value_col=value_col)
        return self.detect(df, value_col=value_col)


class IsolationForestDetector:
    """Detect anomalies using Isolation Forest on multi-dimensional features."""

    def __init__(self, contamination: float = 0.02, n_estimators: int = 200, seed: int = 42):
        self.contamination = contamination
        self.n_estimators = n_estimators
        self.seed = seed
        self.model = None

    def fit_detect(
        self, df: pd.DataFrame, feature_cols: List[str]
    ) -> pd.DataFrame:
        from sklearn.ensemble import IsolationForest

        self.model = IsolationForest(
            contamination=self.contamination,
            n_estimators=self.n_estimators,
            random_state=self.seed,
        )
        features = df[feature_cols].values
        predictions = self.model.fit_predict(features)
        scores = self.model.decision_function(features)

        result = df.copy()
        result["anomaly_score"] = -scores  # Higher = more anomalous
        result["is_anomaly"] = predictions == -1
        return result
