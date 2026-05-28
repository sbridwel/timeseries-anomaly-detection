"""Generate synthetic time series data with configurable anomalies."""

import numpy as np
import pandas as pd
from typing import List, Optional, Tuple


def generate_synthetic_timeseries(
    days: int = 30,
    freq_minutes: int = 60,
    base_value: float = 1000.0,
    daily_amplitude: float = 200.0,
    weekly_amplitude: float = 100.0,
    noise_std: float = 50.0,
    trend_per_day: float = 0.0,
    anomaly_rate: float = 0.02,
    anomaly_magnitude: float = 3.0,
    seed: Optional[int] = 42,
) -> Tuple[pd.DataFrame, List[int]]:
    """Generate synthetic time series with daily/weekly seasonality and injected anomalies.

    Returns:
        df: DataFrame with columns ['timestamp', 'value', 'hour', 'dayofweek', 'hour_day']
        anomaly_indices: list of indices where anomalies were injected
    """
    rng = np.random.RandomState(seed)
    n_points = days * 24 * 60 // freq_minutes
    timestamps = pd.date_range("2025-01-01", periods=n_points, freq=f"{freq_minutes}min")

    hours = timestamps.hour + timestamps.minute / 60.0
    dayofweek = timestamps.dayofweek

    # Daily seasonality (peak at 2pm, trough at 4am)
    daily = daily_amplitude * np.sin(2 * np.pi * (hours - 6) / 24)

    # Weekly seasonality (higher on weekdays)
    weekly = weekly_amplitude * np.where(dayofweek < 5, 1.0, -0.5)

    # Trend
    trend = trend_per_day * np.arange(n_points) / (24 * 60 / freq_minutes)

    # Noise
    noise = rng.normal(0, noise_std, n_points)

    values = np.array(base_value + daily + weekly + trend + noise)

    # Inject anomalies
    n_anomalies = int(n_points * anomaly_rate)
    anomaly_indices = sorted(rng.choice(n_points, n_anomalies, replace=False).tolist())
    for idx in anomaly_indices:
        direction = rng.choice([-1, 1])
        values[idx] += direction * anomaly_magnitude * noise_std

    df = pd.DataFrame({
        "timestamp": timestamps,
        "value": values,
        "hour": timestamps.hour,
        "dayofweek": dayofweek,
        "hour_day": timestamps.hour * 10 + dayofweek,  # 168 unique combos
    })
    return df, anomaly_indices


if __name__ == "__main__":
    df, anomalies = generate_synthetic_timeseries(days=14)
    print(f"Generated {len(df)} data points with {len(anomalies)} anomalies")
    print(df.head())
