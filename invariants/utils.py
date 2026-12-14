import numpy as np
import pandas as pd


def numeric_view(s: pd.Series) -> pd.Series:
    """Float view of a column: numbers as-is, datetimes as epoch seconds, strings coerced (bad -> NaN)."""
    if s.dtype.kind == "M":
        return pd.Series(s.astype("int64").to_numpy() / (1e9 if "ns" in str(s.dtype) else 1e6), index=s.index).where(s.notna())
    return pd.to_numeric(s, errors="coerce").astype(float)


def is_measurable(s: pd.Series) -> bool:
    return s.dtype.kind in "fiM"


def pooled(history: list) -> pd.DataFrame:
    return pd.concat(history, ignore_index=True)


def psi(expected: np.ndarray, actual: np.ndarray, n_bins: int = 10) -> float:
    expected, actual = expected[~np.isnan(expected)], actual[~np.isnan(actual)]
    if len(expected) == 0 or len(actual) == 0:
        return 10.0
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, n_bins + 1)))
    if len(edges) < 2:
        return 0.0 if np.allclose(actual, edges[0]) else 10.0
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / len(actual)
    e, a = np.clip(e, 1e-4, None), np.clip(a, 1e-4, None)
    return float(np.sum((a - e) * np.log(a / e)))
