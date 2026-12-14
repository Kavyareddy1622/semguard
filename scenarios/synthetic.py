"""Fallback taxi-like data (same columns/relations as NYC Yellow Taxi) so the code runs without internet."""
import numpy as np
import pandas as pd

COLUMNS = ["tpep_pickup_datetime", "tpep_dropoff_datetime", "passenger_count", "trip_distance",
           "PULocationID", "DOLocationID", "payment_type", "fare_amount", "extra", "mta_tax",
           "tip_amount", "tolls_amount", "improvement_surcharge", "congestion_surcharge",
           "airport_fee", "total_amount"]


def add_derived(df: pd.DataFrame) -> pd.DataFrame:
    """Derived, exactly balanced category: trip_class = 1 (short trip) / 2 (long trip), split at the median distance.
    Swapping the two codes preserves their frequencies (~50/50) while reversing their meaning, so marginal checks cannot see it."""
    if "trip_class" in df.columns:
        return df
    out = df.copy()
    out["trip_class"] = np.where(out["trip_distance"] <= out["trip_distance"].median(), 1, 2).astype("int64")
    return out


def make_synthetic_taxi(n: int = 20000, seed: int = 42) -> pd.DataFrame:
    r = np.random.default_rng(seed)
    start = pd.Timestamp("2024-01-01")
    pick = start + pd.to_timedelta(np.sort(r.integers(0, 31 * 86400, n)), unit="s")
    dist = np.clip(r.lognormal(0.9, 0.8, n), 0.1, 40).round(2)
    dur = np.clip(3 + dist * 3.5 + r.normal(0, 3, n), 1, 180)
    drop = pick + pd.to_timedelta((dur * 60).round(), unit="s")
    fare = np.maximum(3.0, 3 + 2.7 * dist + r.normal(0, 0.5, n)).round(2)
    pay = r.choice([1, 2, 3, 4], n, p=[0.72, 0.22, 0.04, 0.02])
    tip = np.where(pay == 1, fare * r.uniform(0, 0.3, n), 0).round(2)
    extra = r.choice([0, 0.5, 1, 2.5], n)
    mta, imp = np.full(n, 0.5), np.full(n, 1.0)
    tolls = np.where(r.random(n) < 0.05, 6.94, 0.0)
    cong = np.where(r.random(n) < 0.9, 2.5, 0.0)
    cong = np.where(r.random(n) < 0.03, np.nan, cong)
    airport = np.where(r.random(n) < 0.05, 1.25, 0.0)
    total = (fare + extra + mta + tip + tolls + imp + np.nan_to_num(cong) + airport).round(2)
    pc = r.choice([1.0, 2.0, 3.0, 4.0], n, p=[0.7, 0.17, 0.08, 0.05])
    pc = np.where(r.random(n) < 0.03, np.nan, pc)
    return pd.DataFrame({
        "tpep_pickup_datetime": pick, "tpep_dropoff_datetime": drop, "passenger_count": pc,
        "trip_distance": dist, "PULocationID": r.integers(1, 264, n), "DOLocationID": r.integers(1, 264, n),
        "payment_type": pay, "fare_amount": fare, "extra": extra, "mta_tax": mta, "tip_amount": tip,
        "tolls_amount": tolls, "improvement_surcharge": imp, "congestion_surcharge": cong,
        "airport_fee": airport, "total_amount": total})[COLUMNS].pipe(add_derived)
