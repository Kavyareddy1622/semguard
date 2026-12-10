"""Task 3: download NYC taxi sample + generate TPC-H orders with DuckDB; save 20,000-row Parquet files.
Run from repo root:  python scripts/make_data.py"""
import sys, urllib.request, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pandas as pd
from harness.config import ROOT, load_config
from scenarios.synthetic import COLUMNS


def make_taxi(cfg):
    out = ROOT / cfg["paths"]["taxi_parquet"]
    with tempfile.NamedTemporaryFile(suffix=".parquet", delete=False) as t:
        print("Downloading", cfg["sample"]["taxi_url"]); urllib.request.urlretrieve(cfg["sample"]["taxi_url"], t.name)
    df = pd.read_parquet(t.name)
    df = df.rename(columns={"Airport_fee": "airport_fee"})
    df = df[COLUMNS].dropna(subset=["tpep_pickup_datetime", "tpep_dropoff_datetime"])
    dur = (df.tpep_dropoff_datetime - df.tpep_pickup_datetime).dt.total_seconds()
    ok = ((df.fare_amount > 0) & (df.trip_distance > 0) & (df.trip_distance < 100) & (df.total_amount > 0)
          & (dur > 0) & (dur < 4 * 3600) & (df.tpep_pickup_datetime.dt.year == 2024) & (df.tpep_pickup_datetime.dt.month == 1))
    df = df[ok].sample(cfg["sample"]["n_rows"], random_state=cfg["seed"]).sort_values("tpep_pickup_datetime").reset_index(drop=True)
    df.to_parquet(out); print("Saved", out, df.shape)


def make_tpch(cfg):
    import duckdb
    out = ROOT / cfg["paths"]["tpch_orders_parquet"]
    con = duckdb.connect()
    con.execute("INSTALL tpch; LOAD tpch; CALL dbgen(sf=0.05);")
    df = con.execute("SELECT * FROM orders").df().sample(cfg["sample"]["n_rows"], random_state=cfg["seed"]).reset_index(drop=True)
    df.to_parquet(out); print("Saved", out, df.shape)


if __name__ == "__main__":
    cfg = load_config()
    for fn in (make_taxi, make_tpch):
        try:
            fn(cfg)
        except Exception as e:
            print(f"!! {fn.__name__} failed: {e}\n   (check internet; the code falls back to synthetic taxi data meanwhile)")
