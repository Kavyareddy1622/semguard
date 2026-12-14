"""CSV helpers that survive Windows file locks (antivirus scanners, indexers and sync tools briefly lock a file that was just written).
A long experiment must never die because a progress file was locked for a fraction of a second."""
import time
from pathlib import Path
import pandas as pd


def append_csv_safe(df: pd.DataFrame, path, tries: int = 15) -> bool:
    """Append `df` to a CSV (header only if the file is new). Retries with a growing pause; returns False if it still could not write."""
    path = Path(path)
    for i in range(tries):
        try:
            df.to_csv(path, mode="a", header=not path.exists(), index=False)
            return True
        except PermissionError:
            time.sleep(0.2 * (i + 1))
    print(f"    !! could not write {path.name} (file locked by another program); continuing, this part is kept in memory only", flush=True)
    return False


def read_csv_safe(path, tries: int = 15, **kw) -> pd.DataFrame:
    for i in range(tries):
        try:
            return pd.read_csv(path, **kw)
        except PermissionError:
            time.sleep(0.2 * (i + 1))
    return pd.read_csv(path, **kw)
