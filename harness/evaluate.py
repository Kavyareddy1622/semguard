import numpy as np
import pandas as pd


def frames_equal(a: pd.DataFrame, b: pd.DataFrame, rtol: float = 1e-6, atol: float = 1e-9) -> bool:
    """Table equality with float tolerance (x*100*0.01 != x exactly) and datetime-resolution-agnostic comparison."""
    if list(a.columns) != list(b.columns) or len(a) != len(b):
        return False
    for c in a.columns:
        x, y = a[c].reset_index(drop=True), b[c].reset_index(drop=True)
        if x.dtype.kind != y.dtype.kind:
            return False
        if x.dtype.kind in "fi":
            if not np.allclose(x.to_numpy(float), y.to_numpy(float), rtol=rtol, atol=atol, equal_nan=True):
                return False
        elif x.dtype.kind == "M":                      # us vs ns resolution must not matter
            if not x.astype("datetime64[ns]").equals(y.astype("datetime64[ns]")):
                return False
        elif not x.equals(y):
            return False
    return True
