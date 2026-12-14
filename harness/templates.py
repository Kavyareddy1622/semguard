"""The five repair templates. Pure functions: DataFrame in, new DataFrame out."""
import numpy as np
import pandas as pd
from interfaces import Repair


def _cols(p):
    return list(p["columns"]) if "columns" in p else [p["column"]]


def unit_scale(df, p):
    out = df.copy()
    for c in _cols(p):
        out[c] = pd.to_numeric(out[c]) * p["factor"]
    return out


def null_normalize(df, p):
    """Turn a null-stand-in ('' or a numeric sentinel such as -1) back into NaN."""
    out = df.copy()
    sentinel = p["sentinel"]
    for c in _cols(p):
        if sentinel == "":
            s = out[c].replace("", np.nan)
            out[c] = pd.to_numeric(s)
        else:                                    # strict: a numeric sentinel does not coerce string columns
            out[c] = out[c].mask(out[c] == sentinel)
    return out


def timezone_convert(df, p):
    out = df.copy()
    for c in _cols(p):
        out[c] = out[c] + pd.Timedelta(hours=p["hours"])
    return out


def code_remap(df, p):
    out = df.copy()
    c = p["column"]
    m = {(int(k) if str(k).lstrip("-").isdigit() else k): v for k, v in p["mapping"].items()}
    dtype = out[c].dtype
    out[c] = out[c].map(lambda v: m.get(v, v)).astype(dtype)
    return out


def column_swap(df, p):
    out = df.copy()
    a, b = p["col_a"], p["col_b"]
    out[a], out[b] = df[b].values, df[a].values
    return out


def noop(df, p):
    return df.copy()


def compound(df, p):
    """Several repairs applied in order: params={'steps': [{'template':..., 'params':...}, ...]}"""
    out = df
    for st in p["steps"]:
        out = apply_repair(out, Repair(st["template"], st["params"]))
    return out.copy()


TEMPLATES = {
    "unit_scale": unit_scale,
    "null_normalize": null_normalize,
    "timezone_convert": timezone_convert,
    "code_remap": code_remap,
    "column_swap": column_swap,
    "noop": noop,
    "compound": compound,
}


def apply_repair(df: pd.DataFrame, repair: Repair) -> pd.DataFrame:
    if repair.template not in TEMPLATES:
        raise ValueError(f"unknown template: {repair.template}")
    return TEMPLATES[repair.template](df, repair.params)


def touched_columns(repair: Repair) -> set:
    """Columns a repair is allowed to change (used by the locality check)."""
    t, p = repair.template, repair.params
    if t == "compound":
        return set().union(*[touched_columns(Repair(x["template"], x["params"])) for x in p["steps"]]) if p["steps"] else set()
    if t == "noop":
        return set()
    if t == "column_swap":
        return {p["col_a"], p["col_b"]}
    return set(_cols(p))


def inverse_repair(repair: Repair):
    """The repair that undoes `repair`, or None if it is not reversible."""
    t, p = repair.template, repair.params
    if t == "unit_scale" and p["factor"] != 0:
        return Repair(t, {**p, "factor": 1 / p["factor"]})
    if t == "timezone_convert":
        return Repair(t, {**p, "hours": -p["hours"]})
    if t == "column_swap":
        return Repair(t, dict(p))
    if t == "noop":
        return Repair("noop", {})
    if t == "code_remap":
        m = {(int(k) if str(k).lstrip("-").isdigit() else k): v for k, v in p["mapping"].items()}
        if len(set(m.values())) != len(m):
            return None
        return Repair(t, {**p, "mapping": {v: k for k, v in m.items()}})
    if t == "compound":
        inv = [inverse_repair(Repair(x["template"], x["params"])) for x in reversed(p["steps"])]
        if any(i is None for i in inv):
            return None
        return Repair("compound", {"steps": [{"template": i.template, "params": i.params} for i in inv]})
    return None
