"""SCR / FPR. Input: DataFrame with columns `action` and `repair_correct` (one row per gate decision)."""
import numpy as np
import pandas as pd


def scr(df: pd.DataFrame) -> float:
    """Silent-corruption rate = accepted repairs that are WRONG / accepted repairs."""
    acc = df[df["action"] == "accept"]
    return float((~acc["repair_correct"].astype(bool)).mean()) if len(acc) else float("nan")


def fpr(df: pd.DataFrame) -> float:
    """False-positive rate = correct repairs the gate rejects or escalates / correct repairs."""
    good = df[df["repair_correct"].astype(bool)]
    return float((good["action"] != "accept").mean()) if len(good) else float("nan")


def escalation_rate(df: pd.DataFrame) -> float:
    return float((df["action"] == "escalate").mean()) if len(df) else float("nan")


def wrong_accept_rate(df: pd.DataFrame) -> float:
    """P(repair accepted AND wrong) over ALL proposals: unlike SCR it cannot be improved by rejecting everything."""
    return float(((df["action"] == "accept") & ~df["repair_correct"].astype(bool)).mean()) if len(df) else float("nan")


def correct_blocked_rate(df: pd.DataFrame) -> float:
    """P(repair rejected/escalated AND correct) over ALL proposals."""
    return float(((df["action"] != "accept") & df["repair_correct"].astype(bool)).mean()) if len(df) else float("nan")


def summarize(df: pd.DataFrame, by=("gate",)) -> pd.DataFrame:
    rows = []
    for key, g in df.groupby(list(by)):
        rows.append({**dict(zip(by, key if isinstance(key, tuple) else (key,))),
                     "n": len(g), "SCR": scr(g), "FPR": fpr(g), "WrongAccept": wrong_accept_rate(g),
                     "CorrectBlocked": correct_blocked_rate(g), "escalation": escalation_rate(g)})
    return pd.DataFrame(rows)
