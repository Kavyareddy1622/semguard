"""Shared interface. FROZEN after Day 2 - change only via pull request approved by everyone."""
from __future__ import annotations
from dataclasses import dataclass, field
import pandas as pd


@dataclass
class Repair:
    template: str                      # "unit_scale", "null_normalize", "timezone_convert", "code_remap", "column_swap"
    params: dict = field(default_factory=dict)


@dataclass
class Instance:
    clean_df: pd.DataFrame             # ground truth T*
    drifted_df: pd.DataFrame           # T'
    history: list                      # earlier clean batches H (list[DataFrame])
    scenario_id: str                   # "D1" ... "D8"
    det_class: str                     # "A" | "B" | "C" | "D" (PROVISIONAL, align with proposal taxonomy)
    params: dict                       # e.g. {"column": "fare_amount", "factor": 100, "seed": 3}
    intended_repair: Repair            # R*


@dataclass
class Decision:
    action: str                        # "accept" | "reject" | "escalate"
    reason: str
    counterexample: dict | None = None


class Gate:
    name = "gate"

    def decide(self, repair: Repair, drifted_df: pd.DataFrame, history: list) -> Decision:
        raise NotImplementedError


class Proposer:
    name = "proposer"

    def propose(self, instance: Instance, feedback=None) -> Repair:
        raise NotImplementedError
