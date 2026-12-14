"""Mine invariants + fit the joint test once per (history, relevant config) and reuse them across proposals/gates."""
import json
from invariants.miner import mine_invariants
from invariants.joint import JointTest
from harness.config import load_config

_INV: dict = {}
_JOINT: dict = {}
_MAX = 64


def _put(store: dict, key, value):
    if len(store) >= _MAX:
        store.pop(next(iter(store)))
    store[key] = value


def get_models(history: list, cfg: dict | None = None, stability: bool = True):
    cfg = cfg or load_config()
    ids = tuple(id(h) for h in history)
    frac = cfg["miner"].get("stability_train_frac", 0.5)
    ik = (ids, stability, json.dumps(cfg["miner"], sort_keys=True))
    jk = (ids, stability, json.dumps(cfg["joint"], sort_keys=True), frac)
    if ik not in _INV:
        _put(_INV, ik, (history, mine_invariants(history, cfg, stability)))          # keep `history` alive so ids stay valid
    if jk not in _JOINT:
        _put(_JOINT, jk, (history, JointTest.fit(history, cfg, stability)))
    return _INV[ik][1], _JOINT[jk][1]
