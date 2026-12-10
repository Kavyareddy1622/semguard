"""Mine invariants + fit the joint test once per history and reuse them across proposals/gates."""
from invariants.miner import mine_invariants
from invariants.joint import JointTest
from harness.config import load_config

_CACHE: dict = {}


def get_models(history: list, cfg: dict | None = None, stability: bool = True):
    cfg = cfg or load_config()
    key = (tuple(id(h) for h in history), stability)
    hit = _CACHE.get(key)
    if hit is None:
        if len(_CACHE) > 6:
            _CACHE.pop(next(iter(_CACHE)))
        hit = (history, mine_invariants(history, cfg, stability), JointTest.fit(history, cfg, stability))   # keep `history` alive so ids stay valid
        _CACHE[key] = hit
    return hit[1], hit[2]