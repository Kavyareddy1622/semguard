"""Run a repair in a separate Python process with a timeout (never execute repairs in the main process)."""
import io, json, subprocess, sys, tempfile, dataclasses
from pathlib import Path
import pandas as pd
from interfaces import Repair
from harness.config import ROOT


class SandboxError(RuntimeError):
    pass


def _json_default(o):
    return o.item() if hasattr(o, "item") else str(o)


def run_in_sandbox(df: pd.DataFrame, repair: Repair, timeout: float = 30) -> pd.DataFrame:
    # ignore_cleanup_errors: on Windows an antivirus/indexer may briefly lock a temp file; never crash an experiment for that
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        tmp = Path(tmp)
        df.to_parquet(tmp / "in.parquet")
        (tmp / "repair.json").write_text(json.dumps(dataclasses.asdict(repair), default=_json_default))
        try:
            proc = subprocess.run(
                [sys.executable, "-m", "harness.sandbox_worker",
                 str(tmp / "in.parquet"), str(tmp / "repair.json"), str(tmp / "out.parquet")],
                cwd=ROOT, capture_output=True, text=True, timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            raise SandboxError(f"timeout after {timeout}s")
        if proc.returncode != 0:
            raise SandboxError(proc.stderr.strip().splitlines()[-1] if proc.stderr.strip() else "worker failed")
        # read from memory so no file handle stays open on the temp folder (Windows)
        return pd.read_parquet(io.BytesIO((tmp / "out.parquet").read_bytes()))
