"""Record exactly what produced a result file, so the test run can be defended later: git commit (and whether the tree was clean), the full
config, library versions, and a hash + size + seed range of every results CSV.   python scripts/record_provenance.py"""
import hashlib, json, platform, subprocess, sys, datetime as dt
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pandas as pd
from harness.config import ROOT, load_config


def sh(*cmd):
    try:
        return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception:
        return ""


def main():
    cfg = load_config(); files = {}
    for f in sorted((ROOT / "results").glob("*.csv")) if (ROOT / "results").exists() else []:
        d = pd.read_csv(f); info = {"rows": len(d), "sha256": hashlib.sha256(f.read_bytes()).hexdigest()[:16]}
        if "seed" in d:
            info.update(seed_min=int(d.seed.min()), seed_max=int(d.seed.max()))
        if "split" in d:
            info["split"] = sorted(d["split"].astype(str).unique())
        files[f.name] = info
    libs = {}
    for m in ["numpy", "pandas", "scipy", "sklearn", "statsmodels", "pyarrow", "matplotlib", "streamlit"]:
        try:
            libs[m] = __import__(m).__version__
        except Exception:
            libs[m] = "missing"
    rec = {"recorded_at": dt.datetime.now().isoformat(timespec="seconds"), "python": platform.python_version(), "platform": platform.platform(), "libraries": libs,
           "git_commit": sh("git", "rev-parse", "HEAD") or "(not a git repository)", "git_tags_here": sh("git", "tag", "--points-at", "HEAD"),
           "git_uncommitted_changes": sh("git", "status", "--short") or "none", "config_sha256": hashlib.sha256((ROOT / "config.yaml").read_bytes()).hexdigest()[:16],
           "config": cfg, "results_files": files}
    out = ROOT / "results" / "provenance.json"; out.parent.mkdir(exist_ok=True); out.write_text(json.dumps(rec, indent=2, default=str))
    print(json.dumps({k: v for k, v in rec.items() if k != "config"}, indent=2, default=str)); print(f"\nWrote {out}")
    if rec["git_uncommitted_changes"] != "none":
        print("\nWARNING: uncommitted changes exist. Commit before running the FINAL experiments so the result is tied to a commit.")


if __name__ == "__main__":
    main()
