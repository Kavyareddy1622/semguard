"""Task 1: every team member runs this. All lines must say OK."""
import sys, importlib
print("Python", sys.version.split()[0], "OK" if sys.version_info >= (3, 11) else "-> NEED 3.11+")
for m in ["pandas", "numpy", "duckdb", "sklearn", "scipy", "statsmodels", "pytest", "pyarrow", "yaml", "streamlit"]:
    try:
        mod = importlib.import_module(m)
        print(f"{m:12s} OK  {getattr(mod, '__version__', '')}")
    except Exception as e:
        print(f"{m:12s} MISSING ({e})")
