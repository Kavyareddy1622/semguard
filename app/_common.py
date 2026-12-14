import sys, warnings
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")
import streamlit as st
from harness.config import load_config
from scenarios.data_loading import load_taxi
from scenarios.generators import build_instance


@st.cache_data(show_spinner=False)
def get_base():
    return load_taxi(load_config())


@st.cache_data(show_spinner=False)
def get_instance(scenario: str, seed: int):
    cfg = load_config()
    return build_instance(scenario, get_base(), seed, **cfg["instance"])


@st.cache_resource(show_spinner=False)
def get_gates():
    from gates import all_gates
    return all_gates(load_config())
