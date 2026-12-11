"""Streamlit app: upload concentration-time data, get the discovered rate law.

Run with::

    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import io
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from ratelaw.conservation import detect_invariants  # noqa: E402
from ratelaw.data import frame_to_experiments  # noqa: E402
from ratelaw.discover import SINDY_METHODS, discover_sindy  # noqa: E402
from ratelaw.enumeration import enumerate_networks  # noqa: E402
from ratelaw.plotting import COLORS, METHOD_LABELS, style  # noqa: E402

warnings.filterwarnings("ignore")
EXAMPLES = Path(__file__).resolve().parents[1] / "data" / "examples"

st.set_page_config(page_title="Rate-law discovery", layout="wide")
st.title("Discover a rate law from concentration–time data")
st.markdown(
    "Upload a **long-format CSV** with columns `experiment`, `time` and one column per species "
    "(an optional `T` column is ignored here). Each experiment must start at its feed composition: "
    "the first row of every experiment is used as the initial condition. "
    "The algorithm is *not* told the mechanism: it searches mass-action and saturating "
    "(Langmuir–Hinshelwood / Michaelis–Menten) rate laws and picks one by BIC."
)

with st.sidebar:
    src = st.radio("Data", ["Example: A → B → C", "Example: Michaelis–Menten", "Upload CSV"])
    method = st.selectbox(
        "Method", list(SINDY_METHODS) + ["enumeration"], index=3, format_func=lambda m: METHOD_LABELS[m]
    )
    conservation = st.checkbox("Detect & test conservation laws", value=True)

if src == "Upload CSV":
    up = st.file_uploader("CSV file", type="csv")
    if up is None:
        st.info("Waiting for a file. Download an example below to see the expected format.")
        st.download_button("Example CSV", (EXAMPLES / "consecutive_example.csv").read_bytes(),
                           "consecutive_example.csv", "text/csv")
        st.stop()
    df = pd.read_csv(up)
else:
    name = "consecutive_example.csv" if "B → C" in src else "michaelis_menten_example.csv"
    df = pd.read_csv(EXAMPLES / name)

if "time" not in df.columns:
    st.error("The CSV needs a `time` column.")
    st.stop()
exps = frame_to_experiments(df)
species = exps[0].species
st.write(f"**{len(exps)} experiment(s)**, {sum(len(e.t) for e in exps)} samples, species: {', '.join(species)}")
with st.expander("Data preview"):
    st.dataframe(df.head(30))

if st.button("Discover rate law", type="primary"):
    with st.spinner("Searching candidate rate laws (typically 5–60 s)…"):
        if method == "enumeration":
            res = enumerate_networks(exps)
            model, fit = res.model, res.best.fit
            invariants: list[str] = []
            extra = pd.DataFrame(res.ranking)
        else:
            out = discover_sindy(exps, method, conservation="auto" if conservation else "off")
            model, fit, invariants = out.model, out.fit, out.invariants
            extra = pd.DataFrame(out.candidates)

    st.subheader("Discovered rate law")
    st.code("\n".join(model.equations()), language="text")
    if conservation and method != "enumeration":
        det = detect_invariants(exps).describe(species)
        st.write("Conservation laws detected in the data: " + (", ".join(det) if det else "none")
                 + ". Imposed in the selected model: " + (", ".join(invariants) if invariants else "none") + ".")
    c1, c2 = st.columns([1, 1])
    with c1:
        st.markdown("**Parameters (nonlinear least squares, 95% CI)**")
        st.dataframe(pd.DataFrame(fit.table()).round(5), hide_index=True)
        st.caption(f"BIC = {fit.bic:.1f}   AICc = {fit.aicc:.1f}   parameters = {fit.k}")
    with c2:
        style()
        fig, ax = plt.subplots(figsize=(6, 3.6))
        for k, e in enumerate(exps[:4]):
            tt = np.linspace(e.t[0], e.t[-1], 200)
            sim = model.simulate(e.c0, tt)
            for j, sp in enumerate(species):
                ax.plot(e.t, e.C[:, j], "o", ms=4, color=COLORS[j], alpha=0.8,
                        label=sp if k == 0 else None)
                if sim is not None:
                    ax.plot(tt, sim[:, j], "-", color=COLORS[j], lw=1.4)
        ax.set_xlabel("time")
        ax.set_ylabel("concentration")
        ax.set_title("data (dots) vs discovered model (lines), first 4 experiments", fontsize=9)
        ax.legend(fontsize=8)
        st.pyplot(fig)
    with st.expander("Competing candidates"):
        st.dataframe(extra)
    buf = io.StringIO()
    pd.DataFrame(fit.table()).to_csv(buf, index=False)
    st.download_button("Download parameters (CSV)", buf.getvalue(), "rate_law_parameters.csv", "text/csv")
