"""Turn ``results/tables/benchmark.csv`` (+ ``pysr.csv``) into figures and summary tables."""

from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ratelaw.data import DATA_LEVELS, make_dataset  # noqa: E402
from ratelaw.discover import discover_sindy  # noqa: E402
from ratelaw.plotting import COLORS, METHOD_COLORS, METHOD_LABELS, SEQ, TEXT_2, style  # noqa: E402
from ratelaw.systems import get_system  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "results" / "figures"
TAB = ROOT / "results" / "tables"
METHODS = ["sindy-fd", "sindy-sg", "sindy-spline", "sindy-integral", "enumeration"]
LEVELS = ["sparse", "medium", "rich"]
LEVEL_LABEL = {k: f"{k}\n{v.n_experiments} exp x {v.n_points} pts" for k, v in DATA_LEVELS.items()}
SYSTEM_LABEL = {
    "first_order": "A→B (1st order)", "second_order": "A→B (2nd order)", "reversible": "A⇌B",
    "consecutive": "A→B→C", "parallel": "A→B, A→C (1st/2nd)", "bimolecular": "A+B→C",
    "michaelis_menten": "Michaelis-Menten / LH",
}
MARKERS = {"sindy-fd": "v", "sindy-sg": "^", "sindy-spline": "D", "sindy-integral": "o", "enumeration": "s", "pysr": "P"}


def load() -> pd.DataFrame:
    df = pd.read_csv(TAB / "benchmark.csv")
    df["exact"] = df["exact"].astype(str).str.lower().eq("true")
    return df


def phase_diagrams(df: pd.DataFrame) -> None:
    """Success rate vs (noise, data amount) per method: the 'phase diagram'."""
    noises = sorted(df.noise.unique())
    fig, axes = plt.subplots(1, len(METHODS), figsize=(3.0 * len(METHODS), 3.3), sharey=True)
    for ax, m in zip(axes, METHODS):
        sub = df[df.method == m]
        grid = sub.pivot_table(index="level", columns="noise", values="exact", aggfunc="mean").reindex(LEVELS)
        grid = grid.reindex(columns=noises)
        ax.imshow(grid.values, cmap=SEQ, vmin=0, vmax=1, aspect="auto", origin="lower")
        for (r, c), v in np.ndenumerate(grid.values):
            if np.isfinite(v):
                ax.text(c, r, f"{v:.0%}", ha="center", va="center", fontsize=9,
                        color="white" if v > 0.55 else "#191919")
        ax.set_xticks(range(len(noises)), [f"{n:.0%}" for n in noises])
        ax.set_yticks(range(len(LEVELS)), [LEVEL_LABEL[lv] for lv in LEVELS], fontsize=8)
        ax.set_title(METHOD_LABELS[m], fontsize=9)
        ax.set_xlabel("noise level")
        ax.grid(False)
    fig.suptitle("Exact recovery of the rate-law structure (all 7 systems pooled)", fontsize=11, y=1.03)
    fig.tight_layout()
    fig.savefig(FIG / "phase_diagram_methods.png", dpi=160)
    plt.close(fig)


def per_system(df: pd.DataFrame) -> None:
    """System x method success rate, one panel per noise level (data pooled over levels)."""
    noises = sorted(df.noise.unique())
    systems = list(SYSTEM_LABEL)
    fig, axes = plt.subplots(1, len(noises), figsize=(3.4 * len(noises), 3.9), sharey=True)
    for ax, nz in zip(axes, noises):
        grid = (df[df.noise == nz].pivot_table(index="system", columns="method", values="exact", aggfunc="mean")
                .reindex(index=systems, columns=METHODS))
        ax.imshow(grid.values, cmap=SEQ, vmin=0, vmax=1, aspect="auto")
        for (r, c), v in np.ndenumerate(grid.values):
            if np.isfinite(v):
                ax.text(c, r, f"{v:.0%}", ha="center", va="center", fontsize=8,
                        color="white" if v > 0.55 else "#191919")
        ax.set_xticks(range(len(METHODS)), ["FD", "SG", "spline", "integral", "enum."], fontsize=8)
        ax.set_yticks(range(len(systems)), [SYSTEM_LABEL[s] for s in systems], fontsize=8)
        ax.set_title(f"noise {nz:.0%}", fontsize=10)
        ax.grid(False)
    fig.suptitle("Exact structure recovery by system and method (pooled over data amounts)", fontsize=11, y=1.02)
    fig.tight_layout()
    fig.savefig(FIG / "success_by_system.png", dpi=160)
    plt.close(fig)


def error_curves(df: pd.DataFrame, pysr: pd.DataFrame | None) -> None:
    """Parameter error (exact structures) and extrapolation error vs noise."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    noises = sorted(df.noise.unique())
    for m in METHODS:
        sub = df[df.method == m]
        kw = dict(color=METHOD_COLORS[m], marker=MARKERS[m], label=METHOD_LABELS[m])
        axes[0].plot(noises, [sub[sub.noise == n].exact.mean() for n in noises], **kw)
        pe = sub[sub.exact].groupby("noise").param_rel_err.median().reindex(noises)
        axes[1].plot(noises, 100 * pe.values, **kw)
        ex = sub.groupby("noise").nrmse_extrap.median().reindex(noises)
        axes[2].plot(noises, ex.values, **kw)
    if pysr is not None and len(pysr):
        pn = sorted(pysr.noise.unique())
        kw = dict(color=METHOD_COLORS["pysr"], marker=MARKERS["pysr"], label=METHOD_LABELS["pysr"] + " (medium data)")
        axes[0].plot(pn, [pysr[pysr.noise == n].exact.mean() for n in pn], **kw)
        axes[2].plot(pn, pysr.replace(np.inf, np.nan).groupby("noise").nrmse_extrap.median().reindex(pn).values, **kw)
    axes[0].set_ylabel("exact structure recovered")
    axes[0].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    axes[0].set_ylim(0, 1.02)
    axes[1].set_ylabel("median parameter error [%]\n(exactly recovered models)")
    axes[2].set_ylabel("median NRMSE, extrapolation\n(2x feed, 2x horizon)")
    axes[2].set_yscale("log")
    for ax in axes:
        ax.set_xlabel("noise level")
        ax.set_xticks(noises, [f"{n:.0%}" for n in noises])
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, fontsize=8, bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout()
    fig.savefig(FIG / "errors_vs_noise.png", dpi=160)
    plt.close(fig)


def example_fit() -> None:
    """Hero figure: noisy sparse Michaelis-Menten data -> discovered saturating law."""
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from run_benchmark import seed_for

    s = get_system("michaelis_menten")
    # the benchmark's own dataset (rich data, 5% noise, replicate 0); integral SINDy
    # recovers the saturating law in 3/3 replicates of this condition
    exps = make_dataset(s, DATA_LEVELS["rich"], 0.05, seed=seed_for("michaelis_menten", 0.05, "rich", 0))
    res = discover_sindy(exps, "sindy-integral")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"width_ratios": [1.4, 1]})
    ax = axes[0]
    for j, e in enumerate(exps[:4]):
        tt = np.linspace(0, e.t[-1], 200)
        ax.plot(e.t, e.C[:, 0], "o", color=COLORS[j], ms=5, label=f"experiment {j + 1}: S0 = {e.c0[0]:.2f} M")
        ax.plot(tt, s.model.simulate(e.c0, tt)[:, 0], color=COLORS[j], lw=3, alpha=0.25)
        ax.plot(tt, res.model.simulate(e.c0, tt)[:, 0], "--", color=COLORS[j], lw=1.5)
    ax.set_xlabel("time [min]")
    ax.set_ylabel("substrate S [mol/L]")
    ax.set_title("5% noise, 6 experiments x 30 samples (4 shown) - dots: data, band: truth, dashed: discovered",
                 fontsize=8)
    ax.legend(fontsize=7)
    ax = axes[1]
    S = np.linspace(0, 3.2, 200)[:, None]
    C = np.hstack([S, np.zeros_like(S)])
    ax.plot(S, -s.model.rates(C)[:, 0], color=COLORS[0], lw=3, alpha=0.3, label="true  Vmax S/(Km+S)")
    ax.plot(S, -res.model.rates(C)[:, 0], "--", color=COLORS[0], lw=1.5, label="discovered")
    ax.set_xlabel("S [mol/L]")
    ax.set_ylabel("rate -dS/dt [mol/(L min)]")
    a = res.model.D[0, 0] if res.model.D is not None else np.nan
    b = -res.model.N[0, 0]
    ax.set_title(f"discovered: Km = {1 / a:.3f} (true 0.5), Vmax = {b / a:.3f} (true 0.4)", fontsize=9)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "example_michaelis_menten.png", dpi=160)
    plt.close(fig)
    (TAB / "example_michaelis_menten.txt").write_text(res.summary())


def tables(df: pd.DataFrame, pysr: pd.DataFrame | None) -> None:
    g = df.groupby("method")
    overall = pd.DataFrame({
        "exact recovery": g.exact.mean(),
        "term F1": g.f1.mean(),
        "median param. error (exact)": df[df.exact].groupby("method").param_rel_err.median(),
        "median NRMSE interp.": g.nrmse_interp.median(),
        "median NRMSE extrap.": g.nrmse_extrap.median(),
        "median runtime [s]": g.runtime_s.median(),
    }).reindex(METHODS)
    if pysr is not None and len(pysr):
        sub = df[(df.level == "medium") & df.noise.isin(pysr.noise.unique())]
        cmp = pd.DataFrame({
            "exact recovery (same subset)": sub.groupby("method").exact.mean(),
        })
        cmp.loc["pysr"] = pysr.exact.mean()
        cmp["median NRMSE extrap."] = list(sub.groupby("method").nrmse_extrap.median().reindex(cmp.index[:-1])) + [
            pysr.replace(np.inf, np.nan).nrmse_extrap.median()]
        cmp["median runtime [s]"] = list(sub.groupby("method").runtime_s.median().reindex(cmp.index[:-1])) + [
            pysr.runtime_s.median()]
        cmp.to_csv(TAB / "pysr_comparison.csv")
        (TAB / "pysr_comparison.md").write_text(cmp.reindex(METHODS + ["pysr"]).to_markdown(floatfmt=".3f"))
    overall.to_csv(TAB / "summary_overall.csv")
    (TAB / "summary_overall.md").write_text(overall.to_markdown(floatfmt=".3f"))
    bysys = df.pivot_table(index="system", columns="method", values="exact", aggfunc="mean").reindex(
        index=list(SYSTEM_LABEL), columns=METHODS)
    bysys.index = [SYSTEM_LABEL[s] for s in bysys.index]
    (TAB / "summary_by_system.md").write_text(bysys.to_markdown(floatfmt=".2f"))
    bynoise = df.pivot_table(index="noise", columns="method", values="exact", aggfunc="mean").reindex(columns=METHODS)
    (TAB / "summary_by_noise.md").write_text(bynoise.to_markdown(floatfmt=".2f"))
    print(overall.round(3).to_string())
    print(bysys.round(2).to_string())


def main() -> None:
    warnings.filterwarnings("ignore")
    style()
    df = load()
    pysr = pd.read_csv(TAB / "pysr.csv") if (TAB / "pysr.csv").exists() else None
    if pysr is not None:
        pysr["exact"] = pysr["exact"].astype(str).str.lower().eq("true")
    phase_diagrams(df)
    per_system(df)
    error_curves(df, pysr)
    tables(df, pysr)
    example_fit()


if __name__ == "__main__":
    main()
