"""Real-data case study: catalytic reduction of 4-nitrophenol (Groppe et al., Zenodo 2025).

For every measured curve (normalised 4-NiP concentration, 8 samples):

* run the automatic discovery pipeline (integral SINDy, rational library allowed);
* fit the three textbook one-species rate laws -- pseudo-first-order (the usual
  "k_app" analysis of this reaction), second-order and saturating
  Langmuir-Hinshelwood -- and compare them by BIC.

Outputs ``results/tables/case_study_4nip.csv`` and ``results/figures/case_study_4nip.png``.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ratelaw.discover import discover_sindy  # noqa: E402
from ratelaw.fitting import refit  # noqa: E402
from ratelaw.model import RateModel  # noqa: E402
from ratelaw.plotting import COLORS, TEXT_2, style  # noqa: E402
from ratelaw.realdata import load_4nip  # noqa: E402
from ratelaw.sindy import Scaling  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

TEXTBOOK = {
    "1st order": RateModel.from_terms(["NiP"], {"NiP": {"NiP": -0.1}}),
    "2nd order": RateModel.from_terms(["NiP"], {"NiP": {"NiP^2": -0.1}}),
    "LH (saturating)": RateModel.from_terms(["NiP"], {"NiP": {"NiP": -0.2}}, {"NiP": {"NiP": 1.0}}),
}


def main() -> None:
    warnings.filterwarnings("ignore")
    style()
    rows = []
    curves = {}
    for cat in "ABC":
        for label, e in load_4nip(cat).items():
            sc = Scaling.from_experiments([e]).c
            disc = discover_sindy([e], "sindy-integral")
            row = {"curve": label, "discovered": disc.model.equations()[0], "discovered_bic": disc.fit.bic}
            fits = {name: refit(m, [e], sc) for name, m in TEXTBOOK.items()}
            for name, f in fits.items():
                row[f"BIC {name}"] = f.bic
            k1 = fits["1st order"]
            row["k_app [1/min]"] = -k1.values[0]
            row["k_app 95% CI"] = f"{-k1.ci_high[0]:.4f} .. {-k1.ci_low[0]:.4f}"
            row["best textbook"] = min(fits, key=lambda n: fits[n].bic)
            row["rmse discovered"] = float(np.sqrt(disc.fit.rss / disc.fit.n_obs))
            row["rmse 1st order"] = float(np.sqrt(k1.rss / k1.n_obs))
            rows.append(row)
            curves[label] = (e, disc.model, fits["1st order"].model)
            print(label, "|", row["discovered"], "| best textbook:", row["best textbook"], flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "results" / "tables" / "case_study_4nip.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
    for ax, cat in zip(axes, "ABC"):
        keys = [k for k in curves if k.startswith(f"Type {cat}")]
        for j, k in enumerate(keys):
            e, md, m1 = curves[k]
            tt = np.linspace(0, e.t[-1], 200)
            ax.plot(e.t, e.C[:, 0], "o", color=COLORS[j], ms=5, label=k.split(": ")[1])
            yd = md.simulate(e.c0, tt)
            if yd is not None:
                ax.plot(tt, yd[:, 0], "-", color=COLORS[j], lw=1.6)
            y1 = m1.simulate(e.c0, tt)
            ax.plot(tt, y1[:, 0], ":", color=COLORS[j], lw=1.2)
        ax.set_title(f"Type {cat} catalyst", fontsize=10)
        ax.set_xlabel("time [min]")
        ax.legend(fontsize=7, title="solid: discovered, dotted: 1st order", title_fontsize=7)
    axes[0].set_ylabel("c(4-NiP) / c0")
    fig.text(0.01, -0.02, "Data: Groppe, Mueller & Nizkaya, Zenodo doi:10.5281/zenodo.17607756 (CC-BY-4.0)",
             fontsize=7, color=TEXT_2)
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "figures" / "case_study_4nip.png", dpi=160)
    print(df[["curve", "best textbook", "k_app [1/min]", "rmse discovered", "rmse 1st order"]].round(4).to_string())


if __name__ == "__main__":
    main()
