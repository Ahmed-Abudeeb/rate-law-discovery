"""Create and execute the story notebooks in ``notebooks/`` (outputs embedded).

    python scripts/build_notebooks.py            # all notebooks
    python scripts/build_notebooks.py 02         # only those whose name contains "02"
"""

from __future__ import annotations

import sys
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks"

SETUP = """\
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from ratelaw.plotting import style, COLORS
style()
pd.set_option("display.precision", 4)"""

NOTEBOOKS: dict[str, list[tuple[str, str]]] = {
    "01_simulators_and_data.ipynb": [
        ("md", """# 1 · Benchmark reactions and realistic data

The goal of the project: given concentration–time data from a batch reactor, **recover the rate law
(structure + constants) without telling the algorithm the answer**. To measure success we need ground
truth, so we first simulate seven classic kinetic systems and corrupt the data the way a real lab would.

Every system — and every model the algorithms will later discover — is a `RateModel`:

$$\\frac{dc_i}{dt} = \\frac{\\sum_t N_{ti}\\, m_t(c)}{1 + \\sum_j D_{ji}\\, c_j}$$

with mass-action monomials $m_t$ (A, B, A², A·B, …). $D = 0$ gives mass action; $D \\neq 0$ gives
saturating Michaelis–Menten / Langmuir–Hinshelwood kinetics."""),
        ("code", SETUP + """
from ratelaw.systems import ISOTHERMAL_SYSTEMS, get_system
for name, f in ISOTHERMAL_SYSTEMS.items():
    s = f()
    print(f"{name:17s} {s.description}")
    for line in s.model.equations():
        print("    ", line)"""),
        ("md", """## The simulator is validated against closed-form solutions

`tests/test_simulators.py` checks the integrator against the analytic solutions: exponential decay,
1/(1/A₀+kt), the reversible approach to equilibrium, the Bateman equations for A→B→C, the integrated
bimolecular law and the Lambert-W solution of Michaelis–Menten. Here is the last one:"""),
        ("code", """from scipy.special import lambertw
s = get_system("michaelis_menten"); vmax, km = s.params["Vmax"], s.params["Km"]
t = np.linspace(0, 12, 200)
y = s.model.simulate(np.array([2.0, 0.0]), t)
exact = km * lambertw(2.0 / km * np.exp((2.0 - vmax * t) / km)).real
print("max |simulated - exact| =", np.abs(y[:, 0] - exact).max())"""),
        ("md", """## Making the data realistic

* **Sparse sampling** — 8, 15 or 30 samples per experiment (`sparse` / `medium` / `rich`).
* **Several experiments** with *non-stoichiometric, randomised* feeds (2, 3 or 6). With A₀ = B₀ in A+B→C,
  A ≡ B for all t and $kAB$ is indistinguishable from $kA^2$ — no algorithm could recover the structure.
  Experimental design is part of identifiability.
* **Measurement noise** of 1–10 % of each species' range: an *absolute* error proportional to the
  calibration range, as for GC/HPLC. Purely relative noise would make late-time data unrealistically clean."""),
        ("code", """from ratelaw.data import make_dataset, DATA_LEVELS
s = get_system("consecutive")
fig, axes = plt.subplots(1, 3, figsize=(13, 3.4), sharey=True)
for ax, noise in zip(axes, [0.01, 0.05, 0.10]):
    exps = make_dataset(s, DATA_LEVELS["medium"], noise, seed=1)
    e = exps[0]
    for j, sp in enumerate(s.species):
        ax.plot(e.t, e.C_true[:, j], color=COLORS[j], lw=3, alpha=0.3)
        ax.plot(e.t, e.C[:, j], "o", color=COLORS[j], ms=4, label=sp)
    ax.set_title(f"A→B→C, {noise:.0%} noise, 15 samples"); ax.set_xlabel("time [min]")
axes[0].set_ylabel("concentration [mol/L]"); axes[0].legend(); plt.show()"""),
        ("md", """With 15 samples and 10 % noise, the intermediate B is barely visible above the noise — this is the
regime where the methods start to differ."""),
    ],
    "02_discovery_walkthrough.ipynb": [
        ("md", """# 2 · How the discovery pipeline works — step by step

We take one noisy dataset of A→B→C and follow every decision the algorithm makes. Nothing in the
pipeline knows the true mechanism; every choice is made by an information criterion."""),
        ("code", SETUP + """
from ratelaw.systems import get_system
from ratelaw.data import make_dataset, DATA_LEVELS
import sys; sys.path.insert(0, "../scripts")
from run_benchmark import seed_for
s = get_system("consecutive")
# the benchmark's dataset for (A->B->C, 5% noise, medium data, replicate 0)
exps = make_dataset(s, DATA_LEVELS["medium"], 0.05, seed=seed_for("consecutive", 0.05, "medium", 0))
print(len(exps), "experiments,", exps[0].t.size, "samples each, 5% noise")"""),
        ("md", """## Step 0 — conservation laws, straight from the data

In a closed batch reactor some linear combinations $w\\cdot c$ are constant (atom/mass balances,
*reaction invariants*). We test every small-integer $w$ with the **von Neumann ratio** (successive
differences vs deviation from the mean): a conserved quantity looks like pure noise around a constant."""),
        ("code", """from ratelaw.conservation import detect_invariants
inv = detect_invariants(exps)
print("detected:", inv.describe(s.species))"""),
        ("md", """Detected invariants are only **hypotheses**: discovery runs with and without them, imposing them as a
soft constraint $W\\cdot r(c)=0$ in the fits, and BIC decides. A falsely detected invariant distorts the
fit and loses.

## Step 1 — the regression problem (integral / weak form)

SINDy regresses rates on a library of candidate terms. Instead of differentiating noisy data we
integrate: $c_i(t_k)-c_i(t_0) = \\int_{t_0}^{t_k}\\Theta(c)\\,dt\\;\\xi_i$. The library holds the 9
mass-action monomials of order ≤ 2 (no constant: no rate at zero concentration in a closed reactor)
plus 3 'denominator' columns $\\int c_j\\,dc_i$ that let the same linear regression express
saturating kinetics (implicit-SINDy trick)."""),
        ("code", """from ratelaw.sindy import Scaling, build_problem
from ratelaw.library import monomial_name
sc = Scaling.from_experiments(exps)
prob = build_problem(exps, sc, form="integral", rational=True)
cols = [monomial_name(tuple(m), s.species) for m in prob.monos] + [f"den {x}" for x in s.species]
print("library columns:", cols)
print("rows per equation:", prob.Theta[0].shape[0])"""),
        ("md", """## Step 2 — candidate supports per equation

For every species: all supports with ≤ 4 terms (best-subset, ~800 tiny least-squares problems) plus the
supports on PySINDy's STLSQ threshold path. They are pre-ranked by the regression residual, then refitted
by **decoupled simulation** (that species integrated with the others replaced by their smoothed
profiles), whose residuals are close to independent measurement errors — unlike the cumulative rows of
the integral form, which are strongly autocorrelated and make AIC/BIC over-fit."""),
        ("code", """from ratelaw.discover import discover_sindy
res = discover_sindy(exps, "sindy-integral")
print(res.summary())
print()
print("true model:"); print(*s.model.equations(), sep="\\n")"""),
        ("md", """## Step 3 — coupled refit, swap search, pruning, hypothesis test

The best per-equation supports are combined, simulated as a coupled ODE system from the known feeds,
refitted by nonlinear least squares, improved by single/pair swaps and backward pruning — all judged by
**BIC**, which is *consistent* (finds the true structure as data grow), whereas AIC admits each
irrelevant term with ≈16 % probability. The table shows the conservation-law hypotheses that were tested:"""),
        ("code", """pd.DataFrame([c for c in res.candidates if "hypothesis" in c])"""),
        ("md", """**Reading the result.** The selected model is the true A→B→C network plus one small extra term,
$\pm 0.0047\,C^2$ in the B and C balances (≈1.5 % of $k_2$ at the concentrations involved). On *these*
45 noisy points BIC genuinely prefers it over the true network (compare the enumeration baseline's BIC
for A→B→C below), so this is what the data support — not a search failure. This is the realistic end
point of automated discovery: the algorithm proposes, the kineticist judges. Here the term is tiny,
mass-balanced, and its removal barely changes the predictions; in the benchmark it counts as a failure.
The rate constants of the true terms are recovered within 2–5 % with 95 % CIs that cover the truth."""),
        ("md", """## Same data, other methods

Derivative-based SINDy variants, the mass-action enumeration baseline and an ablation without the
conservation-law step:"""),
        ("code", """from ratelaw.enumeration import enumerate_networks
from ratelaw.metrics import structure_match
from ratelaw.library import structure_to_str
rows = []
for m in ["sindy-fd", "sindy-sg", "sindy-spline", "sindy-integral"]:
    for cons in ["auto", "off"]:
        r = discover_sindy(exps, m, conservation=cons)
        rows.append({"method": m, "conservation": cons, "exact": structure_match(r.model.structure(), s.model.structure()),
                     "structure": structure_to_str(r.model.structure(), s.species), "BIC": r.fit.bic})
en = enumerate_networks(exps)
rows.append({"method": "enumeration", "conservation": "built in", "exact": structure_match(en.model.structure(), s.model.structure()),
             "structure": structure_to_str(en.model.structure(), s.species), "BIC": en.best.fit.bic})
pd.DataFrame(rows)"""),
        ("md", """## A harder dataset — and an honest failure

Another random draw (seed 3) of the same design. Here the integral form ranks the true support of the
intermediate B only 10th among the two-term candidates of its regression pre-filter (the cumulative
rows are dominated by the large early signal and are ill-conditioned for an intermediate), so it never
reaches the coupled stage — while finite differences rank it 3rd. No method is best everywhere."""),
        ("code", """exps3 = make_dataset(s, DATA_LEVELS["medium"], 0.05, seed=3)
rows3 = []
for m in ["sindy-fd", "sindy-spline", "sindy-integral"]:
    r = discover_sindy(exps3, m)
    rows3.append({"method": m, "exact": structure_match(r.model.structure(), s.model.structure()),
                  "structure": structure_to_str(r.model.structure(), s.species), "BIC": r.fit.bic})
pd.DataFrame(rows3)"""),
        ("code", """print("Enumeration baseline (first dataset), best network:")
print(*en.best.describe(), sep="\\n")
pd.DataFrame(en.ranking).head(5)"""),
    ],
    "03_benchmark_results.ipynb": [
        ("md", """# 3 · Benchmark: when does discovery work?

`scripts/run_benchmark.py` runs every method on 7 systems × 4 noise levels × 3 data amounts × 3
replicates (1 260 discoveries, identical datasets for every method). Metrics: exact structure
recovery, term-level F1, parameter error of exactly recovered models, and prediction error on held-out
feeds — inside the training range (*interpolation*) and at 1–2× the highest training feed over a 2×
longer horizon (*extrapolation*)."""),
        ("code", SETUP + """
from pathlib import Path
from IPython.display import Image, Markdown, display
R = Path("../results")
df = pd.read_csv(R / "tables/benchmark.csv")
print(len(df), "runs")
display(Markdown((R / "tables/summary_overall.md").read_text()))"""),
        ("code", """display(Image(R / "figures/phase_diagram_methods.png"))"""),
        ("code", """display(Image(R / "figures/success_by_system.png"))
display(Markdown((R / "tables/summary_by_system.md").read_text()))"""),
        ("code", """display(Image(R / "figures/errors_vs_noise.png"))"""),
        ("md", """## Symbolic regression (PySR)

PySR searches free-form expressions (`+ − × ÷`), so it can find saturating laws without a library —
but it also happily proposes constant terms and higher-order corrections that no closed batch reactor
can have. Compared on the 'medium' data subset:"""),
        ("code", """p = R / "tables/pysr_comparison.md"
display(Markdown(p.read_text()) if p.exists() else Markdown("_PySR results not available._"))
py = pd.read_csv(R / "tables/pysr.csv") if (R / "tables/pysr.csv").exists() else pd.DataFrame()
py[["system", "noise", "rep", "exact", "expressions"]].head(12) if len(py) else None"""),
        ("md", """## Temperature dependence (Arrhenius)

A→B→C at 330/340/350/360 K (2 % noise, 3 experiments × 15 samples per temperature): the structure is
discovered per temperature and voted on, then a global fit across all temperatures estimates
$k_\\mathrm{ref}$ and $E_a$ for every coefficient. The model is then tested at an unseen 370 K and on a
330→375 K temperature ramp (non-isothermal)."""),
        ("code", """display(pd.read_csv(R / "tables/arrhenius_parameters.csv"))
display(Image(R / "figures/arrhenius.png"))"""),
    ],
    "04_real_data_4nip.ipynb": [
        ("md", """# 4 · Real data: catalytic reduction of 4-nitrophenol

Data: P. Groppe, V. Müller, T. Nizkaya, Zenodo (2025), doi:10.5281/zenodo.17607756, CC-BY-4.0 —
UV-vis decay of 4-nitrophenol (4-NiP) reduced by NaBH₄ on three Pt/SiO₂ supraparticle catalysts.
8 samples per curve, normalised by $c_0$. NaBH₄ is in ~1660-fold excess.

⚠️ The CSV `time` column is a *sample index*; the real times (0, 2, 5, 8, 11, 15, 21, 30 min for types
A/B) come from the authors' notebook — `ratelaw.realdata.load_4nip` applies this mapping.

The textbook analysis of this reaction fits a pseudo-first-order $k_\\mathrm{app}$. What does
unsupervised discovery say?"""),
        ("code", SETUP + """
from pathlib import Path
from IPython.display import Image, display
R = Path("../results")
cs = pd.read_csv(R / "tables/case_study_4nip.csv")
cs[["curve", "discovered", "best textbook", "k_app [1/min]", "rmse discovered", "rmse 1st order"]]"""),
        ("code", """display(Image(R / "figures/case_study_4nip.png"))"""),
        ("md", """## Interpretation

* **Types A and B** — discovery returns $\\dot c = a c - b c^2$ (or an equivalent saturating form) and
  beats pseudo-first-order by a factor 1.3–11 in RMSE (median 7.5). For type A the rate vanishes at $c = a/b > 0$: the
  model says the reaction **stalls at a plateau**. A positive first-order term is not an elementary
  step; it is an *effective* law flagging a hidden variable — consistent with the authors' mechanism, in
  which the rate is limited by dissolved H₂ that is produced and lost during the run but not measured.
* **Type C** shows an abrupt collapse at ≈ 8–10 min that no smooth one-species rate law reproduces;
  the authors model it with a switch at a "bubbling time". Discovery from 4-NiP alone cannot find that
  mechanism — the honest conclusion is *"more species must be measured"*, not a better curve fit.
* With a single observed species and 8 points per curve, parameters are curve-specific; claims about
  the effect of the Ca²⁺ loading should be made from repeated runs, which this dataset does not contain."""),
    ],
}


def build(only: str | None = None) -> None:
    NB.mkdir(exist_ok=True)
    for name, cells in NOTEBOOKS.items():
        if only and only not in name:
            continue
        nb = nbf.v4.new_notebook()
        nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
        nb.cells = [nbf.v4.new_markdown_cell(src) if kind == "md" else nbf.v4.new_code_cell(src) for kind, src in cells]
        NotebookClient(nb, timeout=1800, kernel_name="python3", resources={"metadata": {"path": str(NB)}}).execute()
        nbf.write(nb, NB / name)
        print("wrote", NB / name, flush=True)


if __name__ == "__main__":
    build(sys.argv[1] if len(sys.argv) > 1 else None)
