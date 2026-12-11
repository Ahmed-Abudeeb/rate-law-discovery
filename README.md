# Discovering chemical rate laws from concentration–time data

**Given noisy, sparsely sampled concentration–time profiles from a batch reactor, recover the rate
equations and the kinetic constants — without telling the algorithm the mechanism.**

<p align="center"><img src="results/figures/example_michaelis_menten.png" width="820"></p>

*Saturating (Michaelis–Menten / Langmuir–Hinshelwood) kinetics recovered from 3 experiments × 15 samples with
5 % noise. The algorithm was offered mass-action **and** rational rate laws and chose the saturating form by
BIC; parameters come with 95 % confidence intervals.*

<!--RESULTS-HEADLINE-->

---

## Contents

1. [Problem](#problem) · 2. [Method](#method) · 3. [Results](#results) · 4. [Real data](#real-data-4-nitrophenol-reduction) ·
5. [Temperature dependence](#temperature-dependence-arrhenius) · 6. [Limitations](#limitations) · 7. [How to run](#how-to-run) ·
8. [Repository layout](#repository-layout) · 9. [References](#references)

## Problem

Classic kinetic analysis starts from a *proposed* mechanism and fits its constants. Here the mechanism is the
unknown: from concentration–time data alone, find **which terms** appear in each species' rate law, then
estimate the constants with uncertainty. Benchmark systems (`src/ratelaw/systems.py`):

| system | true rate law |
|---|---|
| A → B, first order | r = k·A |
| A → B, second order | r = k·A² |
| A ⇌ B | r = k<sub>f</sub>·A − k<sub>r</sub>·B |
| A → B → C | r₁ = k₁·A, r₂ = k₂·B |
| parallel A → B, A → C | r₁ = k₁·A, r₂ = k₂·A² (selectivity depends on A) |
| A + B → C | r = k·A·B |
| S → P, Michaelis–Menten / LH | r = V<sub>max</sub>·S / (K<sub>m</sub> + S) — **not polynomial** |
| A → B → C at 330–360 K | k<sub>i</sub>(T) Arrhenius, E<sub>a</sub> = 60 and 90 kJ/mol |

Data are made realistic on purpose: **8, 15 or 30 samples** per run, **2, 3 or 6 runs** with randomised,
non-stoichiometric feeds, and **1–10 % measurement noise** (absolute, proportional to each species' range,
like a GC/HPLC calibration). The simulator is validated against closed-form solutions (Bateman equations,
Lambert-W solution of Michaelis–Menten, integrated second-order and bimolecular laws) in `tests/`.

## Method

All models — truth and discovered — share one representation (`RateModel`):

$$\frac{dc_i}{dt}=\frac{\sum_t N_{ti}\,m_t(\mathbf c)}{1+\sum_j D_{ji}\,c_j}$$

with mass-action monomials $m_t$ ∈ {A, B, C, A², AB, …}. $D=0$ is mass action; $D\neq0$ is saturating kinetics.

**Discovery pipeline** (`src/ratelaw/discover.py`), every decision made by an information criterion:

| step | what | why |
|---|---|---|
| library | monomials of order 1–2, **no constant term**, + "denominator" columns $c_j\,\dot c_i$ | elementary steps are uni-/bimolecular; no rate at zero concentration in a closed reactor; the implicit-SINDy trick makes saturating laws *linear* in the unknowns |
| regression form | **derivative** (finite differences · Savitzky–Golay · GCV smoothing spline) or **integral/weak** ($c(t)-c(t_0)=\int\Theta\,dt\,\xi$) | the integral form never differentiates noisy data; the rational columns become Stieltjes integrals $\int c_j\,dc_i$ and stay derivative-free |
| candidate supports | per equation: **best subset** of ≤ 4 terms (exhaustive) ∪ the PySINDy STLSQ threshold path | monomials along a decay curve are strongly collinear; one global threshold rarely isolates the truth in every equation |
| ranking | **decoupled simulation** (integrate one species, others = smoothed data) + NLS | the integral-form rows are cumulative ⇒ autocorrelated residuals ⇒ AIC/BIC over-fit on the regression residual |
| coupled search | full-ODE NLS refit, single & **pair** swaps, backward pruning | a wrong term in one equation is often compensated by a wrong term in another — only joint moves escape |
| criterion | **BIC** (AICc reported) | BIC is *consistent*: it finds the true structure as data grow; AIC admits each spurious term with ≈16 % probability |
| conservation laws | detect $w\cdot c=\text{const}$ (small-integer $w$, **von Neumann ratio test**), impose $W\cdot r(c)=0$ in the fits; run *with and without*, BIC decides | the data show A+B+C is conserved; SINDy alone does not know it and may pick a non-conserving model that extrapolates badly |
| parameters | NLS on the raw data (ODE simulation), 95 % Wald CIs, parameters tied by conservation counted once | regression coefficients are biased by derivative/integration errors |

**Baselines and alternatives**

* **Mass-action network enumeration** (`enumeration.py`) — the kineticist's classic: enumerate every network of
  ≤ 2 reactions from templates X→Y (k·X or k·X²), 2X→Y, X+Y→Z (231 networks for 3 species), screen them by a
  linear non-negative integral fit, refit the best 8 by simulation (log-parametrised, k > 0), select by BIC.
* **Symbolic regression** (PySR, `symbolic.py`) — free-form expressions over + − × ÷ fitted to spline
  derivatives; converted to a rational function with sympy so it is scored with the *same* structure metric.

### Design choices worth calling out

* **Hypotheses, not assumptions.** Conservation laws, the rational library and every term are *candidate
  hypotheses* tested by BIC. A falsely detected invariant (e.g. "A + 2C" on sparse data) distorts the fit and
  loses — the walkthrough notebook shows such a case.
* **A degenerate solution from stoichiometry.** In A+B→C, A+C and B+C are constant, so the rational
  library admits $1+\sum a_jc_j\equiv0$ with a *zero* numerator — a perfect but meaningless fit. Fixed with
  physics: denominator coefficients are adsorption/binding constants, $a_j\ge0$.
* **Reference-temperature Arrhenius form** $k=k_\mathrm{ref}\,e^{-E_a/R\,(1/T-1/T_\mathrm{ref})}$ with
  $T_\mathrm{ref}$ at the centre of the data, which removes the classic $A$–$E_a$ correlation.
* **Experimental design is part of identifiability.** With A₀ = B₀, k·A·B and k·A² are indistinguishable; the
  benchmark feeds are randomised and non-stoichiometric.

## Results

<!--RESULTS-->

## Real data: 4-nitrophenol reduction

<!--REALDATA-->

## Temperature dependence (Arrhenius)

<!--ARRHENIUS-->

## Limitations

<!--LIMITATIONS-->

## How to run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
python -m pytest                           # 36 tests: simulators vs analytic solutions, metrics, discovery
bash run_all.sh                            # every result in this README (≈3 h on 4 cores + ≈1 h PySR)
streamlit run app/streamlit_app.py         # upload a CSV, get the rate law
```

Use it as a library:

```python
from ratelaw.data import read_csv
from ratelaw.discover import discover_sindy

exps = read_csv("data/examples/consecutive_example.csv")   # columns: experiment, time, A, B, C
res = discover_sindy(exps, method="sindy-integral")          # or sindy-fd / sindy-sg / sindy-spline
print(res.summary())                                          # equations, BIC, parameters with 95% CIs
```

PySR installs Julia on first use (needs access to `julialang-s3.julialang.org` and `pkg.julialang.org`).
Everything else is pure Python; versions used for the results are pinned in `requirements.txt` (Python 3.13).

## Repository layout

```
src/ratelaw/        importable package
  systems.py          benchmark reactions (ground truth)      model.py       RateModel, Arrhenius model, ODE solver
  data.py             experiments, noise, CSV I/O             library.py     monomial libraries, structures
  derivatives.py      FD / Savitzky-Golay / spline            sindy.py       derivative & integral regression (PySINDy STLSQ)
  discover.py         full discovery pipeline                 fitting.py     NLS refit, CIs, AICc/BIC, balance constraints
  conservation.py     reaction-invariant detection            enumeration.py mass-action network baseline
  symbolic.py         PySR wrapper                            arrhenius.py   temperature workflow
  metrics.py          structure / parameter / prediction      realdata.py    4-nitrophenol loader
scripts/            run_benchmark.py · run_pysr.py · run_arrhenius.py · run_case_study.py · make_figures.py · build_notebooks.py
notebooks/          01 data → 02 walkthrough → 03 benchmark → 04 real data (executed, outputs embedded)
tests/              pytest suite
results/            figures/ and tables/ (benchmark.csv holds every run)
data/               real/ (cited, unmodified) and examples/ (synthetic, labelled as such)
app/                Streamlit app
```

## References

* S. L. Brunton, J. L. Proctor, J. N. Kutz, *Discovering governing equations from data by sparse identification of nonlinear dynamical systems*, PNAS 113 (2016) 3932.
* N. M. Mangan, S. L. Brunton, J. L. Proctor, J. N. Kutz, *Inferring biological networks by sparse identification of nonlinear dynamics*, IEEE Trans. Mol. Biol. Multi-Scale Commun. 2 (2016) 52 — implicit SINDy for rational dynamics.
* N. M. Mangan, J. N. Kutz, S. L. Brunton, J. L. Proctor, *Model selection for dynamical systems via sparse regression and information criteria*, Proc. R. Soc. A 473 (2017) 20170009.
* H. Schaeffer, S. G. McCalla, *Sparse model selection via integral terms*, Phys. Rev. E 96 (2017) 023302.
* B. M. de Silva et al., *PySINDy: a Python package for the sparse identification of nonlinear dynamical systems from data*, JOSS 5 (2020) 2104; A. A. Kaptanoglu et al., JOSS 7 (2022) 3994.
* M. Cranmer, *Interpretable machine learning for science with PySR and SymbolicRegression.jl*, arXiv:2305.01582 (2023).
* D. Bertsimas, A. King, R. Mazumder, *Best subset selection via a modern optimization lens*, Ann. Stat. 44 (2016) 813.
* O. A. Asbjørnsen, *Reaction invariants in the control of continuous chemical reactors*, Chem. Eng. Sci. 27 (1972) 709.
* J. von Neumann, *Distribution of the ratio of the mean square successive difference to the variance*, Ann. Math. Stat. 12 (1941) 367.
* R. E. Kass, A. E. Raftery, *Bayes factors*, J. Am. Stat. Assoc. 90 (1995) 773.
* **Data:** P. Groppe, V. Müller, T. Nizkaya, *Concentrations curves and fits for 4-NiP reduction using borohydride on Pt/SiO2 catalytic supraparticles*, Zenodo (2025), doi:[10.5281/zenodo.17607756](https://doi.org/10.5281/zenodo.17607756), CC-BY-4.0; paper arXiv:[2510.24176](https://arxiv.org/abs/2510.24176).

## License

Code: MIT (see `LICENSE`). The 4-nitrophenol data in `data/real/` are © their authors, CC-BY-4.0.
