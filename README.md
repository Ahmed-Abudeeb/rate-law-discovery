# Discovering chemical rate laws from concentration–time data

**Given noisy, sparsely sampled concentration–time profiles from a batch reactor, recover the rate
equations and the kinetic constants — without telling the algorithm the mechanism.**

<p align="center"><img src="results/figures/example_michaelis_menten.png" width="820"></p>

*Saturating (Michaelis–Menten / Langmuir–Hinshelwood) kinetics recovered from 6 experiments × 30 samples with 5 %
noise (a benchmark dataset; this condition was recovered in 3/3 replicates). The algorithm was offered mass-action
**and** rational rate laws and chose the saturating form by BIC; it also detected S + P = const in the data.
K<sub>m</sub> = 0.43 (95 % CI 0.33–0.62, true 0.50), V<sub>max</sub> = 0.38 (true 0.40).*

**Headline results** (1 260 benchmark discoveries, 7 reaction systems, 1–10 % noise, 16–180 data points):

* **Integral-form SINDy** recovered the exact rate-law structure in **77 %** of all runs, **95 %** at 1 % noise and
  **93 %** with ≥ 3 experiments at ≤ 5 % noise; it is the only method that finds the non-polynomial
  **Michaelis–Menten law at ≥ 5 % noise** (33 % vs 0 % for every derivative-based variant).
* Recovered models have a median parameter error of **0.8 %** at 1–2 % noise and **5–7 %** at 10 % noise, and predict
  experiments at **2× the highest training feed over a 2× longer horizon** with a median NRMSE of **0.2 %**.
  Wrong structures extrapolate **~60× worse** (NRMSE 0.107 vs 0.0017) — the mechanism matters, not the curve fit.
* A mass-action **enumeration** baseline is the most reliable on mass-action systems (80 % overall, 15× faster) but
  by construction cannot express saturating kinetics (0 %); **PySR** symbolic regression recovered 6 % of structures.
* **Arrhenius** from four temperatures: activation energies within **0.8 %** of the truth (60.0/60.2 and 90.7/89.8
  kJ/mol vs 60/90), prediction NRMSE **0.8 %** at an unseen temperature and **0.2 %** on a non-isothermal ramp.
* **Real data** (4-nitrophenol reduction, Zenodo): on 8 of 10 curves the discovered laws beat the textbook
  pseudo-first-order fit by **1.3–11× in RMSE (median 7.5×)** and flag a reaction stall caused by an unmeasured species.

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

<p align="center"><img src="results/figures/phase_diagram_methods.png" width="100%"></p>

*Phase diagram of exact structure recovery (all seven systems pooled, 3 replicates per cell). Integral SINDy
dominates in the low-noise / enough-data corner; enumeration degrades least with noise because its hypothesis
space is small and stoichiometrically consistent.*

| method | exact structure | term F1 | median param. error* | median NRMSE interp. | median NRMSE extrap. | median runtime |
|---|---:|---:|---:|---:|---:|---:|
| SINDy, finite differences | 71.8 % | 0.84 | 1.3 % | 0.004 | 0.003 | 9.0 s |
| SINDy, Savitzky–Golay | 73.4 % | 0.85 | 1.5 % | 0.004 | 0.003 | 8.9 s |
| SINDy, smoothing spline | 70.2 % | 0.85 | 1.3 % | 0.005 | 0.004 | 8.8 s |
| **SINDy, integral (weak) form** | **77.4 %** | 0.88 | 1.6 % | **0.003** | 0.003 | 8.6 s |
| Mass-action enumeration | 79.8 % | 0.92 | 1.6 % | 0.004 | 0.003 | 0.6 s |
| Symbolic regression (PySR)† | 6.3 % | — | — | — | 0.240 | 9.4 s |

\* over exactly recovered models · † 'medium' data at 1/5/10 % noise only (63 runs); the SINDy variants score
71–78 % on that same subset (`results/tables/pysr_comparison.md`). NRMSE is normalised by each species' range.

<p align="center"><img src="results/figures/success_by_system.png" width="100%"></p>

<p align="center"><img src="results/figures/errors_vs_noise.png" width="100%"></p>

**What the benchmark says**

* **Noise, then data, then derivatives.** Every method loses accuracy with noise; adding experiments helps more than
  any derivative trick (integral SINDy: 43 % → 95 % at 5 % noise going from 2×8 to 6×30 samples).
* **The integral form wins where it matters** — saturating kinetics and low noise — because it never differentiates
  noisy data. It is *not* uniformly best: for intermediates (B in A→B→C) its cumulative rows are dominated by the
  large early signal and the true support can rank low in the regression pre-filter (notebook 02 shows such a case,
  where finite differences succeed).
* **Hardest systems:** parallel first/second-order reactions (A and A² are nearly collinear along one decay) and
  A ⇌ B at 10 % noise (the reverse rate is a small correction to an equilibrium that noise blurs).
* **Enumeration vs SINDy** is a real trade-off: enumeration's stoichiometrically consistent hypothesis space is a
  strong prior (robust at 10 % noise, 100 % on parallel reactions) but it cannot propose anything outside its
  templates — it misses Michaelis–Menten *every time*. SINDy with a rational library can.
* **PySR** found the Michaelis–Menten form unaided on clean data but mostly proposed physically impossible terms
  (constants: a rate at zero concentration in a closed reactor) or higher-order corrections; a symbolic search
  without chemical constraints is not competitive on sparse, noisy kinetic data.

Every run (structure found, errors, runtime) is in `results/tables/benchmark.csv`.

## Real data: 4-nitrophenol reduction

Data: P. Groppe, V. Müller, T. Nizkaya, Zenodo (2025), doi:[10.5281/zenodo.17607756](https://doi.org/10.5281/zenodo.17607756),
CC-BY-4.0 — UV-vis decay of 4-nitrophenol (4-NiP) reduced by excess NaBH₄ over three Pt/SiO₂ supraparticle
catalysts; 10 curves × 8 samples, normalised by c₀. Copied unmodified with checksums to `data/real/`.

> ⚠️ The CSV `time` column is a sample index (0–7), **not minutes**. The real sampling times (0, 2, 5, 8, 11, 15, 21,
> 30 min for types A/B) come from the authors' notebook; using the index as time would have distorted every rate
> constant. `ratelaw.realdata.load_4nip` applies the mapping.

<p align="center"><img src="results/figures/case_study_4nip.png" width="100%"></p>

* **Types A/B:** discovery returns ċ = a·c − b·c² (or an equivalent saturating form) and beats the standard
  pseudo-first-order "k<sub>app</sub>" analysis of this reaction by **1.3–11× in RMSE** (median 7.5×; e.g. 0.0168
  vs 0.110 for type A at 0.075 mmol/g Ca²⁺). For type A the rate vanishes at c = a/b > 0: the model predicts that the reaction
  **stalls at a plateau**. A positive first-order term is not an elementary step — it is an *effective* law
  flagging a hidden variable, consistent with the authors' mechanism in which the rate is limited by dissolved
  H₂ that is produced and lost during the run but not measured.
* **Type C** collapses abruptly at ≈ 8–10 min; no smooth one-species rate law reproduces it (the authors model a
  switch at a "bubbling time"). The honest conclusion is *"measure more species"*, not a better curve fit.

Table: `results/tables/case_study_4nip.csv` · notebook: `notebooks/04_real_data_4nip.ipynb`.

## Temperature dependence (Arrhenius)

A → B → C with E<sub>a</sub> = 60 and 90 kJ/mol; 3 isothermal experiments × 15 samples at each of 330, 340, 350 and
360 K, 2 % noise. Structure discovered independently at each temperature and voted (3 of 4 temperatures gave the
true network); then one global fit over all temperatures in the reference-temperature form.

<p align="center"><img src="results/figures/arrhenius.png" width="100%"></p>

| coefficient | E<sub>a</sub> global fit [kJ/mol] | 95 % CI | E<sub>a</sub> true | two-step (ln k vs 1/T) |
|---|---:|---|---:|---:|
| dA/dt : A | 60.05 | 57.9 – 62.2 | 60 | 59.27 |
| dB/dt : A | 60.23 | 58.6 – 61.8 | 60 | 60.84 |
| dB/dt : B | 90.69 | 88.8 – 92.6 | 90 | 91.64 |
| dC/dt : B | 89.78 | 88.6 – 90.9 | 90 | 89.68 |

Prediction NRMSE: **0.8 %** isothermal at 370 K (outside the training range) and **0.2 %** on a 330 → 375 K ramp
(non-isothermal).

## Limitations

* **Synthetic ground truth.** The benchmark measures recovery where the truth is known; the real-data case shows
  how the conclusions change when it is not (hidden species, regime changes).
* **Library-bound.** SINDy finds only what its library can express: monomials of order ≤ 2 and single-site
  denominators $1+\sum a_jc_j$. Squared LH denominators $(1+K_AA+K_BB)^2$, inhibition terms, fractional orders
  and catalyst deactivation are outside it. The enumeration baseline is limited to ≤ 2 reactions from four
  templates (combinatorial cost).
* **Isothermal batch data with known feeds.** Models are simulated from the known initial charge (for CSV input
  the smoothed first sample is used); no flow terms, no transport limitations, no initial-condition estimation.
* **Sparse data remains hard.** With 2 experiments × 8 samples, success drops to 29–95 % depending on noise and
  method, and BIC sometimes accepts a small extra term that the data genuinely support (see notebook 02) —
  automated discovery proposes, the kineticist judges.
* **Uncertainty is local.** Confidence intervals are linearised (Wald); for strongly non-linear parameters such as
  K<sub>m</sub> a profile-likelihood interval would be more accurate. Structural uncertainty (which model) is reported
  through the ranked candidate list, not propagated into parameter CIs.
* **Arrhenius fit per coefficient.** The same reaction's coefficients in different species balances are fitted
  independently (they agree within CIs, but a slight mass imbalance remains at extrapolated temperatures); tying
  them via the detected conservation law is a natural extension.
* **Benchmark size.** 3 replicates per cell — percentages have roughly ±15–25 points sampling uncertainty per cell,
  less for pooled numbers.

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
