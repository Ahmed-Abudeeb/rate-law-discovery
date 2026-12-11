# 4-Nitrophenol reduction on Pt/SiO2 supraparticles (real data)

**Source:** P. Groppe, V. Müller, T. Nizkaya, *Concentrations curves and fits for 4-NiP reduction using
borohydride on Pt/SiO2 catalytic supraparticles (kinetic model with two reduction mechanisms and H2 transport)*,
Zenodo (2025), doi:[10.5281/zenodo.17607756](https://doi.org/10.5281/zenodo.17607756). License: CC-BY-4.0.
Associated paper: arXiv:[2510.24176](https://arxiv.org/abs/2510.24176).

The three CSV files are copied **unmodified** (checksums in `SHA256SUMS`).

| file | catalyst | columns (one curve each) |
|---|---|---|
| `data_TypeA.csv` | Type A supraparticles (182 nm SiO2) | Ca²⁺ loading 0, 0.025, 0.05, 0.075 mmol/g |
| `data_TypeB.csv` | Type B supraparticles (19 nm SiO2) | Ca²⁺ loading 0, 0.1, 0.15, 0.25 mmol/g |
| `data_TypeC.csv` | Type C (ALD Pt) | 15 and 30 ALD cycles |

Values are normalised concentrations c(4-NiP)/c⁰ with c⁰ = 6.5e-5 mol/L (UV-vis).

**Important:** the `time` column of the A and B files is a *sample index* (0…7), not minutes. The authors'
notebook (`fit_data.ipynb` in the same record) gives the sampling times
`[0, 2, 5, 8, 11, 15, 21, 30]` min for types A and B and `[0, 2, …, 14]` min for type C.
`ratelaw.realdata.load_4nip()` applies this mapping.

NaBH4 is in large excess (c⁰(NaBH4)/c⁰(4-NiP) ≈ 1660), so the reaction is pseudo-first-order in
borohydride. The authors' mechanism also involves dissolved H₂ produced by borohydride hydrolysis,
which is **not measured**.
