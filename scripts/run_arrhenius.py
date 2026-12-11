"""Non-isothermal case: discover A -> B -> C at four temperatures, fit Arrhenius, extrapolate.

Outputs ``results/tables/arrhenius_*.csv`` and ``results/figures/arrhenius_*.png``.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ratelaw.arrhenius import discover_arrhenius  # noqa: E402
from ratelaw.data import DATA_LEVELS, simulate_experiments  # noqa: E402
from ratelaw.model import R_GAS  # noqa: E402
from ratelaw.plotting import COLORS, style  # noqa: E402
from ratelaw.systems import arrhenius_consecutive  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "results" / "figures"
TAB = ROOT / "results" / "tables"


def main(noise: float = 0.02, level: str = "medium", seed: int = 7) -> None:
    warnings.filterwarnings("ignore")
    style()
    sysA = arrhenius_consecutive()
    rng = np.random.default_rng(seed)
    lv = DATA_LEVELS[level]
    exps_by_T = {}
    for T in sysA.T_train:
        c0s = sysA.at(T).sample_c0(rng, lv.n_experiments)
        exps_by_T[T] = simulate_experiments(sysA.model.at(T), c0s, sysA.t_end, lv.n_points, noise, rng,
                                            sysA.species, T=T)
    res = discover_arrhenius(exps_by_T)
    print("votes:", res.votes)
    true = sysA.params
    truth_Ea = {"dA: A": true["Ea1"], "dB: A": true["Ea1"], "dB: B": true["Ea2"], "dC: B": true["Ea2"]}

    rows = []
    for d in res.global_table:
        rows.append({
            "coefficient": d["parameter"], "k_ref (global)": d["k_ref"],
            "Ea global [kJ/mol]": d["Ea_kJ_mol"], "Ea 95% CI low": d["Ea_ci95"][0], "Ea 95% CI high": d["Ea_ci95"][1],
            "Ea true [kJ/mol]": truth_Ea.get(d["parameter"], np.nan),
        })
    two = {d["parameter"]: d for d in res.two_step}
    for r in rows:
        d = two.get(r["coefficient"])
        r["Ea two-step [kJ/mol]"] = d["Ea_kJ_mol"] if d else np.nan
    df = pd.DataFrame(rows)
    df.to_csv(TAB / "arrhenius_parameters.csv", index=False)
    print(df.round(3).to_string(index=False))

    # predictions: unseen temperature (isothermal) and a temperature ramp (non-isothermal)
    t = np.linspace(0, sysA.t_end, 60)
    c0 = np.array([1.5, 0.0, 0.0])
    ramp = lambda tt: 330.0 + 45.0 * tt / sysA.t_end  # noqa: E731  330 -> 375 K
    cases = {f"isothermal {sysA.T_test:g} K (unseen)": sysA.T_test, "ramp 330 -> 375 K": ramp}
    metrics = {}
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, (label, T) in zip(axes[1:], cases.items()):
        yt = sysA.model.simulate(c0, t, T)
        yp = res.global_model.simulate(c0, t, T)
        metrics[label] = float(np.sqrt(np.mean(((yp - yt) / yt.max(axis=0)) ** 2)))
        for j, sp in enumerate(sysA.species):
            ax.plot(t, yt[:, j], color=COLORS[j], lw=2, alpha=0.35)
            ax.plot(t, yp[:, j], "--", color=COLORS[j], lw=1.5, label=sp)
        ax.set_title(f"{label}\nNRMSE = {metrics[label]:.3f}", fontsize=10)
        ax.set_xlabel("time [min]")
    axes[1].set_ylabel("concentration [mol/L]")
    axes[1].legend(title="solid: truth, dashed: model", fontsize=8, title_fontsize=8)

    ax = axes[0]
    temps = np.array(sorted(res.per_T))
    names = res.per_T[temps[0]].param_names
    for j, (name, marker) in enumerate([("dA: A", "o"), ("dC: B", "s")]):
        if name not in names:
            continue
        jj = names.index(name)
        k = np.array([abs(res.per_T[T].values[jj]) for T in temps])
        se = np.array([res.per_T[T].stderr[jj] for T in temps])
        ax.errorbar(1000 / temps, np.log(k), yerr=1.96 * se / k, fmt=marker, color=COLORS[j], capsize=3,
                    label=f"{name} (per-T fit)")
        g = next(d for d in res.global_table if d["parameter"] == name)
        Tg = np.linspace(325, 375, 50)
        kfit = abs(g["k_ref"]) * np.exp(-g["Ea_kJ_mol"] / R_GAS * (1 / Tg - 1 / res.global_model.T_ref))
        ax.plot(1000 / Tg, np.log(kfit), color=COLORS[j], lw=1.5, label=f"Ea = {g['Ea_kJ_mol']:.1f} kJ/mol")
    ax.axvline(1000 / sysA.T_test, color="0.6", ls=":", lw=1)
    ax.text(1000 / sysA.T_test, ax.get_ylim()[0], " test T", color="0.4", fontsize=8, va="bottom")
    ax.set_xlabel("1000 / T [1/K]")
    ax.set_ylabel("ln k")
    ax.set_title("Arrhenius plot (true Ea: 60 and 90 kJ/mol)", fontsize=10)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "arrhenius.png", dpi=160)
    (TAB / "arrhenius_summary.json").write_text(json.dumps(
        {"noise": noise, "level": level, "votes": res.votes, "structure": res.structure,
         "T_ref": res.global_model.T_ref, "prediction_nrmse": metrics}, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
