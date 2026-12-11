# Example inputs (synthetic)

Synthetic data simulated with `ratelaw` (2% noise, 3 experiments × 15 samples), in the long format the
Streamlit app and `ratelaw.data.read_csv` accept:

```
experiment,time,A,B,C
0,0.0,1.234,0.101,0.022
...
```

* `consecutive_example.csv` — A → B → C, k1 = 0.8, k2 = 0.3 min⁻¹
* `michaelis_menten_example.csv` — S → P, Vmax = 0.4 mol/(L·min), Km = 0.5 mol/L

These are **simulated**, not measurements; the real dataset is in `../real/`.
