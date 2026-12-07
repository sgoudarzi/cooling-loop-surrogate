# Reduced-order surrogate of a liquid cooling loop

A Gaussian-Process surrogate that predicts steady-state cooling-loop
performance (junction-temperature proxy and cold-plate thermal resistance)
from operating conditions, in microseconds instead of solving the physics. It
is trained on samples of a [1D thermal-hydraulic loop model](#pipeline), and it
is the real-time rung of a multi-fidelity workflow: the kind of fast,
uncertainty-aware model a digital twin uses for monitoring, optimization, and
anomaly detection.

```
inputs (operating conditions)            outputs (performance)
  Q_chip      [W]                          T_wall  [°C]  (junction proxy)
  pump_speed  [-]        --> surrogate -->  R_th    [K/W] (+ uncertainty)
  T_cold_in   [°C]
```

## Accuracy

On 125 operating points held out from training, the surrogate reproduces the
1D model with R² = 1.00000 for both outputs (wall-temperature error ~3e-4 °C).

![Parity: surrogate vs. 1D model](figures/parity.png)

A note on honesty: near-perfect accuracy is *expected* here, because the 1D
model is a smooth, deterministic map and 500 samples cover it densely. The
accuracy is not the interesting result. The **method** is. The identical
Gaussian-Process workflow, trained on a few hundred expensive evaluations of a
model that has *no* closed form (a 3D CFD cold-plate run costing minutes each),
delivers the same microsecond inference and the same calibrated uncertainty.
This repo demonstrates that workflow end-to-end on a cheap, verifiable problem.

## Speed

Once trained, the surrogate predicts in **~9 µs**, about 10× faster than
re-solving the 1D model (~85 µs). The gain here is modest because the 1D model is already cheap. The same
workflow pays off when the training data come from a 3D CFD model that takes
seconds to minutes per case, where a microsecond prediction makes real-time
monitoring and control possible. That 3D comparison is not measured in this
repo.

## Uncertainty → anomaly detection

A Gaussian Process returns a confidence interval with every prediction. The
band collapses where the model has training data and widens where it does not,
so an operating point that lands in a high-uncertainty region is, by
construction, one the model has not seen: a candidate anomaly to flag.

![Predictive uncertainty](figures/uncertainty.png)

*(Shown on a deliberately sparse 1D slice so the mechanism is visible; the
production surrogate's band is uniformly tight inside its dense training
envelope.)*

## The surrogate recovers the physics

The Gaussian Process uses a separate length scale per input (ARD). A large
length scale means the output varies slowly with that input, which covers both
no dependence and a nearly linear one. The learned values are consistent with
the loop's physics. `R_th` depends **only** on pump speed, not on heat load or
coolant temperature, while `T_wall` rises almost linearly with heat load and
coolant temperature:

| target | Q_chip | pump_speed | T_cold_in |
|--------|-------:|-----------:|----------:|
| T_wall |  506   |    5.6     |   2463    |
| R_th   | 100000 |    1.7     |  100000   |

(`R_th = 1/hA + 1/(ṁ·cp)` is a function of flow alone. The surrogate was never
told this; it learned it from data. Exact length scales vary slightly between
runs and library versions.)

## Quickstart

```bash
git clone https://github.com/sgoudarzi/cooling-loop-surrogate.git
cd cooling-loop-surrogate
pip install -r requirements.txt

python rom_surrogate.py   # train, report held-out accuracy + speed, save model
python make_figures.py    # regenerate the figures above
python generate_data.py   # (optional) resample the 1D model -> rom_dataset.csv
```

`generate_data.py` needs `loop1d.py` (the 1D model) alongside it; the repo ships
a pre-generated `rom_dataset.csv` so the surrogate trains out of the box.

## Predicting with the trained model

```python
import joblib
models = joblib.load("rom_model.joblib")
# [Q_chip=900 W, pump_speed=0.85, T_cold_in=28 °C]
T_wall = models["T_wall"].predict([[900, 0.85, 28]])[0]
T_wall, sigma = models["T_wall"].predict([[900, 0.85, 28]], return_std=True)
```

<a name="pipeline"></a>
## Part of a multi-fidelity portfolio

- **3D**: conjugate-heat-transfer cold-plate CFD (high fidelity), planned, not yet published
- **1D**: thermal-hydraulic loop model (system level, fast) → https://github.com/sgoudarzi/cooling-loop-1d
- **ROM**: this surrogate (real-time, uncertainty-aware) → *here*

The 1D model generates the data; this surrogate makes it real-time. Swap the 1D
data source for 3D CFD samples and the same code becomes a CFD surrogate.

---

Built by Sahar Goudarzi · [LinkedIn](https://linkedin.com/in/sahargoudarzi)
