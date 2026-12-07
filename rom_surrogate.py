"""
rom_surrogate.py: a reduced-order (surrogate) model of the cooling loop.

Trains Gaussian-Process regressors that map operating conditions to
steady-state performance, learned from samples of the 1D thermal-hydraulic
model (rom_dataset.csv).  Once trained, the surrogate predicts in microseconds
instead of solving the loop, which is what makes real-time digital-twin
monitoring, optimization loops, and anomaly detection feasible.

A Gaussian Process is used because it (a) fits smooth low-dimensional maps with
little data and (b) returns a calibrated uncertainty with every prediction --
the basis for flagging operating points the model has not seen (anomalies).

    python rom_surrogate.py     # train, evaluate on held-out data, benchmark, save

Inputs  (features) : Q_chip [W], pump_speed [-], T_cold_in [degC]
Outputs (targets)  : T_wall [degC]  (junction-temperature proxy)
                     R_th   [K/W]   (cold-plate thermal resistance)
"""

import time
import warnings
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.exceptions import ConvergenceWarning

# When a target ignores an input (e.g. R_th depends only on flow, not on heat
# load or coolant temperature), the GP's per-dimension length scale for that
# input is driven to its bound -- a benign artifact, not a fit problem. The
# held-out R^2 / MAE below are the real check that the fit is good.
warnings.filterwarnings("ignore", category=ConvergenceWarning)

FEATURES = ["Q_chip", "pump_speed", "T_cold_in"]
TARGETS = ["T_wall", "R_th"]


def build_gp() -> Pipeline:
    """Standardize inputs, then an RBF Gaussian Process.

    The 1D model is deterministic, so instead of fitting an explicit noise
    term we add a small jitter (alpha) for numerical stability and let the GP
    interpolate. Per-dimension length scales (ARD) let it weight each input.
    """
    kernel = (ConstantKernel(1.0, (1e-3, 1e6))
              * RBF(length_scale=[1.0, 1.0, 1.0],
                    length_scale_bounds=(1e-2, 1e5)))
    gp = GaussianProcessRegressor(kernel=kernel, alpha=1e-8, normalize_y=True,
                                  n_restarts_optimizer=5, random_state=0)
    return Pipeline([("scale", StandardScaler()), ("gp", gp)])


def train_and_evaluate(csv: str = "rom_dataset.csv"):
    df = pd.read_csv(csv)
    X = df[FEATURES].values
    Xtr, Xte, df_tr, df_te = train_test_split(
        X, df, test_size=0.25, random_state=0)

    models, report = {}, {}
    for tgt in TARGETS:
        model = build_gp()
        model.fit(Xtr, df_tr[tgt].values)
        pred = model.predict(Xte)
        true = df_te[tgt].values
        report[tgt] = dict(
            r2=r2_score(true, pred),
            mae=mean_absolute_error(true, pred),
            mape=float(np.mean(np.abs((pred - true) / true)) * 100),
        )
        models[tgt] = model

    return models, report, (Xte, df_te)


def benchmark(models, csv: str = "rom_dataset.csv"):
    """Surrogate inference speed vs. solving the 1D model from scratch."""
    df = pd.read_csv(csv)
    X = df[FEATURES].values

    # Surrogate: amortized cost over a large batch
    N = 20000
    Xb = X[np.random.randint(0, len(X), N)]
    t0 = time.perf_counter()
    models["T_wall"].predict(Xb)
    dt_sur = (time.perf_counter() - t0) / N

    # 1D solver: cost of one full solve (hydraulic + steady thermal)
    try:
        from loop1d import Loop, solve_hydraulic, solve_steady
        t0 = time.perf_counter()
        reps = 200
        for i in range(reps):
            lp = Loop()
            lp.Q_chip, lp.pump.speed, lp.T_cold_in = X[i % len(X)]
            m = solve_hydraulic(lp)
            solve_steady(lp, m)
        dt_sol = (time.perf_counter() - t0) / reps
        return dt_sur, dt_sol
    except Exception:
        return dt_sur, None


if __name__ == "__main__":
    models, report, _ = train_and_evaluate()

    print("Held-out test accuracy (25% of data, unseen during training):")
    print(f"{'target':>8} {'R^2':>10} {'MAE':>12} {'MAPE %':>10}")
    for tgt, m in report.items():
        print(f"{tgt:>8} {m['r2']:>10.5f} {m['mae']:>12.4g} {m['mape']:>10.3f}")

    # ARD length scales: a large value means the target barely depends on that
    # input. The surrogate recovers the physics -- e.g. R_th is flow-only.
    print("\nLearned input sensitivity (RBF length scale; large = weak or near-linear dependence):")
    print(f"{'target':>8} {'Q_chip':>12} {'pump_speed':>12} {'T_cold_in':>12}")
    for tgt in TARGETS:
        ls = models[tgt].named_steps["gp"].kernel_.k2.length_scale
        print(f"{tgt:>8} {ls[0]:>12.2f} {ls[1]:>12.2f} {ls[2]:>12.2f}")

    dt_sur, dt_sol = benchmark(models)
    print(f"\nInference speed:")
    print(f"  surrogate : {dt_sur*1e6:8.2f}  us / prediction")
    if dt_sol is not None:
        print(f"  1D solver : {dt_sol*1e6:8.2f}  us / solve")
        print(f"  speedup   : {dt_sol/dt_sur:8.0f}x")
    print("  (A 3D CFD evaluation takes seconds to minutes per case; that "
          "comparison is not measured here.)")

    joblib.dump(models, "rom_model.joblib")
    print("\nSaved trained surrogate -> rom_model.joblib")
