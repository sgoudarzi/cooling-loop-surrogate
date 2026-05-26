"""
make_figures.py — validation figures for the surrogate.

  1. parity.png       — surrogate predictions vs. the 1D model on held-out data
  2. uncertainty.png  — surrogate mean +/- 2 sigma across a sweep, showing the
                        confidence band tighten inside the training envelope and
                        widen outside it (the basis for anomaly flagging)

    python make_figures.py
"""

import os
import numpy as np
import matplotlib.pyplot as plt

from rom_surrogate import train_and_evaluate
from loop1d import Loop, solve_hydraulic, solve_steady

os.makedirs("figures", exist_ok=True)
plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 130, "font.size": 11,
    "axes.grid": True, "grid.alpha": 0.3, "axes.axisbelow": True,
})

models, report, (Xte, df_te) = train_and_evaluate()

# --------------------------------------------------------------------------
# Figure 1 — parity: predicted vs. actual on the held-out test set
# --------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6))
specs = [("T_wall", "wall temperature  [°C]", "#185FA5"),
         ("R_th",   "thermal resistance  [mK/W]", "#993C1D")]

for ax, (tgt, label, color) in zip(axes, specs):
    true = df_te[tgt].values
    pred = models[tgt].predict(Xte)
    scale = 1e3 if tgt == "R_th" else 1.0
    t, p = true * scale, pred * scale
    lo, hi = min(t.min(), p.min()), max(t.max(), p.max())
    ax.plot([lo, hi], [lo, hi], "k--", lw=1.3, alpha=0.7, label="perfect (y = x)")
    ax.scatter(t, p, s=22, color=color, alpha=0.7, edgecolor="white", linewidth=0.4)
    ax.set_xlabel(f"1D model  {label}")
    ax.set_ylabel(f"surrogate  {label}")
    ax.set_title(tgt)
    ax.text(0.05, 0.92, f"$R^2$ = {report[tgt]['r2']:.5f}",
            transform=ax.transAxes, fontsize=10, va="top")
    ax.legend(frameon=False, fontsize=9, loc="lower right")

fig.suptitle("Surrogate vs. 1D model on 125 held-out operating points",
             fontsize=12)
fig.tight_layout()
fig.savefig("figures/parity.png")
plt.close(fig)

# --------------------------------------------------------------------------
# Figure 2 — predictive uncertainty (sparse-data illustration)
# --------------------------------------------------------------------------
# The production surrogate trains on 500 points of a smooth map, so its
# confidence is uniformly high (a tiny, invisible band). To *show* the GP's
# uncertainty mechanism -- the signal used to flag out-of-distribution
# operating points -- here it is trained on only a handful of points along the
# nonlinear pump-speed axis. The band collapses at observed points and grows
# wherever data is missing, including outside the sampled range.
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel

Q_fix, Tc_fix = 700.0, 30.0

def Twall_of_speed(speed):
    lp = Loop(); lp.Q_chip, lp.pump.speed, lp.T_cold_in = Q_fix, speed, Tc_fix
    m = solve_hydraulic(lp); Tw, _, _ = solve_steady(lp, m)
    return Tw

s_train = np.array([0.46, 0.55, 0.63, 0.78, 0.92])          # sparse observations
y_train = np.array([Twall_of_speed(s) for s in s_train])
s_dense = np.linspace(0.35, 1.08, 300)                       # sweep beyond them
y_truth = np.array([Twall_of_speed(s) for s in s_dense])

gp1d = GaussianProcessRegressor(
    kernel=ConstantKernel(1.0) * RBF(0.15, (1e-2, 1e1)),
    alpha=1e-6, normalize_y=True, n_restarts_optimizer=5, random_state=0)
gp1d.fit(s_train.reshape(-1, 1), y_train)
mean, std = gp1d.predict(s_dense.reshape(-1, 1), return_std=True)

s_lo, s_hi = s_train.min(), s_train.max()
fig, ax = plt.subplots(figsize=(7.2, 4.6))
ax.axvspan(s_lo, s_hi, color="#1D9E75", alpha=0.08, label="observed range")
ax.fill_between(s_dense, mean - 2 * std, mean + 2 * std, color="#185FA5",
                alpha=0.20, label="surrogate ±2σ")
ax.plot(s_dense, mean, color="#185FA5", lw=2, label="surrogate mean")
ax.plot(s_dense, y_truth, "k--", lw=1.5, label="1D model (truth)")
ax.plot(s_train, y_train, "o", color="#993C1D", ms=8, markeredgecolor="white",
        zorder=5, label="training points")
ax.set_xlabel("pump speed  [-]   ($Q_{chip}$ 700 W, coolant 30 °C)")
ax.set_ylabel("wall temperature  [°C]")
ax.set_title("Uncertainty collapses on data, grows in the gaps and beyond")
ax.legend(frameon=False, fontsize=9, loc="upper right")
fig.tight_layout()
fig.savefig("figures/uncertainty.png")
plt.close(fig)

print("Figures written to ./figures/  (parity.png, uncertainty.png)")
