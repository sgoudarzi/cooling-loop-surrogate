"""
generate_data.py — build the surrogate training set by sampling the 1D model.

Draws random operating points across the envelope (heat load, pump speed,
coolant inlet temperature), solves the 1D thermal-hydraulic loop at each, and
records the steady-state performance. Random (not grid) sampling so the
train/test split is meaningful.

Requires loop1d.py (the 1D model) alongside this file. The repo also ships a
pre-generated rom_dataset.csv, so you only need to run this to regenerate or
resample.

    python generate_data.py            # 500 samples -> rom_dataset.csv
"""

import numpy as np
import pandas as pd
from loop1d import Loop, solve_hydraulic, solve_steady

# Operating envelope (the inputs a digital twin would know)
ENVELOPE = dict(
    Q_chip=(200.0, 1200.0),    # W
    pump_speed=(0.40, 1.00),   # fraction
    T_cold_in=(15.0, 45.0),    # degC
)


def generate(n: int = 500, seed: int = 0, out_csv: str = "rom_dataset.csv"):
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        Q = rng.uniform(*ENVELOPE["Q_chip"])
        spd = rng.uniform(*ENVELOPE["pump_speed"])
        Tc = rng.uniform(*ENVELOPE["T_cold_in"])

        loop = Loop()
        loop.Q_chip, loop.pump.speed, loop.T_cold_in = Q, spd, Tc

        mdot = solve_hydraulic(loop)
        Tw, Tcp, Thx = solve_steady(loop, mdot)
        eps, _ = loop.hx.effectiveness(mdot, loop.fluid.cp)
        R_th = (Tw - Thx) / Q

        rows.append(dict(
            # features (controls / boundary conditions)
            Q_chip=Q, pump_speed=spd, T_cold_in=Tc,
            # targets (steady-state performance)
            mdot=mdot, eps=eps, T_wall=Tw, T_cp=Tcp, T_hx=Thx, R_th=R_th,
        ))
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    print(f"Wrote {len(df)} samples -> {out_csv}")
    return df


if __name__ == "__main__":
    df = generate()
    print(df.describe().round(3).to_string())
