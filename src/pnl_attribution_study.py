"""Attribution study and figure: ``python -m src.pnl_attribution_study``."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src import pnl_attribution as pa
from src import strategies as st

S0, T, R, SIG = 100.0, 0.5, 0.04, 0.25
DT = 10 / 252  # ten trading days
SPOT_VOL_BETA = -0.8  # vol points moved per 1% spot move (a typical equity skew)
SHOCKS = (-0.10, -0.05, -0.02, 0.02, 0.05, 0.10)
STRATEGIES = {
    "Long straddle (100)": st.long_straddle(100),
    "Long butterfly (90/100/110)": st.butterfly(90, 100, 110),
    "Short iron condor (80/90/110/120)": st.iron_condor(80, 90, 110, 120),
}


def scenario(legs: st.Strategy, spot_move: float) -> dict[str, float]:
    """Ten-day attribution when spot moves by ``spot_move`` and vol follows the skew beta."""
    S1 = S0 * (1 + spot_move)
    sigma1 = SIG + SPOT_VOL_BETA * spot_move
    return pa.attribute(legs, S0, T, R, SIG, S1, sigma1, DT)


def table() -> list[tuple]:
    """Rows of (strategy, spot move, actual, explained, unexplained)."""
    rows = []
    for name, legs in STRATEGIES.items():
        for m in SHOCKS:
            o = scenario(legs, m)
            rows.append((name, m, o["actual"], o["explained"], o["unexplained"]))
    return rows


def plot(path: Path) -> None:
    grid = np.linspace(80, 120, 161)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), sharex=True)
    for ax, (name, legs) in zip(axes, STRATEGIES.items()):
        o = pa.order_approximations(legs, S0, T, R, SIG, grid, DT)
        ax.plot(grid, o["actual"], "k", lw=2, label="Full revaluation")
        ax.plot(grid, o["delta"], "--", label="Theta + delta")
        ax.plot(grid, o["delta_gamma"], "--", label="Theta + delta + gamma")
        ax.axhline(0, color="grey", lw=0.8)
        ax.set_title(name, fontsize=10)
        ax.set_xlabel("Spot after 10 trading days (vol unchanged)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Change in strategy value")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


if __name__ == "__main__":
    print("strategy | spot move | actual | explained | unexplained")
    for name, m, a, e, u in table():
        print(f"{name} | {m:+.0%} | {a:+.3f} | {e:+.3f} | {u:+.3f}")
    s = scenario(STRATEGIES["Long straddle (100)"], -0.05)
    print({k: round(v, 3) for k, v in s.items()})
    plot(Path("images/pnl_attribution.png"))
