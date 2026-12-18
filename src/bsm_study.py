"""Higher-order Greeks under a dividend yield: ``python -m src.bsm_study``.

Prints a table of the Greeks for a 3-month ATM call and writes ``images/higher_order_greeks.png``.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src import bsm

K, R, SIG, Q = 100.0, 0.04, 0.25, 0.03


def table(S: float = 100.0, T: float = 0.25) -> list[tuple[str, float]]:
    """(name, value) pairs for an ATM call."""
    args = (S, K, T, R, SIG, Q)
    return [
        ("price", bsm.price(*args)),
        ("delta", bsm.delta(*args)),
        ("gamma", bsm.gamma(*args)),
        ("vega", bsm.vega(*args)),
        ("theta", bsm.theta(*args)),
        ("charm", bsm.charm(*args)),
        ("speed", bsm.speed(*args)),
        ("color", bsm.color(*args)),
        ("zomma", bsm.zomma(*args)),
    ]


def figure(path: str = "images/higher_order_greeks.png") -> None:
    """Gamma, speed, charm and color across spot for several maturities."""
    spots = np.linspace(70, 130, 400)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    panels = [
        ("Gamma", lambda S, T: bsm.gamma(S, K, T, R, SIG, Q)),
        ("Speed  ($\\partial\\Gamma/\\partial S$)", lambda S, T: bsm.speed(S, K, T, R, SIG, Q)),
        ("Charm (call, $-\\partial\\Delta/\\partial T$)", lambda S, T: bsm.charm(S, K, T, R, SIG, Q, "call")),
        ("Color  ($-\\partial\\Gamma/\\partial T$)", lambda S, T: bsm.color(S, K, T, R, SIG, Q)),
    ]
    for ax, (title, fn) in zip(axes.ravel(), panels):
        for T in (0.05, 0.25, 1.0):
            ax.plot(spots, fn(spots, T), label=f"T = {T:g}y")
        ax.axvline(K, color="grey", lw=0.8, ls=":")
        ax.set_title(title)
        ax.grid(alpha=0.3)
    for ax in axes[1]:
        ax.set_xlabel("Spot")
    axes[0, 0].legend()
    fig.suptitle(f"Higher-order Greeks (K={K:g}, r={R:.0%}, q={Q:.0%}, $\\sigma$={SIG:.0%})")
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)


if __name__ == "__main__":
    for name, value in table():
        print(f"{name:>6} {value:12.6f}")
    figure()
