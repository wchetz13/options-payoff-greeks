r"""Taylor P&L attribution for option strategies.

Given a market move :math:`(\Delta S, \Delta\sigma, \Delta t, \Delta r)`, the change in
strategy value is decomposed into Greek contributions and compared with a full Black-Scholes
revaluation:

.. math::

    \Delta V \approx \underbrace{\Delta\,\Delta S}_{\text{delta}}
    + \underbrace{\tfrac12\,\Gamma\,\Delta S^2}_{\text{gamma}}
    + \underbrace{\mathcal{V}\,\Delta\sigma}_{\text{vega}}
    + \underbrace{\text{vanna}\,\Delta S\,\Delta\sigma}_{\text{vanna}}
    + \underbrace{\tfrac12\,\text{volga}\,\Delta\sigma^2}_{\text{volga}}
    + \underbrace{\Theta\,\Delta t}_{\text{theta}}
    + \underbrace{\rho\,\Delta r}_{\text{rho}}

``unexplained`` is full revaluation minus the sum of these terms, i.e. higher-order and
remaining cross terms (e.g. charm, speed, higher powers of :math:`\Delta S`).
"""

from __future__ import annotations

from typing import Mapping

import numpy as np

from src import strategies as st
from src.greeks_surface import vanna, volga

TERMS = ("delta", "gamma", "vega", "vanna", "volga", "theta", "rho")


def attribute(
    legs: st.Strategy,
    S0: float,
    T: float,
    r: float,
    sigma: float,
    S1: float,
    sigma1: float | None = None,
    dt: float = 0.0,
    r1: float | None = None,
) -> dict[str, float]:
    """Decompose the strategy's value change into Greek contributions.

    Parameters
    ----------
    legs : strategy as a sequence of :class:`~src.strategies.Leg`.
    S0, T, r, sigma : starting spot, time to expiry (years), rate and volatility.
    S1 : spot after the move.
    sigma1 : volatility after the move (defaults to ``sigma``).
    dt : calendar time elapsed in years (must satisfy ``dt < T``).
    r1 : rate after the move (defaults to ``r``).

    Returns
    -------
    dict with one entry per term in :data:`TERMS` plus ``explained`` (their sum), ``actual``
    (full revaluation change) and ``unexplained`` (``actual - explained``).
    """
    sigma1 = sigma if sigma1 is None else sigma1
    r1 = r if r1 is None else r1
    if not 0.0 <= dt < T:
        raise ValueError("dt must satisfy 0 <= dt < T")
    dS, dsig, dr = S1 - S0, sigma1 - sigma, r1 - r

    g = st.greeks(legs, S0, T, r, sigma)
    van = sum(leg.quantity * vanna(S0, leg.strike, T, r, sigma) for leg in legs)
    vol = sum(leg.quantity * volga(S0, leg.strike, T, r, sigma) for leg in legs)

    out = {
        "delta": float(g["delta"] * dS),
        "gamma": float(0.5 * g["gamma"] * dS**2),
        "vega": float(g["vega"] * dsig),
        "vanna": float(van * dS * dsig),
        "volga": float(0.5 * vol * dsig**2),
        "theta": float(g["theta"] * dt),
        "rho": float(g["rho"] * dr),
    }
    out["explained"] = sum(out[k] for k in TERMS)
    out["actual"] = float(
        st.value(legs, S1, T - dt, r1, sigma1) - st.value(legs, S0, T, r, sigma)
    )
    out["unexplained"] = out["actual"] - out["explained"]
    return out


def attribute_grid(
    legs: st.Strategy,
    S0: float,
    T: float,
    r: float,
    sigma: float,
    S1_grid,
    sigma1: float | None = None,
    dt: float = 0.0,
) -> Mapping[str, np.ndarray]:
    """:func:`attribute` over an array of end-of-horizon spots; returns arrays per term."""
    rows = [attribute(legs, S0, T, r, sigma, float(s), sigma1, dt) for s in np.atleast_1d(S1_grid)]
    return {k: np.array([row[k] for row in rows]) for k in (*TERMS, "explained", "actual", "unexplained")}


def order_approximations(
    legs: st.Strategy, S0: float, T: float, r: float, sigma: float, S1_grid, dt: float = 0.0
) -> dict[str, np.ndarray]:
    """Cumulative approximations at fixed vol: theta+delta, +gamma, and full revaluation."""
    a = attribute_grid(legs, S0, T, r, sigma, S1_grid, None, dt)
    return {
        "delta": a["theta"] + a["delta"],
        "delta_gamma": a["theta"] + a["delta"] + a["gamma"],
        "actual": a["actual"],
    }
