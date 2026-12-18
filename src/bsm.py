"""Black-Scholes-Merton with a continuous dividend yield, and higher-order Greeks.

Generalises :mod:`src.black_scholes_greeks` to an underlying paying a continuous yield ``q``
(equity index dividends, FX foreign rate, commodity convenience yield). With ``q = 0`` every
function here reduces to the base module. Black-76 options on forwards are the special case
``q = r`` (see :func:`black76_price`).

With :math:`b = r - q`,

.. math::
    d_1 = \\frac{\\ln(S/K) + (b + \\sigma^2/2)T}{\\sigma\\sqrt{T}}, \\qquad d_2 = d_1 - \\sigma\\sqrt{T}.

Conventions: vega is per unit of volatility, theta and rho are per year (rho is per unit of
``r`` with ``q`` held fixed), and the time Greeks (``theta``, ``charm``, ``color``) are with
respect to calendar time, i.e. they are minus the derivative with respect to maturity ``T``.
All functions are vectorised over NumPy arrays.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm

Array = np.ndarray | float


def _check_kind(kind: str) -> float:
    """Return +1 for a call and -1 for a put."""
    if kind == "call":
        return 1.0
    if kind == "put":
        return -1.0
    raise ValueError(f"kind must be 'call' or 'put', got {kind!r}")


def d1(S: Array, K: Array, T: Array, r: float, sigma: Array, q: float = 0.0) -> Array:
    """Standard :math:`d_1` with carry :math:`r - q`."""
    return (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))


def d2(S: Array, K: Array, T: Array, r: float, sigma: Array, q: float = 0.0) -> Array:
    """Standard :math:`d_2 = d_1 - \\sigma\\sqrt{T}`."""
    return d1(S, K, T, r, sigma, q) - sigma * np.sqrt(T)


def price(S, K, T, r, sigma, q: float = 0.0, kind: str = "call"):
    """Merton (1973) price of a European option on an asset with dividend yield ``q``."""
    phi = _check_kind(kind)
    a, b = d1(S, K, T, r, sigma, q), d2(S, K, T, r, sigma, q)
    return phi * (S * np.exp(-q * T) * norm.cdf(phi * a) - K * np.exp(-r * T) * norm.cdf(phi * b))


def black76_price(F, K, T, r, sigma, kind: str = "call"):
    """Black (1976) price of a European option on a forward/futures price ``F``.

    Equal to :func:`price` with ``S = F`` and ``q = r``; the discount factor multiplies the
    undiscounted forward payoff expectation.
    """
    phi = _check_kind(kind)
    a = (np.log(F / K) + 0.5 * sigma**2 * T) / (sigma * np.sqrt(T))
    b = a - sigma * np.sqrt(T)
    return np.exp(-r * T) * phi * (F * norm.cdf(phi * a) - K * norm.cdf(phi * b))


# ---- First-order Greeks ----

def delta(S, K, T, r, sigma, q: float = 0.0, kind: str = "call"):
    """:math:`\\partial V/\\partial S`."""
    phi = _check_kind(kind)
    return phi * np.exp(-q * T) * norm.cdf(phi * d1(S, K, T, r, sigma, q))


def gamma(S, K, T, r, sigma, q: float = 0.0):
    """:math:`\\partial^2 V/\\partial S^2` (same for calls and puts)."""
    return np.exp(-q * T) * norm.pdf(d1(S, K, T, r, sigma, q)) / (S * sigma * np.sqrt(T))


def vega(S, K, T, r, sigma, q: float = 0.0):
    """:math:`\\partial V/\\partial\\sigma` (same for calls and puts)."""
    return S * np.exp(-q * T) * norm.pdf(d1(S, K, T, r, sigma, q)) * np.sqrt(T)


def theta(S, K, T, r, sigma, q: float = 0.0, kind: str = "call"):
    """:math:`-\\partial V/\\partial T`, the value decay per year of calendar time."""
    phi = _check_kind(kind)
    a, b = d1(S, K, T, r, sigma, q), d2(S, K, T, r, sigma, q)
    decay = -S * np.exp(-q * T) * norm.pdf(a) * sigma / (2.0 * np.sqrt(T))
    return (
        decay
        - phi * r * K * np.exp(-r * T) * norm.cdf(phi * b)
        + phi * q * S * np.exp(-q * T) * norm.cdf(phi * a)
    )


def rho(S, K, T, r, sigma, q: float = 0.0, kind: str = "call"):
    """:math:`\\partial V/\\partial r` with the dividend yield held fixed."""
    phi = _check_kind(kind)
    return phi * K * T * np.exp(-r * T) * norm.cdf(phi * d2(S, K, T, r, sigma, q))


def psi(S, K, T, r, sigma, q: float = 0.0, kind: str = "call"):
    """:math:`\\partial V/\\partial q`, the sensitivity to the dividend yield."""
    phi = _check_kind(kind)
    return -phi * T * S * np.exp(-q * T) * norm.cdf(phi * d1(S, K, T, r, sigma, q))


# ---- Higher-order Greeks ----

def _dd1_dT(S, K, T, r, sigma, q):
    """Derivative of :math:`d_1` with respect to maturity."""
    a = d1(S, K, T, r, sigma, q)
    return (r - q + 0.5 * sigma**2) / (sigma * np.sqrt(T)) - a / (2.0 * T)


def charm(S, K, T, r, sigma, q: float = 0.0, kind: str = "call"):
    """Delta decay :math:`-\\partial\\Delta/\\partial T`: how delta drifts as time passes."""
    phi = _check_kind(kind)
    a = d1(S, K, T, r, sigma, q)
    dDelta_dT = -phi * q * np.exp(-q * T) * norm.cdf(phi * a) + np.exp(-q * T) * norm.pdf(a) * _dd1_dT(
        S, K, T, r, sigma, q
    )
    return -dDelta_dT


def speed(S, K, T, r, sigma, q: float = 0.0):
    """:math:`\\partial\\Gamma/\\partial S = -\\frac{\\Gamma}{S}\\left(\\frac{d_1}{\\sigma\\sqrt{T}} + 1\\right)`."""
    g = gamma(S, K, T, r, sigma, q)
    return -g / S * (d1(S, K, T, r, sigma, q) / (sigma * np.sqrt(T)) + 1.0)


def color(S, K, T, r, sigma, q: float = 0.0):
    """Gamma decay :math:`-\\partial\\Gamma/\\partial T`."""
    g = gamma(S, K, T, r, sigma, q)
    a = d1(S, K, T, r, sigma, q)
    return g * (q + a * _dd1_dT(S, K, T, r, sigma, q) + 1.0 / (2.0 * T))


def zomma(S, K, T, r, sigma, q: float = 0.0):
    """:math:`\\partial\\Gamma/\\partial\\sigma = \\Gamma\\,(d_1 d_2 - 1)/\\sigma`."""
    g = gamma(S, K, T, r, sigma, q)
    return g * (d1(S, K, T, r, sigma, q) * d2(S, K, T, r, sigma, q) - 1.0) / sigma


def vanna(S, K, T, r, sigma, q: float = 0.0):
    """:math:`\\partial^2 V/\\partial S\\partial\\sigma = -e^{-qT}\\varphi(d_1) d_2/\\sigma`."""
    return -np.exp(-q * T) * norm.pdf(d1(S, K, T, r, sigma, q)) * d2(S, K, T, r, sigma, q) / sigma


def volga(S, K, T, r, sigma, q: float = 0.0):
    """:math:`\\partial^2 V/\\partial\\sigma^2 = \\mathrm{vega}\\cdot d_1 d_2/\\sigma`."""
    return vega(S, K, T, r, sigma, q) * d1(S, K, T, r, sigma, q) * d2(S, K, T, r, sigma, q) / sigma
