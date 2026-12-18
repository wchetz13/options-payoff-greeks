"""Tests for the dividend-yield BSM module and its higher-order Greeks."""

import numpy as np
import pytest

from src import black_scholes_greeks as base
from src import bsm
from src.greeks_surface import vanna as base_vanna
from src.greeks_surface import volga as base_volga

S, K, T, R, SIG, Q = 100.0, 105.0, 0.75, 0.04, 0.25, 0.03
CASES = [
    (100, 100, 1.0, 0.05, 0.2, 0.02),
    (90, 110, 0.5, 0.03, 0.35, 0.04),
    (120, 100, 2.0, 0.01, 0.15, 0.0),
]


def fd1(f, x, h):
    """Central finite difference."""
    return (f(x + h) - f(x - h)) / (2 * h)


@pytest.mark.parametrize("kind", ["call", "put"])
def test_zero_yield_matches_base_module(kind):
    base_px = base.bs_call_price if kind == "call" else base.bs_put_price
    assert bsm.price(S, K, T, R, SIG, 0.0, kind) == pytest.approx(base_px(S, K, T, R, SIG))
    base_delta = base.delta_call if kind == "call" else base.delta_put
    assert bsm.delta(S, K, T, R, SIG, 0.0, kind) == pytest.approx(base_delta(S, K, T, R, SIG))
    assert bsm.gamma(S, K, T, R, SIG) == pytest.approx(base.gamma(S, K, T, R, SIG))
    assert bsm.vega(S, K, T, R, SIG) == pytest.approx(base.vega(S, K, T, R, SIG))
    assert bsm.vanna(S, K, T, R, SIG) == pytest.approx(base_vanna(S, K, T, R, SIG))
    assert bsm.volga(S, K, T, R, SIG) == pytest.approx(base_volga(S, K, T, R, SIG))
    if kind == "call":
        assert bsm.theta(S, K, T, R, SIG, 0.0) == pytest.approx(base.theta_call(S, K, T, R, SIG))
        assert bsm.rho(S, K, T, R, SIG, 0.0) == pytest.approx(base.rho_call(S, K, T, R, SIG))


@pytest.mark.parametrize("s,k,t,r,sig,q", CASES)
def test_put_call_parity_with_yield(s, k, t, r, sig, q):
    lhs = bsm.price(s, k, t, r, sig, q, "call") - bsm.price(s, k, t, r, sig, q, "put")
    assert lhs == pytest.approx(s * np.exp(-q * t) - k * np.exp(-r * t), abs=1e-10)


def test_yield_is_equivalent_to_prepaid_forward_spot():
    # A call on S with yield q equals a no-yield call on the dividend-adjusted spot S e^{-qT}.
    adj = S * np.exp(-Q * T)
    assert bsm.price(S, K, T, R, SIG, Q) == pytest.approx(base.bs_call_price(adj, K, T, R, SIG))


@pytest.mark.parametrize("kind", ["call", "put"])
@pytest.mark.parametrize("s,k,t,r,sig,q", CASES)
def test_first_order_greeks_vs_finite_differences(kind, s, k, t, r, sig, q):
    def f(s=s, t=t, r=r, sig=sig, q=q):
        return bsm.price(s, k, t, r, sig, q, kind)

    assert bsm.delta(s, k, t, r, sig, q, kind) == pytest.approx(fd1(lambda x: f(s=x), s, 1e-4), rel=1e-6)
    assert bsm.vega(s, k, t, r, sig, q) == pytest.approx(fd1(lambda x: f(sig=x), sig, 1e-6), rel=1e-6)
    assert bsm.rho(s, k, t, r, sig, q, kind) == pytest.approx(fd1(lambda x: f(r=x), r, 1e-6), rel=1e-6)
    assert bsm.psi(s, k, t, r, sig, q, kind) == pytest.approx(fd1(lambda x: f(q=x), q, 1e-6), rel=1e-6)
    # theta is minus the derivative with respect to maturity
    assert bsm.theta(s, k, t, r, sig, q, kind) == pytest.approx(-fd1(lambda x: f(t=x), t, 1e-6), rel=1e-6)
    gamma_fd = (f(s=s + 1e-3) - 2 * f() + f(s=s - 1e-3)) / 1e-6
    assert bsm.gamma(s, k, t, r, sig, q) == pytest.approx(gamma_fd, rel=1e-4)


@pytest.mark.parametrize("kind", ["call", "put"])
@pytest.mark.parametrize("s,k,t,r,sig,q", CASES)
def test_higher_order_greeks_vs_finite_differences(kind, s, k, t, r, sig, q):
    def delta(s_=s, t_=t):
        return bsm.delta(s_, k, t_, r, sig, q, kind)

    def gam(s_=s, t_=t, sg=sig):
        return bsm.gamma(s_, k, t_, r, sg, q)

    def vega_of(s_=s, sg=sig):
        return bsm.vega(s_, k, t, r, sg, q)

    assert bsm.charm(s, k, t, r, sig, q, kind) == pytest.approx(-fd1(lambda x: delta(t_=x), t, 1e-6), rel=1e-5)
    assert bsm.speed(s, k, t, r, sig, q) == pytest.approx(fd1(lambda x: gam(s_=x), s, 1e-4), rel=1e-5)
    assert bsm.color(s, k, t, r, sig, q) == pytest.approx(-fd1(lambda x: gam(t_=x), t, 1e-6), rel=1e-5)
    assert bsm.zomma(s, k, t, r, sig, q) == pytest.approx(fd1(lambda x: gam(sg=x), sig, 1e-6), rel=1e-5)
    assert bsm.vanna(s, k, t, r, sig, q) == pytest.approx(fd1(lambda x: vega_of(s_=x), s, 1e-4), rel=1e-5)
    assert bsm.volga(s, k, t, r, sig, q) == pytest.approx(fd1(lambda x: vega_of(sg=x), sig, 1e-6), rel=1e-5)


def test_call_put_charm_differ_by_yield_term():
    # delta_call - delta_put = exp(-qT), so charm_call - charm_put = -d/dT exp(-qT) = q exp(-qT).
    diff = bsm.charm(S, K, T, R, SIG, Q, "call") - bsm.charm(S, K, T, R, SIG, Q, "put")
    assert diff == pytest.approx(Q * np.exp(-Q * T))


@pytest.mark.parametrize("kind", ["call", "put"])
def test_black76_equals_merton_with_q_equal_r(kind):
    F = 98.0
    assert bsm.black76_price(F, K, T, R, SIG, kind) == pytest.approx(bsm.price(F, K, T, R, SIG, R, kind))


def test_vectorised_over_spot():
    spots = np.linspace(60, 140, 9)
    out = bsm.charm(spots, K, T, R, SIG, Q, "call")
    assert out.shape == spots.shape
    assert out[4] == pytest.approx(bsm.charm(spots[4], K, T, R, SIG, Q, "call"))


def test_invalid_kind_rejected():
    with pytest.raises(ValueError):
        bsm.price(S, K, T, R, SIG, Q, "straddle")
