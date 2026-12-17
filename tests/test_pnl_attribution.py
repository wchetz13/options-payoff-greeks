import numpy as np
import pytest

from src import pnl_attribution as pa
from src import strategies as st

S0, T, R, SIG = 100.0, 0.5, 0.04, 0.25
LEGS = {
    "straddle": st.long_straddle(100),
    "bull": st.bull_call_spread(95, 105),
    "fly": st.butterfly(90, 100, 110),
    "condor": st.iron_condor(80, 90, 110, 120),
}


def test_no_move_gives_zero():
    out = pa.attribute(LEGS["straddle"], S0, T, R, SIG, S0)
    assert all(out[k] == 0.0 for k in (*pa.TERMS, "actual", "unexplained"))


def test_components_sum_to_explained_and_residual():
    out = pa.attribute(LEGS["fly"], S0, T, R, SIG, 103.0, 0.27, dt=1 / 252, r1=0.041)
    assert out["explained"] == pytest.approx(sum(out[k] for k in pa.TERMS))
    assert out["actual"] == pytest.approx(out["explained"] + out["unexplained"])


@pytest.mark.parametrize("name", list(LEGS))
def test_residual_is_third_order(name):
    """Halving every shock should shrink the residual by roughly 2^3 (third order)."""
    def resid(scale):
        o = pa.attribute(LEGS[name], S0, T, R, SIG, S0 + 4 * scale, SIG + 0.02 * scale, dt=0.0)
        return abs(o["unexplained"])
    ratio = resid(1.0) / resid(0.5)
    assert 5.0 < ratio < 12.0


def test_delta_term_of_long_call_is_positive_for_rally():
    out = pa.attribute([st.Leg("call", 100)], S0, T, R, SIG, 101.0)
    assert out["delta"] > 0 and out["gamma"] > 0


def test_gamma_theta_tradeoff_for_straddle():
    """Long straddle: a flat day loses theta; a large move earns gamma."""
    legs = LEGS["straddle"]
    flat = pa.attribute(legs, S0, T, R, SIG, S0, dt=1 / 252)
    big = pa.attribute(legs, S0, T, R, SIG, 108.0, dt=1 / 252)
    assert flat["theta"] < 0 and flat["actual"] < 0
    assert big["gamma"] > abs(big["theta"])


def test_theta_only_matches_decay_for_small_dt():
    out = pa.attribute(LEGS["condor"], S0, T, R, SIG, S0, dt=1e-4)
    assert out["actual"] == pytest.approx(out["theta"], rel=1e-3)


def test_invalid_dt():
    with pytest.raises(ValueError):
        pa.attribute(LEGS["bull"], S0, T, R, SIG, S0, dt=T)


def test_grid_and_order_approximations_shapes():
    grid = np.linspace(90, 110, 11)
    a = pa.attribute_grid(LEGS["fly"], S0, T, R, SIG, grid, dt=0.01)
    assert a["actual"].shape == grid.shape
    o = pa.order_approximations(LEGS["fly"], S0, T, R, SIG, grid, dt=0.01)
    err_d = np.abs(o["delta"] - o["actual"])
    err_dg = np.abs(o["delta_gamma"] - o["actual"])
    assert err_dg.max() < err_d.max()
