"""`rys.yukawa`, the fp64 `G_m(T, U)` of the Yukawa and Slater operators,
against `rys.yukawa_exact`'s 40-digit route; and that route against what it
does not share with itself (#816).

THE CLAIM (`REL_BOUND`). Every slot of `yukawa(top, T, U)` -- `sqrt(U)
G_-1, G_0 .. G_top` -- and of `slater(top, T, U)` -- `sqrt(U) (G_-1 - G_0),
G_0 - G_1, ..` -- within `REL_BOUND = 2e-13` relative of the 40-digit value,
for `top <= 16`, over

    T in {0} U [1e-12, 1e6],   U in {0} U [1e-6, 1e3]

(the issue's `U` from 1e-6 to a few hundred, crossed with `T` to 1e6),
densely across both switches, wherever the value is a normal fp64 (above
1e-290; below that the integral is an underflow and so is the route's).
Measured at writing on the slow grid: worst 1.03e-13 for `G` (`T ~ 3e4`,
`U = 3`, the upward branch, where `exp(b (b - 2a))` carries a ~600 exponent
whose own rounding is the floor), ~1.3e-14 for the Slater differences in the
boundary-value branch near `U = 3`, and below 1e-15 in most of the grid.
The fast grid (`top = 8`) is a cut of it.

THE ROUTE'S OWN WITNESSES (what the 40-digit values are held to besides
precision doubling): an independent tanh-sinh quadrature of the defining
integral in numpy; `U -> 0` against the Boys function; and the two
derivative identities the Obara-Saika VRR rests on, `dG_m/dT = -G_(m+1)`
and `dG_m/dU = G_m - G_(m-1)`, by central differences in decimal.
"""

from __future__ import annotations

import decimal
import math
from decimal import Decimal

import numpy as np
import pytest

from felizjueves.reference.boys import boys
from felizjueves.rys import yukawa as Y
from felizjueves.rys.yukawa_exact import erfcx_exact, yukawa_exact

REL_BOUND = 2e-13
FLOOR = 1e-290

_T_FAST = [0.0, 1e-12, 1e-6, 1e-3, 0.1, 1.0, 5.0, 19.9, 27.999999, 28.0,
           50.0, 1e3, 3e4, 1e6]
_U_FAST = [1e-6, 1e-3, 0.1, 1.0, 2.999999, 3.0, 10.0, 100.0, 1e3]


def _truth(top: int, T: float, U: float) -> tuple[list[Decimal], list[Decimal]]:
    """The 40-digit `yukawa` and `slater` slots, differences in decimal."""
    g = yukawa_exact(top, T, U)
    with decimal.localcontext() as ctx:
        ctx.prec = 50
        b = Decimal(U).sqrt()
        G = [b * g[0], *g[1:]]
        D = [b * (g[0] - g[1]), *(g[m] - g[m + 1] for m in range(1, top + 1))]
    return G, D


def _worst(top: int, Ts, Us) -> tuple[float, tuple]:
    worst = (0.0, ())
    for T in Ts:
        for U in Us:
            G, D = _truth(top, T, U)
            for kind, got, want in (("G", Y.yukawa(top, T, U), G),
                                    ("D", Y.slater(top, T, U), D)):
                assert len(got) == len(want)
                for i, (x, y) in enumerate(zip(got, want, strict=True)):
                    y = float(y)
                    if abs(y) < FLOOR:
                        continue
                    r = abs(x - y) / abs(y)
                    if r > worst[0]:
                        worst = (r, (kind, i, T, U))
    return worst


def test_the_fast_grid_is_within_the_bound() -> None:
    worst, where = _worst(8, _T_FAST, _U_FAST)
    print(f"\nG_m, top 8, fast grid: worst {worst:.2e} at {where}")
    assert worst <= REL_BOUND, where


@pytest.mark.slow
def test_the_dense_grid_is_within_the_bound() -> None:
    Ts = [0.0, *np.logspace(-12, 6, 37), 35.999999, 36.0, 19.9, 20.1]
    Us = [*np.logspace(-6, 3, 28), 2.999999, 3.0]
    worst, where = _worst(16, [float(t) for t in Ts], [float(u) for u in Us])
    print(f"\nG_m, top 16, dense grid: worst {worst:.2e} at {where}")
    assert worst <= REL_BOUND, where


def test_each_branch_is_reached_by_the_fast_grid() -> None:
    def branch(top, T, U):
        if T >= U and T >= top + Y.T_PAD:
            return "upward"
        return "bvp" if U < Y.U_LAGUERRE else "laguerre"
    got = {branch(8, T, U) for T in _T_FAST for U in _U_FAST}
    assert got == {"upward", "bvp", "laguerre"}


def test_U_zero_is_the_boys_function() -> None:
    """`G_m(T, 0) = F_m(T)`, and slot 0 the finite limit `sqrt(pi)/2`."""
    for T in (0.0, 1e-8, 0.3, 4.0, 27.0, 40.0, 700.0, 1e5):
        g = Y.yukawa(6, T, 0.0)
        assert g[0] == pytest.approx(math.sqrt(math.pi) / 2, rel=1e-15)
        for m in range(7):
            assert g[m + 1] == pytest.approx(boys(m, T), rel=1e-14, abs=0)


def test_erfcx_against_the_decimal_route() -> None:
    xs = [0.0, 1e-9, 0.3, 1.0, 2.5, 7.0, 25.9, 26.0, 26.1, 40.0, 300.0, 3e4]
    for x in xs:
        want = float(erfcx_exact(Decimal(x)))
        assert abs(Y.erfcx(x) - want) <= 4e-16 * want, x


def _tanh_sinh(m: int, T: float, U: float) -> float:
    """An independent quadrature of the defining integral on [0, 1]."""
    n, h = 4000, 8.0 / 4000
    k = np.arange(-n, n + 1) * h
    with np.errstate(over="ignore"):
        u = np.pi / 2 * np.sinh(k)
        x = 0.5 * (1 + np.tanh(u))
        w = 0.5 * h * np.pi / 2 * np.cosh(k) / np.cosh(u) ** 2
    ok = (x > 0) & np.isfinite(w)
    x, w = x[ok], w[ok]
    f = x ** (2 * m) * np.exp(-T * x * x - U * (1 - x * x) / (x * x))
    return float(np.sum(w * f))


@pytest.mark.parametrize("T, U", [(0.0, 0.3), (1e-3, 2.0), (0.7, 0.01),
                                  (5.0, 5.0), (30.0, 0.5), (2.0, 100.0),
                                  (100.0, 1e-3)])
def test_the_decimal_route_is_the_integral(T, U) -> None:
    g = yukawa_exact(6, T, U)
    for m in range(-1, 7):
        want = _tanh_sinh(m, T, U)
        assert abs(float(g[m + 1]) - want) <= 2e-15 * want, (m, T, U)


@pytest.mark.parametrize("T, U", [(0.4, 0.2), (3.0, 7.0), (40.0, 0.05)])
def test_the_derivative_identities_the_vrr_rests_on(T, U) -> None:
    """`dG_m/dT = -G_(m+1)` and `dG_m/dU = G_m - G_(m-1)` (the Slater seed
    is `-d/dg` of the Yukawa one through the second), in decimal."""
    with decimal.localcontext() as ctx:
        ctx.prec = 60
        h = Decimal("1e-15")
        Td, Ud = Decimal(T), Decimal(U)
        g = yukawa_exact(5, Td, Ud)
        dT = [(a - b) / (2 * h) for a, b in zip(
            yukawa_exact(5, Td + h, Ud), yukawa_exact(5, Td - h, Ud),
            strict=True)]
        dU = [(a - b) / (2 * h) for a, b in zip(
            yukawa_exact(5, Td, Ud + h), yukawa_exact(5, Td, Ud - h),
            strict=True)]
        for m in range(-1, 5):
            assert abs(dT[m + 1] + g[m + 2]) <= Decimal("1e-20") * g[m + 2]
        for m in range(0, 6):
            want = g[m + 1] - g[m]
            assert abs(dU[m + 1] - want) <= Decimal("1e-20") * abs(want)


def test_the_closed_form_at_T_zero_is_the_limit_of_the_general_one() -> None:
    for U in (1e-4, 0.5, 30.0):
        at0, near = yukawa_exact(4, 0.0, U), yukawa_exact(4, 1e-30, U)
        for a, b in zip(at0, near, strict=True):
            assert abs(a - b) <= Decimal("1e-28") * a


def test_the_device_text_carries_the_host_constants() -> None:
    text = Y.device_text()
    xs, ws = Y.laguerre_table()
    assert len(xs) == len(ws) == Y.N_LAGUERRE
    for v in (*xs, *ws):
        assert repr(v) in text
    for c in (Y.T_PAD, Y.U_LAGUERRE, Y.ERFCX_SWITCH):
        assert repr(c) in text
    assert f"M + {Y.K_TAIL}" in text
    assert "template <int M>" in text and "fj_yukawa_slater(" in text
    # the rule's weights integrate e^-w exactly: SUM w = 1, SUM w x = 1
    assert math.fsum(ws) == pytest.approx(1.0, rel=1e-15)
    assert math.fsum(w * x for w, x in zip(ws, xs, strict=True)) == \
        pytest.approx(1.0, rel=1e-14)


def test_moments_dispatch_and_refusals() -> None:
    assert Y.moments(3, 1.0, 0.5) == Y.yukawa(3, 1.0, 0.5)
    assert Y.moments(3, 1.0, 50.0, True) == Y.slater(3, 1.0, 50.0)
    assert len(Y.yukawa(3, 1.0, 0.5)) == 5 and len(Y.slater(3, 1.0, 50.0)) == 4
    for bad in ((-1, 1.0, 1.0), (2, -1.0, 1.0), (2, 1.0, -1.0),
                (2, math.inf, 1.0)):
        with pytest.raises(ValueError):
            Y.yukawa(*bad)
    with pytest.raises(ValueError, match="diverges"):
        yukawa_exact(2, 1.0, 0.0)
