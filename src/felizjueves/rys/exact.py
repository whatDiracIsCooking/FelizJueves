"""The Rys rule to ~`digits` digits in `decimal`: a ground truth for
`rys.roots`, sharing nothing with its fp64 route but the measure's
definition (#468's exact route, `experimental/rys/roots.py`).

    roots_weights_exact(n, T, digits=40) -> (x, w)   Decimals, ascending
    boys_exact(mmax, T)                  -> [F_0 .. F_mmax]
    g_exact(mmin, mmax, T, U)            -> [G_mmin .. G_mmax]   (#814)
    roots_weights_exact_f12(op, n, T, U, digits=40) -> (x, w)

The moments `F_m(T)` (the positive Kummer series below `T = 200`; above
it `F_0 = sqrt(pi / T) / 2`, `erfc(sqrt(T)) < e^-200` being below any
precision used, and the upward recurrence), Gautschi's Chebyshev algorithm
for the recurrence coefficients, Newton on the orthogonal polynomial and
the Christoffel numbers (`roots.gauss_decimal`). Used by the tests only.

THE F12 MOMENTS (#814). The Yukawa and Slater fundamentals run on

    G_m(T, U) = INT_0^1 t^(2m) exp(-T t^2 - U (1 - t^2) / t^2) dt,

`U = 0` giving `F_m` (`rys.roots`' F12 section has the derivation). There
is no convergent positive series for it, and both directions of its
three-term recurrence lose digits somewhere in `(T, U)`, so `g_exact` is
QUADRATURE IN `decimal`: tanh-sinh (double exponential) on the panels of
`[0, 1]` between the peak of `psi(x) = -T x - U / x` (`x = t^2`) and the
points where `psi` has fallen by each of `_LEVELS` on either side (closed
forms: `psi` is a quadratic in `x` times `1/x`), so every panel's
integrand varies by a bounded factor and tanh-sinh's clustering takes its
ends. `exp(U - psi_max)` is factored out, so nothing underflows before the
end. At `_TS_LEVEL = 6` and `digits + 40` working digits the moments agree
with level 7 to better than 1e-60 relative across `U` in [1e-10, 300], `T`
in [0, 1e6] (measured), and with the `erfc` closed forms of `G_0` and
`G_(-1)` to float64 (test/test_rys_f12.py). It shares nothing with any fp64
route but the integrand: `rys.roots` discretises Gauss-Legendre panels in a
softplus variable. And it is the second 40-digit route: `rys.yukawa_exact`
(#816) is the closed forms and recurrence, which it meets to 35 digits.

`roots_weights_exact_f12` is `roots_weights_exact`'s Chebyshev algorithm
on those moments -- `G_1 .. G_2n` for Yukawa (the measure in `x` carries
`(1/2) x^(-1/2)`, so the `x^m` moment is `G_m`), `G_(m-1) - G_m` for Slater
-- at `digits + 40` digits, which the raw-moment Hankel conditioning of a
measure concentrated near `x = 1` (large `U`) or `x = 0` (large `T`) at
`n = 5` does not reach (it costs ~30 digits at worst, measured by running
the same rule at +40 and +60).
"""

from __future__ import annotations

import decimal
from decimal import Decimal
from functools import cache

from felizjueves.rys.roots import PI, gauss_decimal

__all__ = ["boys_exact", "g_exact", "roots_weights_exact",
           "roots_weights_exact_f12"]


def boys_exact(mmax: int, T: Decimal) -> list[Decimal]:
    """F_0..F_mmax at T in the current decimal context."""
    if T == 0:
        return [Decimal(1) / (2 * m + 1) for m in range(mmax + 1)]
    eps = Decimal(10) ** -(decimal.getcontext().prec + 5)
    emt = (-T).exp()
    if T <= 200:
        out = []
        for m in range(mmax + 1):
            term = Decimal(1) / (2 * m + 1)
            total = term
            k = 0
            while term > eps * total:
                k += 1
                term = term * 2 * T / (2 * m + 2 * k + 1)
                total += term
            out.append(emt * total)
        return out
    f = [(PI / T).sqrt() / 2]
    for m in range(mmax):
        f.append(((2 * m + 1) * f[m] - emt) / (2 * T))
    return f


def roots_weights_exact(n: int, T: float | Decimal, digits: int = 40
                        ) -> tuple[list[Decimal], list[Decimal]]:
    """The n-point Rys rule at `T` (a float is taken at its exact value)."""
    Td = Decimal(T) if not isinstance(T, Decimal) else T
    with decimal.localcontext() as ctx:
        ctx.prec = digits + 20
        mu = boys_exact(2 * n - 1, Td)
        return _chebyshev(mu, n, digits)


def _chebyshev(mu: list[Decimal], n: int, digits: int
               ) -> tuple[list[Decimal], list[Decimal]]:
    """Gautschi's Chebyshev algorithm on the moments `mu[0 .. 2n-1]`, then
    `gauss_decimal`, in the current context."""
    a = [mu[1] / mu[0]]
    b = [mu[0]]
    sig_prev = [Decimal(0)] * (2 * n)
    sig = list(mu)
    for k in range(1, n):
        new = [Decimal(0)] * (2 * n)
        for ll in range(k, 2 * n - k):
            new[ll] = sig[ll + 1] - a[k - 1] * sig[ll] - b[k - 1] * sig_prev[ll]
        a.append(new[k + 1] / new[k] - sig[k] / sig[k - 1])
        b.append(new[k] / sig[k - 1])
        sig_prev, sig = sig, new
    return gauss_decimal(a, b, n, digits)


# --- the F12 moments (#814) ----------------------------------------------------

_TS_LEVEL = 6  # tanh-sinh step 2^-6
_LEVELS = ("1e-3", "1e-2", "0.1", "1", "8", "40", "200")  # psi falls, panels


@cache
def _tanh_sinh(level: int, prec: int) -> tuple[tuple[Decimal, Decimal], ...]:
    """`(z, w)` of tanh-sinh on (0, 1) for the nodes nearer 0 (`z` the node,
    `w` its weight, step `2^-level`); the node `z` near 0 and its mirror `1 -
    z` share `w`, and `k = 0` (`z = 1/2`) is listed once. Stops where the
    weight falls below the working precision."""
    with decimal.localcontext() as ctx:
        ctx.prec = prec
        h = Decimal(1) / (Decimal(2) ** level)
        floor = Decimal(10) ** -(prec + 5)
        out = []
        k = 0
        while True:
            es = (k * h).exp()
            sh, ch = (es - 1 / es) / 2, (es + 1 / es) / 2
            eu = (PI / 2 * sh).exp()
            z = 1 / (eu * eu + 1)  # (1 - tanh u) / 2
            cu = (eu + 1 / eu) / 2
            w = h * PI / 4 * ch / (cu * cu)
            if w < floor or z == 0:
                return tuple(out)
            out.append((z, w))
            k += 1


def _breaks(T: Decimal, U: Decimal) -> tuple[list[Decimal], Decimal]:
    """The panel ends in `t` and `psi_max` (module docstring)."""
    if U == 0:
        xp, top = Decimal(0), Decimal(0)
    elif T > U:
        xp, top = (U / T).sqrt(), 2 * (T * U).sqrt()
    else:
        xp, top = Decimal(1), T + U
    xs = {Decimal(0), Decimal(1), xp}
    for lv in _LEVELS:
        c = top + Decimal(lv)
        s = (c * c - 4 * T * U).sqrt()
        if U > 0:
            xs.add(2 * U / (c + s))
        if c + s < 2 * T:
            xs.add((c + s) / (2 * T))
    return sorted(x.sqrt() for x in xs if 0 <= x <= 1), top


def g_exact(mmin: int, mmax: int, T: float | Decimal, U: float | Decimal
            ) -> list[Decimal]:
    """`G_mmin .. G_mmax` at `(T, U)` (floats taken at their exact values)
    in the current decimal context plus 10 guard digits, by the module
    docstring's quadrature. `mmin >= -1` needs `U > 0` when negative."""
    Td = T if isinstance(T, Decimal) else Decimal(T)
    Ud = U if isinstance(U, Decimal) else Decimal(U)
    if Td < 0 or Ud < 0 or mmax < mmin or (mmin < 0 and Ud == 0):
        raise ValueError(f"g_exact({mmin}, {mmax}, {T}, {U})")
    prec = decimal.getcontext().prec + 10
    with decimal.localcontext() as ctx:
        ctx.prec = prec
        ts, top = _breaks(Td, Ud)
        nodes = _tanh_sinh(_TS_LEVEL, prec)
        cut = -Decimal(prec) * Decimal("2.31") - 60
        acc = [Decimal(0)] * (mmax - mmin + 1)
        for a, b in zip(ts, ts[1:], strict=False):
            span = b - a
            for k, (z, w) in enumerate(nodes):
                for t in ((a + span * z,) if k == 0 else
                          (a + span * z, b - span * z)):
                    if t <= 0:
                        continue
                    x = t * t
                    e = -Td * x - Ud / x + top
                    if e < cut:
                        continue
                    f = e.exp() * w * span
                    p = x ** mmin if mmin >= 0 else 1 / x
                    for i in range(len(acc)):
                        acc[i] += f * p
                        p *= x
        scale = (Ud - top).exp()
        return [+(v * scale) for v in acc]


def roots_weights_exact_f12(op: str, n: int, T: float, U: float,
                            digits: int = 40
                            ) -> tuple[list[Decimal], list[Decimal]]:
    """The n-point Yukawa (`op = "yukawa"`) or Slater (`"slater"`) rule at
    `(T, U)`, `U > 0`, to ~`digits` digits (module docstring)."""
    if op not in ("yukawa", "slater"):
        raise ValueError(f"op {op!r} is not yukawa or slater")
    with decimal.localcontext() as ctx:
        ctx.prec = digits + 40
        g = g_exact(-1, 2 * n - 1, T, U)  # G_-1 .. G_(2n-1)
        if op == "slater":
            mu = [g[m] - g[m + 1] for m in range(2 * n)]
        else:
            mu = g[1:]
        return _chebyshev(mu, n, digits)
