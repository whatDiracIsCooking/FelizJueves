"""`G_m(T, U)` to ~`digits` digits in `decimal`: the ground truth for
`rys.yukawa`'s fp64 route, sharing nothing with it but the definition.

    yukawa_exact(top, T, U, digits=40) -> [G_-1, G_0, .., G_top]   Decimals
    erfcx_exact(x)                     -> exp(x^2) erfc(x)          Decimal

THE FUNCTION (#816; [61], `docs/references.md`):

    G_m(T, U) = INT_0^1 t^(2m) exp(-T t^2 - U (1 - t^2) / t^2) dt,  m >= -1

`U = 0` is the Boys function `F_m(T)` (`G_-1` diverges there and is
refused). With `a = sqrt(T)`, `b = sqrt(U)` the two lowest orders are closed
(Gaussian integrals of `exp(-a^2 t^2 - b^2 / t^2)`, re-derived for this
module):

    G_0  = sqrt(pi) / (4 a) exp(-T) [erfcx(b - a) - erfcx(b + a)]
    G_-1 = sqrt(pi) / (4 b) exp(-T) [erfcx(b - a) + erfcx(b + a)]

and every higher order follows from the upward recurrence (an integration
by parts of `t^(2m-1) d/dt exp(...)`)

    2T G_m = (2m - 1) G_(m-1) + 2U G_(m-2) - exp(-T)

which loses digits where `T` is small. So this route does not trust a
precision: it runs the closed forms and the recurrence at a working
precision `P`, again at `2P`, and doubles until the two agree to `digits`
-- the loss is measured, not modelled. `T = 0` has its own closed form,
`G_-1(0, U) = sqrt(pi) / (2 b) erfcx(b)` and `(2m + 1) G_m = 1 - 2U
G_(m-1)`, run the same way.

`erfcx` is the positive Kummer series of `erf` (`exp(-x^2) SUM 2^k
x^(2k+1) / (2k+1)!!`, no cancellation inside it) where `x^2` is below the
working precision's digits, and the asymptotic series of `erfcx` above it,
whose smallest term is then below the precision; a negative argument by
`erfcx(-x) = 2 exp(x^2) - erfcx(x)`. Used by the tests only.
"""

from __future__ import annotations

import decimal
from decimal import Decimal

__all__ = ["erfcx_exact", "pi_exact", "yukawa_exact"]

_LN10 = Decimal("2.302585092994045684017960440")


def _arctan_inv(n: int) -> Decimal:
    """arctan(1/n) at the context's precision, by its Taylor series."""
    eps = Decimal(10) ** -(decimal.getcontext().prec + 2)
    x = Decimal(1) / n
    n2 = n * n
    term, total, k = x, x, 0
    while abs(term) > eps:
        k += 1
        term = -term / n2
        total += term / (2 * k + 1)
    return total


def pi_exact() -> Decimal:
    """pi at the context's precision (Machin: 16 atan(1/5) - 4 atan(1/239));
    `rys.roots.PI` carries 100 digits, fewer than this route runs at."""
    with decimal.localcontext() as ctx:
        ctx.prec += 10
        out = 16 * _arctan_inv(5) - 4 * _arctan_inv(239)
    return +out


def _erfc_series(x: Decimal) -> Decimal:
    """erfc(x), x >= 0, by the Kummer series of erf, at the context's
    precision plus the `x^2 / ln 10` digits `1 - erf` cancels."""
    ctx = decimal.getcontext()
    with decimal.localcontext() as inner:
        inner.prec = ctx.prec + int(x * x / _LN10) + 10
        eps = Decimal(10) ** -(inner.prec + 2)
        term = x
        total = term
        k = 0
        x2 = 2 * x * x
        while term > eps * total:
            k += 1
            term = term * x2 / (2 * k + 1)
            total += term
        erf = 2 / pi_exact().sqrt() * (-x * x).exp() * total
        out = 1 - erf
    return +out


def erfcx_exact(x: Decimal) -> Decimal:
    """`exp(x^2) erfc(x)` at the context's precision (module docstring)."""
    if x < 0:
        y = -x
        return 2 * (y * y).exp() - erfcx_exact(y)
    prec = decimal.getcontext().prec
    if x * x <= (prec + 10) * _LN10 or x == 0:
        if x == 0:
            return Decimal(1)
        return (x * x).exp() * _erfc_series(x)
    # asymptotic: 1/(x sqrt(pi)) SUM (-1)^n (2n-1)!! / (2 x^2)^n, to the
    # smallest term, which is ~exp(-x^2) relative and below the precision
    h = 1 / (2 * x * x)
    term, total, n = Decimal(1), Decimal(1), 0
    eps = Decimal(10) ** -(prec + 5)
    while True:
        n += 1
        nxt = -term * (2 * n - 1) * h
        if abs(nxt) >= abs(term) or abs(nxt) < eps:
            break
        term = nxt
        total += term
    return total / (x * pi_exact().sqrt())


def _route(top: int, T: Decimal, U: Decimal) -> list[Decimal]:
    """G_-1..G_top at the context's precision, no check."""
    if U == 0:
        raise ValueError("G_-1 diverges at U = 0: G_m(T, 0) is F_m(T)")
    b = U.sqrt()
    if T == 0:
        g = [pi_exact().sqrt() / (2 * b) * erfcx_exact(b)]
        for m in range(top + 1):
            g.append((1 - 2 * U * g[-1]) / (2 * m + 1))
        return g
    a = T.sqrt()
    emt = (-T).exp()
    e1 = erfcx_exact(b - a)
    e2 = erfcx_exact(b + a)
    sp = pi_exact().sqrt()
    g = [sp / (4 * b) * emt * (e1 + e2), sp / (4 * a) * emt * (e1 - e2)]
    for m in range(1, top + 1):
        g.append(((2 * m - 1) * g[m] + 2 * U * g[m - 1] - emt) / (2 * T))
    return g


def yukawa_exact(top: int, T: float | Decimal, U: float | Decimal,
                 digits: int = 40) -> list[Decimal]:
    """`[G_-1(T, U), G_0, .., G_top]`, each to `digits` digits (a float is
    taken at its exact value). Refuses `U = 0` (`G_-1` diverges)."""
    if type(top) is not int or top < 0:
        raise ValueError(f"top = {top!r} is not an int >= 0")
    Td = T if isinstance(T, Decimal) else Decimal(T)
    Ud = U if isinstance(U, Decimal) else Decimal(U)
    if Td < 0 or Ud < 0:
        raise ValueError(f"T = {T}, U = {U}: both must be >= 0")
    prec = digits + 20
    with decimal.localcontext() as ctx:
        ctx.prec = prec
        ctx.Emin, ctx.Emax = -10**9, 10**9
        lo = _route(top, Td, Ud)
        while True:
            ctx.prec = 2 * prec
            hi = _route(top, Td, Ud)
            tol = Decimal(10) ** -(digits + 2)
            if all(abs(x - y) <= tol * abs(y) for x, y in zip(lo, hi,
                                                              strict=True)):
                ctx.prec = digits + 5
                return [+y for y in hi]
            if prec > 20000:
                raise ArithmeticError(f"G_m({T}, {U}) did not settle")
            prec, lo = 2 * prec, hi
