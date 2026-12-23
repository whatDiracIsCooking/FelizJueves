"""`G_m(T, U)`, the Yukawa / Slater fundamental, in fp64 as the device runs it.

    yukawa(top, T, U) -> (sqrt(U) G_-1, G_0, .., G_top)   floats
    slater(top, T, U) -> (sqrt(U)(G_-1 - G_0), G_0 - G_1, ..)  floats
    erfcx(x)          -> exp(x^2) erfc(x), x >= 0         float
    device_text()     -> str   the `fj_yukawa<M>` routine the writer carries
    T_PAD, U_LAGUERRE, N_LAGUERRE, K_TAIL, laguerre_table()

THE FUNCTION (#816). For `m >= -1`

    G_m(T, U) = INT_0^1 t^(2m) exp(-T t^2 - U (1 - t^2) / t^2) dt

with `T = rho |PQ|^2` and `U = g^2 / (4 rho)`: the Coulomb `[0]^(m) = S
F_m(T)` becomes `S G_m(T, U)` for `exp(-g r) / r` and `S (g / (2 rho))
(G_(m-1) - G_m)` for `exp(-g r)` (`hgp.recurrence.f12_prelude`; [61]).
`U = 0` is the Boys function. Slot 0
of the output is `b G_-1`, `b = sqrt(U)`, not `G_-1`: `G_-1` diverges like
`1 / b` as `U -> 0` while `b G_-1` tends to `sqrt(pi) / 2 exp(...)`-finite
values, and the Slater fundamental reads it as `(b / theta) G_-1`, so the
product is the one quantity it needs and stays finite at `g = 0` (the
Slater operator at `g = 0` is 1, the product of two overlaps).

THE ROUTE ([62]'s closed forms and recurrence, then two more). Three
branches, each a fixed loop count, nothing but `exp`,
`sqrt` and `erfc` from the platform:

* `T >= max(U, top + T_PAD)` -- CLOSED FORMS AND UPWARD. With `a = sqrt T`,
  `E1 = exp(-T) erfcx(b - a)`, `E2 = exp(-T) erfcx(b + a)`,

      b G_-1 = (sqrt(pi) / 4)       (E1 + E2)
      G_0    = (sqrt(pi) / (4 a))   (E1 - E2)
      G_m    = ((2m - 1) G_(m-1) + 2U G_(m-2) - exp(-T)) / (2T)

  (`rys.yukawa_exact` re-derives both). For `b < a`, `E1 = 2 exp(b (b -
  2a)) - exp(-T) erfcx(a - b)`, the exponent spelled so that nothing
  overflows. The recurrence cancels where `T` is small against `m` or `U`;
  this branch is where it does not.
* `U < U_LAGUERRE` (and `T` below the switch) -- A BOUNDARY-VALUE SOLVE.
  The recurrence for `m = 1 .. M`, `M = top + K_TAIL`, is a tridiagonal
  system in `G_0 .. G_(M-1)` given `b G_-1` (its closed form, a sum: no
  cancellation) and `G_M ~ exp(-T) / (2M + 1 + 2U - 2T)` (Laplace at `t =
  1`); its error decays going down, as Miller's does for a Boys downward
  recurrence (Olver's method). Thomas elimination, no pivoting: the system
  is diagonally dominant for `m > U + T` and measured stable below.
* otherwise -- GAUSS-LAGUERRE. `v = (1 - t^2) / t^2` and `w = U v` give
  `G_m = (1 / (2U)) INT_0^inf e^-w s^(m + 3/2) exp(-T s) dw`, `s = U / (U +
  w)`, smooth on the scale `U`: an `N_LAGUERRE`-point Gauss-Laguerre rule
  (constants, Newton-polished at 40 digits).

`erfcx(x)`, `x >= 0`: below 26 `exp(xh^2) exp((x - xh)(x + xh)) erfc(x)`
with `xh = (double)(float) x`, so `xh^2` is exact and the large exponent
carries no rounding; from 26, where `erfc` underflows, the asymptotic
series to ten terms (its next term is below 1e-19).

THE SLATER DIFFERENCES (`slater`). The Slater seed reads `G_(m-1) - G_m`,
which cancels where `U` is large and `G_m` barely moves with `m` -- the
Gauss-Laguerre branch, where it cost ~1e-12 relative at `U = 1000`. There
the difference is formed under the sum, `t^2 = s` and `1 - s = w / (U + w)`
exactly; in the other two branches it is the subtraction of `yukawa`'s
values, where `G_m` falls with `m` and nothing much cancels.

MEASURED (test/test_yukawa.py, against `rys.yukawa_exact` at 40 digits):
the bound and its grid are in that test's docstring, `REL_BOUND`.

`yukawa` is the device routine's operation order, statement for statement,
so the interpreter (`yukawa=` injected) and the card run one algorithm;
`device_text` writes that routine with the same constants, spelled by
`repr`.
"""

from __future__ import annotations

import decimal
import math
import struct
from decimal import Decimal
from functools import cache

T_PAD = 20.0  # the upward branch from T = max(U, top + T_PAD)
U_LAGUERRE = 3.0  # Gauss-Laguerre from U = U_LAGUERRE (below the switch)
N_LAGUERRE = 96
K_TAIL = 90  # the boundary-value system's extra orders, M = top + K_TAIL
ERFCX_SWITCH = 26.0  # erfc(26) ~ 6e-296: the asymptotic series from here
ERFCX_TERMS = 10
SQRT_PI = math.sqrt(math.pi)

__all__ = ["ERFCX_SWITCH", "K_TAIL", "N_LAGUERRE", "T_PAD", "U_LAGUERRE",
           "device_text", "erfcx", "laguerre_table", "moments", "slater", "yukawa"]


# --- the constants ---------------------------------------------------------------


def _laguerre_p(x: Decimal, n: int) -> tuple[Decimal, Decimal]:
    """L_(n-1)(x) and L_n(x)."""
    p0, p1 = Decimal(1), 1 - x
    for k in range(1, n):
        p0, p1 = p1, ((2 * k + 1 - x) * p1 - k * p0) / (k + 1)
    return p0, p1


@cache
def laguerre_table() -> tuple[tuple[float, ...], tuple[float, ...]]:
    """The `N_LAGUERRE`-point Gauss-Laguerre nodes and weights, Newton on
    `L_N` at 40 digits from numpy's nodes and rounded once (numpy's own
    weights carry ~1e-14 relative errors, #468)."""
    import numpy as np

    n = N_LAGUERRE
    guesses, _ = np.polynomial.laguerre.laggauss(n)
    xs, ws = [], []
    with decimal.localcontext() as ctx:
        ctx.prec = 50
        tol = Decimal(10) ** -42
        for g in guesses:
            x = Decimal(float(g))
            for _ in range(100):
                p0, p1 = _laguerre_p(x, n)
                dx = p1 / (n * (p1 - p0) / x)
                x -= dx
                if abs(dx) <= tol * x:
                    break
            _, q = _laguerre_p(x, n + 1)
            xs.append(float(x))
            ws.append(float(x / ((n + 1) ** 2 * q * q)))
    return tuple(xs), tuple(ws)


# --- the fp64 route: the device routine, statement for statement ----------------


def _to_f32(x: float) -> float:
    """`(double)(float)x`, round to nearest."""
    return struct.unpack("f", struct.pack("f", x))[0]


def erfcx(x: float) -> float:
    """`exp(x^2) erfc(x)` for `x >= 0` (module docstring)."""
    if x < ERFCX_SWITCH:
        xh = _to_f32(x)
        return math.exp(xh * xh) * math.exp((x - xh) * (x + xh)) * math.erfc(x)
    h = 0.5 / (x * x)
    term = 1.0
    total = 1.0
    for n in range(1, ERFCX_TERMS):
        term = -term * (2 * n - 1) * h
        total = total + term
    return total / (x * SQRT_PI)


def yukawa(top: int, T: float, U: float) -> tuple[float, ...]:
    """`(b G_-1, G_0, .., G_top)` at `(T, U)`, fp64, `b = sqrt(U)`: the
    device's `fj_yukawa<top>` in the same operation order."""
    if type(top) is not int or top < 0:
        raise ValueError(f"top = {top!r} is not an int >= 0")
    T, U = float(T), float(U)
    if not (T >= 0.0 and U >= 0.0) or math.isinf(T) or math.isinf(U):
        raise ValueError(f"T = {T!r}, U = {U!r}: finite and >= 0")
    G = [0.0] * (top + 2)
    e = math.exp(-T)
    b = math.sqrt(U)
    a = math.sqrt(T)
    if T >= U and T >= top + T_PAD:
        e2 = e * erfcx(b + a)
        if b < a:
            e1 = 2.0 * math.exp(b * (b - 2.0 * a)) - e * erfcx(a - b)
        else:
            e1 = e * erfcx(b - a)
        G[0] = 0.25 * SQRT_PI * (e1 + e2)
        G[1] = 0.25 * SQRT_PI / a * (e1 - e2)
        h = 0.5 / T
        for m in range(1, top + 1):
            ups = 2.0 * U * G[m - 1] if m > 1 else 2.0 * b * G[0]
            G[m + 1] = ((2 * m - 1) * G[m] + ups - e) * h
        return tuple(G)
    if U < U_LAGUERRE:
        if b < a:
            e1 = 2.0 * math.exp(b * (b - 2.0 * a)) - e * erfcx(a - b)
        else:
            e1 = e * erfcx(b - a)
        G[0] = 0.25 * SQRT_PI * (e1 + e * erfcx(b + a))
        M = top + K_TAIL
        gM = e / (2 * M + 1 + 2.0 * U - 2.0 * T)
        # rows m = 1..M, unknown G_(m-1) on the diagonal: -2U G_(m-2) -
        # (2m - 1) G_(m-1) + 2T G_m = -exp(-T); cp, dp the Thomas sweep
        cp = [0.0] * (M + 1)
        dp = [0.0] * (M + 1)
        c = 2.0 * T
        lo = -2.0 * U
        cp[1] = c / -1.0
        dp[1] = (-e + 2.0 * b * G[0]) / -1.0
        for m in range(2, M + 1):
            d = -e - 2.0 * T * gM if m == M else -e
            den = -(2 * m - 1) - lo * cp[m - 1]
            cp[m] = c / den
            dp[m] = (d - lo * dp[m - 1]) / den
        x = dp[M]
        for m in range(M - 1, 0, -1):
            x = dp[m] - cp[m] * x
            if m <= top + 1:
                G[m] = x
        return tuple(G)
    xs, ws = laguerre_table()
    acc = [0.0] * (top + 2)
    for i in range(N_LAGUERRE):
        s = U / (U + xs[i])
        p = ws[i] * math.exp(-T * s) * math.sqrt(s)
        acc[0] = acc[0] + p
        for m in range(top + 1):
            p = p * s
            acc[m + 1] = acc[m + 1] + p
    G[0] = acc[0] / (2.0 * b)
    h = 0.5 / U
    for m in range(top + 1):
        G[m + 1] = acc[m + 1] * h
    return tuple(G)


def moments(top: int, T: float, U: float, slater_differences: bool = False
            ) -> tuple[float, ...]:
    """`yukawa(top, T, U)`, or `slater(top, T, U)` when
    `slater_differences`: the `ir.Yukawa` statement's meaning, the one
    evaluator a caller injects (`yukawa=`)."""
    return (slater if slater_differences else yukawa)(top, T, U)


def slater(top: int, T: float, U: float) -> tuple[float, ...]:
    """`(b (G_-1 - G_0), G_0 - G_1, .., G_(top-1) - G_top)`, fp64: the
    Slater operator's differences, the device's `fj_slater<top>` in the same
    operation order (module docstring, "THE SLATER DIFFERENCES")."""
    T, U = float(T), float(U)
    if (T >= U and T >= top + T_PAD) or U < U_LAGUERRE:
        G = yukawa(top, T, U)
        b = math.sqrt(U)
        D = [0.0] * (top + 1)
        D[0] = G[0] - b * G[1]
        for m in range(1, top + 1):
            D[m] = G[m] - G[m + 1]
        return tuple(D)
    if type(top) is not int or top < 0:
        raise ValueError(f"top = {top!r} is not an int >= 0")
    b = math.sqrt(U)
    xs, ws = laguerre_table()
    acc = [0.0] * (top + 1)
    for i in range(N_LAGUERRE):
        s = U / (U + xs[i])
        q = xs[i] / (U + xs[i])
        p = ws[i] * math.exp(-T * s) * math.sqrt(s) * q
        acc[0] = acc[0] + p
        for m in range(1, top + 1):
            p = p * s
            acc[m] = acc[m] + p
    D = [0.0] * (top + 1)
    D[0] = acc[0] / (2.0 * b)
    h = 0.5 / U
    for m in range(1, top + 1):
        D[m] = acc[m] * h
    return tuple(D)


# --- the device routine's text -------------------------------------------------


def _table(name: str, values) -> str:
    body = ",\n".join("    " + ", ".join(repr(float(v)) for v in values[i:i + 3])
                      for i in range(0, len(values), 3))
    return f"__constant__ double {name}[{len(values)}] = {{\n{body}\n}};\n"


def device_text(*, prefix: str = "fj_yukawa", qualifier: str = "__device__"
                ) -> str:
    """`fj_yukawa<M>(T, U, G)`, `G[0] = sqrt(U) G_-1`, `G[m + 1] = G_m` for
    `m` in `0..M`, as `yukawa` computes it, with its constant tables and
    its `erfcx`: one text, carried by every unit that holds an
    `ir.Yukawa` (emit/_c.py)."""
    xs, ws = laguerre_table()
    up = prefix.upper()
    sp = repr(SQRT_PI)
    return (
        f"// G_m(T, U) = INT_0^1 t^(2m) exp(-T t^2 - U (1 - t^2) / t^2) dt\n"
        f"// (felizjueves.rys.yukawa, #816): G[0] = sqrt(U) G_-1, G[m + 1] =\n"
        f"// G_m, m = 0..M. From T = max(U, M + {T_PAD!r}): closed forms in erfcx\n"
        f"// and the upward recurrence. Below, for U < {U_LAGUERRE!r}: the\n"
        f"// recurrence as a tridiagonal boundary-value system to M + {K_TAIL}\n"
        f"// (Thomas). Otherwise\n"
        f"// a {N_LAGUERRE}-point Gauss-Laguerre rule in w = U (1 - t^2) / t^2.\n"
        + _table(f"{up}_X", xs) + _table(f"{up}_W", ws) +
        f"{qualifier} __forceinline__ double {prefix}_erfcx(double x) {{\n"
        f"    if (x < {ERFCX_SWITCH!r}) {{\n"
        f"        const double xh = (double)(float)x;\n"
        f"        return exp(xh * xh) * exp((x - xh) * (x + xh)) * erfc(x);\n"
        f"    }}\n"
        f"    const double h = 0.5 / (x * x);\n"
        f"    double term = 1.0;\n"
        f"    double total = 1.0;\n"
        f"    for (int n = 1; n < {ERFCX_TERMS}; ++n) {{\n"
        f"        term = -term * (double)(2 * n - 1) * h;\n"
        f"        total = total + term;\n"
        f"    }}\n"
        f"    return total / (x * {sp});\n"
        f"}}\n"
        f"template <int M>\n"
        f"{qualifier} __forceinline__ void {prefix}(double T, double U, "
        f"double (&G)[M + 2]) {{\n"
        f"    const double e = exp(-T);\n"
        f"    const double b = sqrt(U);\n"
        f"    const double a = sqrt(T);\n"
        f"    if (T >= U && T >= (double)M + {T_PAD!r}) {{\n"
        f"        const double e2 = e * {prefix}_erfcx(b + a);\n"
        f"        const double e1 = (b < a)\n"
        f"            ? 2.0 * exp(b * (b - 2.0 * a)) - e * {prefix}_erfcx(a - b)\n"
        f"            : e * {prefix}_erfcx(b - a);\n"
        f"        G[0] = 0.25 * {sp} * (e1 + e2);\n"
        f"        G[1] = 0.25 * {sp} / a * (e1 - e2);\n"
        f"        const double h = 0.5 / T;\n"
        f"#pragma unroll\n"
        f"        for (int m = 1; m <= M; ++m) {{\n"
        f"            const double ups = (m > 1) ? 2.0 * U * G[m - 1] "
        f": 2.0 * b * G[0];\n"
        f"            G[m + 1] = ((double)(2 * m - 1) * G[m] + ups - e) * h;\n"
        f"        }}\n"
        f"        return;\n"
        f"    }}\n"
        f"    if (U < {U_LAGUERRE!r}) {{\n"
        f"        const double e1 = (b < a)\n"
        f"            ? 2.0 * exp(b * (b - 2.0 * a)) - e * {prefix}_erfcx(a - b)\n"
        f"            : e * {prefix}_erfcx(b - a);\n"
        f"        G[0] = 0.25 * {sp} * (e1 + e * {prefix}_erfcx(b + a));\n"
        f"        constexpr int K = M + {K_TAIL};\n"
        f"        const double gM = e / ((double)(2 * K + 1) + 2.0 * U - 2.0 * T);\n"
        f"        double cp[K + 1];\n"
        f"        double dp[K + 1];\n"
        f"        const double c = 2.0 * T;\n"
        f"        const double lo = -2.0 * U;\n"
        f"        cp[1] = c / -1.0;\n"
        f"        dp[1] = (-e + 2.0 * b * G[0]) / -1.0;\n"
        f"        for (int m = 2; m <= K; ++m) {{\n"
        f"            const double d = (m == K) ? -e - 2.0 * T * gM : -e;\n"
        f"            const double den = -(double)(2 * m - 1) - lo * cp[m - 1];\n"
        f"            cp[m] = c / den;\n"
        f"            dp[m] = (d - lo * dp[m - 1]) / den;\n"
        f"        }}\n"
        f"        double x = dp[K];\n"
        f"        for (int m = K - 1; m > 0; --m) {{\n"
        f"            x = dp[m] - cp[m] * x;\n"
        f"            if (m <= M + 1) {{\n"
        f"                G[m] = x;\n"
        f"            }}\n"
        f"        }}\n"
        f"        return;\n"
        f"    }}\n"
        f"    double acc[M + 2];\n"
        f"#pragma unroll\n"
        f"    for (int m = 0; m < M + 2; ++m) {{\n"
        f"        acc[m] = 0.0;\n"
        f"    }}\n"
        f"    for (int i = 0; i < {N_LAGUERRE}; ++i) {{\n"
        f"        const double s = U / (U + {up}_X[i]);\n"
        f"        double p = {up}_W[i] * exp(-T * s) * sqrt(s);\n"
        f"        acc[0] = acc[0] + p;\n"
        f"#pragma unroll\n"
        f"        for (int m = 0; m <= M; ++m) {{\n"
        f"            p = p * s;\n"
        f"            acc[m + 1] = acc[m + 1] + p;\n"
        f"        }}\n"
        f"    }}\n"
        f"    G[0] = acc[0] / (2.0 * b);\n"
        f"    const double h = 0.5 / U;\n"
        f"#pragma unroll\n"
        f"    for (int m = 0; m <= M; ++m) {{\n"
        f"        G[m + 1] = acc[m + 1] * h;\n"
        f"    }}\n"
        f"}}\n"
        f"// The Slater differences D[0] = sqrt(U) (G_-1 - G_0), D[m] = G_(m-1)\n"
        f"// - G_m: in the Gauss-Laguerre branch formed under the sum, by the\n"
        f"// exact 1 - s = w / (U + w); elsewhere from {prefix}<M>.\n"
        f"template <int M>\n"
        f"{qualifier} __forceinline__ void {prefix}_slater(double T, double U, "
        f"double (&D)[M + 1]) {{\n"
        f"    if ((T >= U && T >= (double)M + {T_PAD!r}) || U < {U_LAGUERRE!r}) {{\n"
        f"        double G[M + 2];\n"
        f"        {prefix}<M>(T, U, G);\n"
        f"        D[0] = G[0] - sqrt(U) * G[1];\n"
        f"#pragma unroll\n"
        f"        for (int m = 1; m <= M; ++m) {{\n"
        f"            D[m] = G[m] - G[m + 1];\n"
        f"        }}\n"
        f"        return;\n"
        f"    }}\n"
        f"    const double b = sqrt(U);\n"
        f"    double acc[M + 1];\n"
        f"#pragma unroll\n"
        f"    for (int m = 0; m <= M; ++m) {{\n"
        f"        acc[m] = 0.0;\n"
        f"    }}\n"
        f"    for (int i = 0; i < {N_LAGUERRE}; ++i) {{\n"
        f"        const double s = U / (U + {up}_X[i]);\n"
        f"        const double q = {up}_X[i] / (U + {up}_X[i]);\n"
        f"        double p = {up}_W[i] * exp(-T * s) * sqrt(s) * q;\n"
        f"        acc[0] = acc[0] + p;\n"
        f"#pragma unroll\n"
        f"        for (int m = 1; m <= M; ++m) {{\n"
        f"            p = p * s;\n"
        f"            acc[m] = acc[m] + p;\n"
        f"        }}\n"
        f"    }}\n"
        f"    D[0] = acc[0] / (2.0 * b);\n"
        f"    const double h = 0.5 / U;\n"
        f"#pragma unroll\n"
        f"    for (int m = 1; m <= M; ++m) {{\n"
        f"        D[m] = acc[m] * h;\n"
        f"    }}\n"
        f"}}\n"
    )
