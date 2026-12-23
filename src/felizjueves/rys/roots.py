"""The Rys rule in fp64, as the device computes it, for `N` in 1..`N_MAX`.

    roots_weights(n, T) -> (x, w)     nodes x in (0, 1), weights w, fp64
    device_text()       -> str        the `fj_rys<N>` routine the writer carries
    roots_weights_f12(op, n, T, U)    the Yukawa / Slater rules (#814)
    device_text_f12()   -> str        `fj_rys_yukawa<N>`, `fj_rys_slater<N>`
    T_SWITCH, M_LEGENDRE, N_MAX, BISECTIONS, legendre_half(), laguerre(n)

The measure is `dmu(x) = (1/2) x^(-1/2) exp(-T x) dx` on `[0, 1]`, so the
N-point Gauss rule has `SUM_n w_n x_n^m = F_m(T)` for `m <= 2N - 1`, and a
primitive quartet of total angular momentum `L` needs `N = L // 2 + 1`
nodes. `N_MAX = 5` reaches `(dd|dd)`, the fused F ladder's top.

THE ROUTE (#468's spike, `experimental/rys/roots.py`, settled there for
`N <= 3` against a 50-digit route; widened here to `N <= 5` and made
device-shaped -- no eigensolver, no library, every loop a fixed count):

* `T >= T_SWITCH`: `x = s / T` turns the measure into generalised
  Gauss-Laguerre with `alpha = -1/2` on `[0, T]`; dropping `[T, inf)` leaves
  the rule `x_n = s_n / T`, `w_n = v_n / (2 sqrt(T))` on CONSTANTS `(s, v)`
  (`laguerre(n)`, computed once in `decimal` and rounded). The dropped tail
  is `O(e^-T T^(2N - 3/2))` relative: at `N = 5` it is ~1e-11 at T = 60 and
  ~1e-17 at T = 80, which is where the switch sits (#468's 50 held for
  `N <= 3` only, as its README says).
* `T < T_SWITCH`: with `x = t^2` the measure is `exp(-T t^2) dt` on
  `[0, 1]`; discretise it on the positive half of an `M_LEGENDRE`-point
  Gauss-Legendre rule (the nodes squared, `y_j`, and the weights `u_j`, both
  constants), `mu_j = u_j exp(-T y_j)`. The Stieltjes procedure gives the
  monic three-term coefficients `a_k`, `b_k` (each `p_k(y_j)` re-run from
  the coefficients so far, so nothing but `mu` is an array); the nodes are
  the Jacobi matrix's eigenvalues by Sturm bisection on `[0, 1]`
  (`BISECTIONS` halvings, the LDL^T pivot count), and the weights the
  Christoffel numbers `1 / SUM_k p_k(x)^2 / (b_0 ... b_k)`.

MEASURED (test/test_rys_roots.py, against `rys.exact` at 40 digits, every
`N`, `T` from 0 through `1e-300` to `1e6` and densely across the switch):
nodes and weights within 7e-15 relative. `M_LEGENDRE = 88` keeps margin:
72 misses by 1e-12 at `N = 5` just below the switch, 80 is the edge.
Newton polishing after the bisection was tried and bought nothing.

`roots_weights` is the device routine's operation order, statement for
statement, so the interpreter (`rys=` injected) and the card run one
algorithm; only `exp` and `sqrt` are the platform's. `device_text` writes
that routine with the same constants, each spelled by `repr` (shortest
round trip), so the card reads exactly the doubles the host does.

THE F12 RULES (#814). The Yukawa `exp(-g r12) / r12` and Slater `exp(-g
r12)` fundamentals are the Coulomb one with the Boys function replaced
(`reference/pq.py` and `hgp/recurrence.py` have the derivation,
docs/references.md entries 61 to 63): with `U = g^2 / (4 rho)` per primitive pair,

    Yukawa   (1/2) x^(-1/2) exp(-T x) exp(-U (1 - x) / x) dx      on [0, 1]
    Slater   the same times (1 - x) / x,

whose `x^m` moments are `G_m(T, U)` and `G_(m-1) - G_m`; Slater's
prefactor `g / (2 rho)` is the caller's (`rys.recurrence.quartet_rule`
folds it into `S`). The 2D recurrence's coefficients depend on the node
only, so a rule of either measure drops into the same root loop.

Neither branch above carries over. The Laguerre constants are the Coulomb
measure's large-`T` asymptotics, and `exp(-U / x)` removes the mass near
`x = 0` they rely on; and 44 Legendre points in `t` on `[0, 1]` do not
resolve a measure that is cut off at `x ~ U / 80` on the left (`U` down to
1e-6: four decades in `t`) and at `x ~ 80 / T` on the right, nor one that
is a peak of width `~1 / sqrt(T)` at `x = sqrt(U / T)`. So the F12 rules
have ONE route of their own, every `T`, chosen by measurement:

* The support. `psi(x) = -T x - U / x` peaks at `x_p = sqrt(U / T)` (`T >
  U`) or at `x = 1`; `[x_lo, x_hi]` is where `psi >= psi_max -
  F12_LAMBDA`, the roots of a quadratic in closed form (`x_lo = 2U / (c +
  s)`, the stable root; `x_hi` clipped to 1). 80 is the Coulomb branch's
  own worst case (`exp(-80 x)` on `[0, 1]`), and holds the `x^9` moment's
  tail: 60 and 100 measure the same.
* The variable. `t = sqrt(x) = tau softplus(v)`, `tau = 1/sqrt(T)` (1 for
  `T <= 1`): logarithmic in `t` far below `tau` (the `exp(-U / x)` cutoff,
  any number of decades) and linear above it (the Gaussian `exp(-T x)`).
  Uniform panels in `ln x` were tried and need ~2x the points (the
  Gaussian side is double-exponential there); geometric panels in `t` do
  not converge on the Gaussian side at all.
* The discretisation. `F12_PANELS = 12` panels of `F12_POINTS = 16`
  Gauss-Legendre points (`legendre_rule`, 40 digits, rounded once) across
  `[v_lo, v_hi]`: 192 `(y_j, mu_j)`. 14 x 12 misses by 4e-13, 16 x 10 by
  2e-12; 12 x 16 is converged.
* The exponent without cancellation. `psi(x) - psi_max` is
  `-(sqrt(T) x - sqrt(U))^2 / x` for an interior peak and `(1 - x)(T - U /
  x)` (`1 - x` exact by Sterbenz near 1) for a peak at `x = 1`, formed from
  the node `x` the recurrence sees; `exp(U - psi_max)` multiplies the
  weights last, so nothing underflows early. The naive `-T x - U / x +
  psi_max` cancels terms of size `psi_max` and cost 6e-14.
* Stieltjes on `z = (x - x_lo) / (x_hi - x_lo)` in `[0, 1]`, then the
  Coulomb route's bisection and Christoffel numbers unchanged; `x = x_lo +
  (x_hi - x_lo) z`.

MEASURED (test/test_rys_f12.py, against `rys.exact.roots_weights_exact_f12`
at 40 digits, every `N`, `T` in {0 .. 1e6} crossed with `U` in {1e-6 ..
300}): nodes within 4.5e-15 relative, weights within `1.4e-14 kappa`,
`kappa = 1 + U + psi_max`. `kappa` is the integral's own condition number
(an `exp` of an argument of size `psi_max`, and an endpoint at `x = 1`
where the integrand is steepest, `~U`): no fp64 evaluation from `(T, U)`
does better, since rounding `T` and `U` themselves moves the result that
much. Below `U = 1e-6` the left cutoff outruns the panels (1e-12 at `U =
1e-10`, 1e-11 at 1e-12); `U = g^2 / (4 rho)` with `g >= 0.5` and `rho <=
1e5` keeps above 6e-7.

`U = 0`: the Yukawa rule IS `roots_weights` (the device routine calls
`fj_rys<N>`), so Yukawa at `g = 0` is the Coulomb kernel's arithmetic. The
Slater measure has infinite mass at `U = 0` (its `g / (2 rho)` prefactor is
0): the representation is `0 * infinity` there and both routines return
NaN, the domain being `g > 0`.
"""

from __future__ import annotations

import decimal
import math
from decimal import Decimal
from functools import cache

N_MAX = 5  # (dd|dd): L = 8
T_SWITCH = 80.0
M_LEGENDRE = 88  # points on [-1, 1]; the positive half, 44, is used
BISECTIONS = 64
TINY = 1e-300  # a zero Sturm pivot is replaced by this, the usual guard

# pi to 100 digits; decimal has no constant for it.
PI = Decimal(
    "3.1415926535897932384626433832795028841971693993751058209749445923078164"
    "062862089986280348253421170679"
)

__all__ = ["BISECTIONS", "F12_LAMBDA", "F12_OPERATORS", "F12_PANELS",
           "F12_POINTS", "M_LEGENDRE", "N_MAX", "PI", "T_SWITCH",
           "device_text", "device_text_f12", "gauss_decimal", "laguerre",
           "legendre_half", "legendre_rule", "n_roots", "roots_weights",
           "roots_weights_f12"]


def n_roots(L: int) -> int:
    """The rule's size for a primitive quartet of total angular momentum
    `L`: the integrand is a polynomial of degree `L` in `x`."""
    if type(L) is not int or L < 0:
        raise ValueError(f"L = {L!r} is not an int >= 0")
    return L // 2 + 1


# --- the constants, in decimal, rounded once -----------------------------------


def _legendre_p(x: Decimal, m: int) -> tuple[Decimal, Decimal]:
    """P_m(x) and P_m'(x)."""
    p0, p1 = Decimal(1), x
    for k in range(2, m + 1):
        p0, p1 = p1, ((2 * k - 1) * x * p1 - (k - 1) * p0) / k
    return p1, m * (x * p1 - p0) / (x * x - 1)


@cache
def legendre_half() -> tuple[tuple[float, ...], tuple[float, ...]]:
    """`(y, u)`: the positive nodes `t` of the `M_LEGENDRE`-point
    Gauss-Legendre rule, SQUARED (`y = t^2`, the node in `x`) and their
    weights, Newton-polished at 40 digits and rounded once. numpy's tables
    carry ~1e-14 relative errors in single weights (#468)."""
    ys, us = [], []
    with decimal.localcontext() as ctx:
        ctx.prec = 40
        tol = Decimal(10) ** -35
        for i in range(1, M_LEGENDRE // 2 + 1):
            t = Decimal(math.cos(math.pi * (i - 0.25) / (M_LEGENDRE + 0.5)))
            for _ in range(100):
                p, dp = _legendre_p(t, M_LEGENDRE)
                t -= p / dp
                if abs(p / dp) < tol:
                    break
            _, dp = _legendre_p(t, M_LEGENDRE)
            ys.append(float(t * t))
            us.append(float(2 / ((1 - t * t) * dp * dp)))
    return tuple(ys), tuple(us)


def _poly(x: Decimal, a, b, n):
    """p_0..p_n(x) (monic) and p_n'(x) by the three-term recurrence."""
    p = [Decimal(1), x - a[0]]
    dp = [Decimal(0), Decimal(1)]
    for k in range(1, n):
        p.append((x - a[k]) * p[k] - b[k] * p[k - 1])
        dp.append(p[k] + (x - a[k]) * dp[k] - b[k] * dp[k - 1])
    return p, dp[n]


def gauss_decimal(a, b, n: int, digits: int) -> tuple[list[Decimal],
                                                      list[Decimal]]:
    """The n-point Gauss rule of the monic recurrence `(a, b)` (`b[0]` the
    measure's mass) in the current-plus-`digits` decimal context: the nodes
    by Newton on `p_n` from the Jacobi matrix's float eigenvalues (bisection
    in floats, so no numpy), the weights as Christoffel numbers. Ascending."""
    guesses = _float_eigenvalues([float(v) for v in a],
                                 [float(v) for v in b], n)
    tol = Decimal(10) ** -(digits + 10)
    xs, ws = [], []
    for g in guesses:
        x = Decimal(g)
        for _ in range(200):
            p, dpn = _poly(x, a, b, n)
            step = p[n] / dpn
            x -= step
            if abs(step) <= tol * abs(x):
                break
        else:
            raise RuntimeError(f"Newton did not converge: n={n}")
        p, _ = _poly(x, a, b, n)
        h, s = Decimal(1), Decimal(0)
        for k in range(n):
            h = h * b[k]  # <p_k, p_k> = b_0 b_1 ... b_k
            s += p[k] * p[k] / h
        xs.append(+x)
        ws.append(1 / s)
    if len({str(x) for x in xs}) != n:
        raise RuntimeError(f"Newton merged two roots: n={n}")
    return xs, ws


def _float_eigenvalues(a: list[float], b: list[float], n: int) -> list[float]:
    """The Jacobi matrix's eigenvalues, ascending, by Sturm bisection on a
    Gershgorin interval: a starting guess, refined in decimal after."""
    off = [math.sqrt(v) for v in b[1:n]] + [0.0]
    lo = min(a[k] - off[k] - (off[k - 1] if k else 0.0) for k in range(n))
    hi = max(a[k] + off[k] + (off[k - 1] if k else 0.0) for k in range(n))
    out = []
    for i in range(n):
        L, H = lo, hi
        for _ in range(200):
            mid = 0.5 * (L + H)
            if _sturm(a, b, n, mid) > i:
                H = mid
            else:
                L = mid
        out.append(0.5 * (L + H))
    return out


@cache
def laguerre(n: int) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """`(s, v)`: the n-point generalised Gauss-Laguerre rule, `alpha =
    -1/2` (`a_k = 2k + 1/2`, `b_0 = sqrt(pi)`, `b_k = k (k - 1/2)`), at 40
    digits, rounded once. Ascending."""
    _check_n(n)
    with decimal.localcontext() as ctx:
        ctx.prec = 60
        a = [Decimal(2 * k) + Decimal("0.5") for k in range(n)]
        b = [PI.sqrt()] + [Decimal(k) * (Decimal(k) - Decimal("0.5"))
                           for k in range(1, n)]
        xs, ws = gauss_decimal(a, b, n, 40)
        return tuple(float(x) for x in xs), tuple(float(w) for w in ws)


def _check_n(n: int) -> None:
    if type(n) is not int or not 1 <= n <= N_MAX:
        raise ValueError(f"n = {n!r} outside 1..{N_MAX}")


# --- the fp64 rule: the device routine, statement for statement ----------------


def _sturm(a, b, n: int, x: float) -> int:
    """How many eigenvalues of the Jacobi matrix lie below `x`: the
    negative pivots of `J - x I = L D L^T`."""
    c = 0
    d = a[0] - x
    if d < 0.0:
        c += 1
    for k in range(1, n):
        if d == 0.0:
            d = TINY
        d = (a[k] - x) - b[k] / d
        if d < 0.0:
            c += 1
    return c


def roots_weights(n: int, T: float) -> tuple[tuple[float, ...],
                                             tuple[float, ...]]:
    """The n-point Rys rule at `T`, fp64: nodes ascending, weights. The
    device's `fj_rys<n>` in the same operation order (module docstring)."""
    _check_n(n)
    T = float(T)
    if not T >= 0.0 or math.isinf(T):
        raise ValueError(f"T = {T!r} is not a finite T >= 0")
    if T >= T_SWITCH:
        s, v = laguerre(n)
        h = 2.0 * math.sqrt(T)
        return tuple(x / T for x in s), tuple(w / h for w in v)
    y, u = legendre_half()
    mu = [u[j] * math.exp(-T * y[j]) for j in range(len(y))]
    a = [0.0] * n
    b = [0.0] * n
    norm_prev = 1.0
    for k in range(n):
        nrm, xn = 0.0, 0.0
        for j in range(len(y)):
            yj = y[j]
            p0, p1 = 0.0, 1.0
            for m in range(k):
                pn = (yj - a[m]) * p1 - b[m] * p0
                p0, p1 = p1, pn
            pp = mu[j] * p1 * p1
            nrm = nrm + pp
            xn = xn + pp * yj
        a[k] = xn / nrm
        b[k] = nrm if k == 0 else nrm / norm_prev
        norm_prev = nrm
    x = [0.0] * n
    for i in range(n):
        lo, hi = 0.0, 1.0
        for _ in range(BISECTIONS):
            mid = 0.5 * (lo + hi)
            if _sturm(a, b, n, mid) > i:
                hi = mid
            else:
                lo = mid
        x[i] = 0.5 * (lo + hi)
    w = [0.0] * n
    for i in range(n):
        p0, p1, h, s = 0.0, 1.0, 1.0, 0.0
        for k in range(n):
            h = h * b[k]
            s = s + p1 * p1 / h
            pn = (x[i] - a[k]) * p1 - b[k] * p0
            p0, p1 = p1, pn
        w[i] = 1.0 / s
    return tuple(x), tuple(w)


# --- the device routine's text -------------------------------------------------


def _table(name: str, values) -> str:
    body = ",\n".join("    " + ", ".join(repr(float(v)) for v in values[i:i + 3])
                      for i in range(0, len(values), 3))
    return f"__constant__ double {name}[{len(values)}] = {{\n{body}\n}};\n"


def device_text(*, prefix: str = "fj_rys", qualifier: str = "__device__"
                ) -> str:
    """`fj_rys<N>(T, x, w)`, the Rys rule as `roots_weights` computes it,
    with its constant tables: one text, carried by every unit that holds an
    `ir.Rys` (emit/_c.py). `N` above `N_MAX` is a compile-time refusal."""
    y, u = legendre_half()
    mh = len(y)
    ls = [x for n in range(1, N_MAX + 1) for x in laguerre(n)[0]]
    lw = [x for n in range(1, N_MAX + 1) for x in laguerre(n)[1]]
    up = prefix.upper()
    return (
        f"// The Rys rule (felizjueves.rys.roots): the N nodes x in (0, 1) and\n"
        f"// weights w of (1/2) x^(-1/2) exp(-T x) dx on [0, 1], SUM w x^m =\n"
        f"// F_m(T) for m <= 2N - 1. From T = {T_SWITCH!r}: generalised\n"
        f"// Gauss-Laguerre (alpha = -1/2) on constants, x = s / T, w = v /\n"
        f"// (2 sqrt(T)). Below: the measure on the positive half of a\n"
        f"// {M_LEGENDRE}-point Gauss-Legendre rule in t = sqrt(x), Stieltjes for the\n"
        f"// three-term coefficients, Sturm bisection ({BISECTIONS} halvings) for the\n"
        f"// nodes, Christoffel numbers for the weights.\n"
        + _table(f"{up}_Y", y) + _table(f"{up}_U", u)
        + _table(f"{up}_LS", ls) + _table(f"{up}_LW", lw) +
        f"template <int N>\n"
        f"{qualifier} __forceinline__ void {prefix}(double T, double (&x)[N], "
        f"double (&w)[N]) {{\n"
        f"    static_assert(N >= 1 && N <= {N_MAX}, \"{prefix}: N in 1..{N_MAX}\");\n"
        f"    if (T >= {T_SWITCH!r}) {{\n"
        f"        const int o = (N - 1) * N / 2;\n"
        f"        const double h = 2.0 * sqrt(T);\n"
        f"        for (int i = 0; i < N; ++i) {{\n"
        f"            x[i] = {up}_LS[o + i] / T;\n"
        f"            w[i] = {up}_LW[o + i] / h;\n"
        f"        }}\n"
        f"        return;\n"
        f"    }}\n"
        f"    double mu[{mh}];\n"
        f"    for (int j = 0; j < {mh}; ++j) {{\n"
        f"        mu[j] = {up}_U[j] * exp(-T * {up}_Y[j]);\n"
        f"    }}\n"
        f"    double a[N];\n"
        f"    double b[N];\n"
        f"    double norm_prev = 1.0;\n"
        f"    for (int k = 0; k < N; ++k) {{\n"
        f"        double nrm = 0.0;\n"
        f"        double xn = 0.0;\n"
        f"        for (int j = 0; j < {mh}; ++j) {{\n"
        f"            const double yj = {up}_Y[j];\n"
        f"            double p0 = 0.0;\n"
        f"            double p1 = 1.0;\n"
        f"            for (int m = 0; m < k; ++m) {{\n"
        f"                const double pn = (yj - a[m]) * p1 - b[m] * p0;\n"
        f"                p0 = p1;\n"
        f"                p1 = pn;\n"
        f"            }}\n"
        f"            const double pp = mu[j] * p1 * p1;\n"
        f"            nrm = nrm + pp;\n"
        f"            xn = xn + pp * yj;\n"
        f"        }}\n"
        f"        a[k] = xn / nrm;\n"
        f"        b[k] = (k == 0) ? nrm : nrm / norm_prev;\n"
        f"        norm_prev = nrm;\n"
        f"    }}\n"
        f"    for (int i = 0; i < N; ++i) {{\n"
        f"        double lo = 0.0;\n"
        f"        double hi = 1.0;\n"
        f"        for (int it = 0; it < {BISECTIONS}; ++it) {{\n"
        f"            const double mid = 0.5 * (lo + hi);\n"
        f"            int c = 0;\n"
        f"            double d = a[0] - mid;\n"
        f"            if (d < 0.0) {{\n"
        f"                ++c;\n"
        f"            }}\n"
        f"            for (int k = 1; k < N; ++k) {{\n"
        f"                if (d == 0.0) {{\n"
        f"                    d = {TINY!r};\n"
        f"                }}\n"
        f"                d = (a[k] - mid) - b[k] / d;\n"
        f"                if (d < 0.0) {{\n"
        f"                    ++c;\n"
        f"                }}\n"
        f"            }}\n"
        f"            if (c > i) {{\n"
        f"                hi = mid;\n"
        f"            }} else {{\n"
        f"                lo = mid;\n"
        f"            }}\n"
        f"        }}\n"
        f"        x[i] = 0.5 * (lo + hi);\n"
        f"    }}\n"
        f"    for (int i = 0; i < N; ++i) {{\n"
        f"        double p0 = 0.0;\n"
        f"        double p1 = 1.0;\n"
        f"        double h = 1.0;\n"
        f"        double s = 0.0;\n"
        f"        for (int k = 0; k < N; ++k) {{\n"
        f"            h = h * b[k];\n"
        f"            s = s + p1 * p1 / h;\n"
        f"            const double pn = (x[i] - a[k]) * p1 - b[k] * p0;\n"
        f"            p0 = p1;\n"
        f"            p1 = pn;\n"
        f"        }}\n"
        f"        w[i] = 1.0 / s;\n"
        f"    }}\n"
        f"}}\n"
    )


# --- the F12 rules (#814) -------------------------------------------------------
#
# The module docstring's "THE F12 RULES" is the derivation and the measurement.

F12_PANELS = 12  # panels in the softplus variable v
F12_POINTS = 16  # Gauss-Legendre points per panel
F12_LAMBDA = 80.0  # how far psi falls, either side of its peak, inside [x_lo, x_hi]
F12_OPERATORS = ("yukawa", "slater")


@cache
def legendre_rule(m: int) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """`(x, w)`: the whole `m`-point Gauss-Legendre rule on `[-1, 1]`,
    ascending, Newton-polished at 40 digits and rounded once (as
    `legendre_half`)."""
    xs, ws = [], []
    with decimal.localcontext() as ctx:
        ctx.prec = 40
        tol = Decimal(10) ** -35
        for i in range(1, m + 1):
            t = Decimal(math.cos(math.pi * (i - 0.25) / (m + 0.5)))
            for _ in range(100):
                p, dp = _legendre_p(t, m)
                t -= p / dp
                if abs(p / dp) < tol:
                    break
            _, dp = _legendre_p(t, m)
            xs.append(float(t))
            ws.append(float(2 / ((1 - t * t) * dp * dp)))
    return tuple(reversed(xs)), tuple(reversed(ws))


def _softplus_inv(t: float, tau: float) -> float:
    """`v` with `t = tau softplus(v)`: `log(expm1(z))`, `z = t / tau`, or
    `z + log1p(-exp(-z))` past `z = 1` where `expm1` would overflow."""
    z = t / tau
    if z > 1.0:
        return z + math.log1p(-math.exp(-z))
    return math.log(math.expm1(z))


def _check_f12(op: str, n: int, T: float, U: float) -> tuple[float, float]:
    if op not in F12_OPERATORS:
        raise ValueError(f"op {op!r} is not one of {F12_OPERATORS}")
    _check_n(n)
    T, U = float(T), float(U)
    for name, v in (("T", T), ("U", U)):
        if not v >= 0.0 or math.isinf(v):
            raise ValueError(f"{name} = {v!r} is not a finite {name} >= 0")
    return T, U


def roots_weights_f12(op: str, n: int, T: float, U: float
                      ) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """The n-point Yukawa (`op = "yukawa"`) or Slater (`"slater"`) rule at
    `(T, U)`, fp64: nodes ascending, weights, `SUM w x^m = G_m(T, U)`
    (Yukawa) or `G_(m-1) - G_m` (Slater) for `m <= 2n - 1`. The device's
    `fj_rys_yukawa<n>` / `fj_rys_slater<n>` in the same operation order.
    Yukawa at `U = 0` IS `roots_weights(n, T)`; Slater at `U = 0` (`g = 0`)
    is outside its domain and every value is NaN."""
    T, U = _check_f12(op, n, T, U)
    if U == 0.0:
        if op == "yukawa":
            return roots_weights(n, T)
        return (math.nan,) * n, (math.nan,) * n
    slater = op == "slater"
    gx, gw = legendre_rule(F12_POINTS)
    interior = T > U
    top = 2.0 * math.sqrt(T * U) if interior else T + U
    c = top + F12_LAMBDA
    d2 = c * c - 4.0 * T * U
    s = math.sqrt(d2) if d2 > 0.0 else 0.0
    xlo = 2.0 * U / (c + s)
    xhi = 1.0 if c + s >= 2.0 * T else (c + s) / (2.0 * T)
    tau = 1.0 if T <= 1.0 else 1.0 / math.sqrt(T)
    vlo = _softplus_inv(math.sqrt(xlo), tau)
    vhi = _softplus_inv(math.sqrt(xhi), tau)
    hp = (vhi - vlo) / F12_PANELS
    sa = math.sqrt(T)
    sb = math.sqrt(U)
    dsc = xhi - xlo
    y = []
    mu = []
    for p in range(F12_PANELS):
        for j in range(F12_POINTS):
            v = vlo + hp * (float(p) + 0.5 * (1.0 + gx[j]))
            t = tau * ((v if v > 0.0 else 0.0) + math.log1p(math.exp(-abs(v))))
            dt = tau / (1.0 + math.exp(-v))
            x = t * t
            if interior:
                dd = (sa * x - sb) / t
                e = -(dd * dd)
            else:
                e = (1.0 - x) * (T - U / x)
            wt = 0.5 * hp * gw[j] * dt * math.exp(e)
            if slater:
                wt = wt * (1.0 - x) / x
            y.append((x - xlo) / dsc)
            mu.append(wt)
    a = [0.0] * n
    b = [0.0] * n
    norm_prev = 1.0
    for k in range(n):
        nrm, xn = 0.0, 0.0
        for j in range(len(y)):
            yj = y[j]
            p0, p1 = 0.0, 1.0
            for m in range(k):
                pn = (yj - a[m]) * p1 - b[m] * p0
                p0, p1 = p1, pn
            pp = mu[j] * p1 * p1
            nrm = nrm + pp
            xn = xn + pp * yj
        a[k] = xn / nrm
        b[k] = nrm if k == 0 else nrm / norm_prev
        norm_prev = nrm
    z = [0.0] * n
    for i in range(n):
        lo, hi = 0.0, 1.0
        for _ in range(BISECTIONS):
            mid = 0.5 * (lo + hi)
            if _sturm(a, b, n, mid) > i:
                hi = mid
            else:
                lo = mid
        z[i] = 0.5 * (lo + hi)
    scale = math.exp(U - top)
    w = [0.0] * n
    for i in range(n):
        p0, p1, h, sm = 0.0, 1.0, 1.0, 0.0
        for k in range(n):
            h = h * b[k]
            sm = sm + p1 * p1 / h
            pn = (z[i] - a[k]) * p1 - b[k] * p0
            p0, p1 = p1, pn
        w[i] = scale / sm
    return tuple(xlo + dsc * zi for zi in z), tuple(w)


def device_text_f12(*, prefix: str = "fj_rys", qualifier: str = "__device__"
                    ) -> str:
    """`{prefix}_yukawa<N>(T, U, x, w)` and `{prefix}_slater<N>(T, U, x, w)`,
    the F12 rules as `roots_weights_f12` computes them, over one
    `{prefix}_f12<N, SLATER>` and the Gauss-Legendre tables. Carried after
    `device_text(prefix=...)`, whose `{prefix}<N>` the Yukawa rule calls at
    `U == 0`."""
    gx, gw = legendre_rule(F12_POINTS)
    up = prefix.upper()
    mt = F12_PANELS * F12_POINTS
    f = prefix + "_f12"
    return (
        f"// The F12 Rys rules (felizjueves.rys.roots, #814): the N nodes and\n"
        f"// weights of (1/2) x^(-1/2) exp(-T x - U (1 - x) / x) dx (Yukawa)\n"
        f"// and the same times (1 - x) / x (Slater) on [0, 1]. The measure on\n"
        f"// {F12_PANELS} panels of {F12_POINTS}-point Gauss-Legendre in v, "
        f"t = sqrt(x) =\n"
        f"// tau softplus(v), over [x_lo, x_hi] where psi = -T x - U / x is\n"
        f"// within {F12_LAMBDA!r} of its peak; Stieltjes in "
        f"(x - x_lo) / (x_hi - x_lo),\n"
        f"// Sturm bisection ({BISECTIONS} halvings), Christoffel numbers.\n"
        + _table(f"{up}_F12_GX", gx) + _table(f"{up}_F12_GW", gw) +
        f"template <int N, bool SLATER>\n"
        f"{qualifier} __forceinline__ void {f}(double T, double U, "
        f"double (&x)[N], double (&w)[N]) {{\n"
        f"    static_assert(N >= 1 && N <= {N_MAX}, \"{f}: N in 1..{N_MAX}\");\n"
        f"    const bool interior = T > U;\n"
        f"    const double top = interior ? 2.0 * sqrt(T * U) : T + U;\n"
        f"    const double c = top + {F12_LAMBDA!r};\n"
        f"    const double d2 = c * c - 4.0 * T * U;\n"
        f"    const double s = (d2 > 0.0) ? sqrt(d2) : 0.0;\n"
        f"    const double xlo = 2.0 * U / (c + s);\n"
        f"    const double xhi = (c + s >= 2.0 * T) ? 1.0 : (c + s) / (2.0 * T);\n"
        f"    const double tau = (T <= 1.0) ? 1.0 : 1.0 / sqrt(T);\n"
        f"    const double zlo = sqrt(xlo) / tau;\n"
        f"    const double zhi = sqrt(xhi) / tau;\n"
        f"    const double vlo = (zlo > 1.0) ? zlo + log1p(-exp(-zlo)) : "
        f"log(expm1(zlo));\n"
        f"    const double vhi = (zhi > 1.0) ? zhi + log1p(-exp(-zhi)) : "
        f"log(expm1(zhi));\n"
        f"    const double hp = (vhi - vlo) / {F12_PANELS!r}.0;\n"
        f"    const double sa = sqrt(T);\n"
        f"    const double sb = sqrt(U);\n"
        f"    const double dsc = xhi - xlo;\n"
        f"    double y[{mt}];\n"
        f"    double mu[{mt}];\n"
        f"    for (int p = 0; p < {F12_PANELS}; ++p) {{\n"
        f"        for (int j = 0; j < {F12_POINTS}; ++j) {{\n"
        f"            const double v = vlo + hp * ((double)p + 0.5 * "
        f"(1.0 + {up}_F12_GX[j]));\n"
        f"            const double t = tau * ((v > 0.0 ? v : 0.0) + "
        f"log1p(exp(-fabs(v))));\n"
        f"            const double dt = tau / (1.0 + exp(-v));\n"
        f"            const double xx = t * t;\n"
        f"            double e;\n"
        f"            if (interior) {{\n"
        f"                const double dd = (sa * xx - sb) / t;\n"
        f"                e = -(dd * dd);\n"
        f"            }} else {{\n"
        f"                e = (1.0 - xx) * (T - U / xx);\n"
        f"            }}\n"
        f"            double wt = 0.5 * hp * {up}_F12_GW[j] * dt * exp(e);\n"
        f"            if (SLATER) {{\n"
        f"                wt = wt * (1.0 - xx) / xx;\n"
        f"            }}\n"
        f"            y[p * {F12_POINTS} + j] = (xx - xlo) / dsc;\n"
        f"            mu[p * {F12_POINTS} + j] = wt;\n"
        f"        }}\n"
        f"    }}\n"
        f"    double a[N];\n"
        f"    double b[N];\n"
        f"    double norm_prev = 1.0;\n"
        f"    for (int k = 0; k < N; ++k) {{\n"
        f"        double nrm = 0.0;\n"
        f"        double xn = 0.0;\n"
        f"        for (int j = 0; j < {mt}; ++j) {{\n"
        f"            const double yj = y[j];\n"
        f"            double p0 = 0.0;\n"
        f"            double p1 = 1.0;\n"
        f"            for (int m = 0; m < k; ++m) {{\n"
        f"                const double pn = (yj - a[m]) * p1 - b[m] * p0;\n"
        f"                p0 = p1;\n"
        f"                p1 = pn;\n"
        f"            }}\n"
        f"            const double pp = mu[j] * p1 * p1;\n"
        f"            nrm = nrm + pp;\n"
        f"            xn = xn + pp * yj;\n"
        f"        }}\n"
        f"        a[k] = xn / nrm;\n"
        f"        b[k] = (k == 0) ? nrm : nrm / norm_prev;\n"
        f"        norm_prev = nrm;\n"
        f"    }}\n"
        f"    double z[N];\n"
        f"    for (int i = 0; i < N; ++i) {{\n"
        f"        double lo = 0.0;\n"
        f"        double hi = 1.0;\n"
        f"        for (int it = 0; it < {BISECTIONS}; ++it) {{\n"
        f"            const double mid = 0.5 * (lo + hi);\n"
        f"            int cnt = 0;\n"
        f"            double d = a[0] - mid;\n"
        f"            if (d < 0.0) {{\n"
        f"                ++cnt;\n"
        f"            }}\n"
        f"            for (int k = 1; k < N; ++k) {{\n"
        f"                if (d == 0.0) {{\n"
        f"                    d = {TINY!r};\n"
        f"                }}\n"
        f"                d = (a[k] - mid) - b[k] / d;\n"
        f"                if (d < 0.0) {{\n"
        f"                    ++cnt;\n"
        f"                }}\n"
        f"            }}\n"
        f"            if (cnt > i) {{\n"
        f"                hi = mid;\n"
        f"            }} else {{\n"
        f"                lo = mid;\n"
        f"            }}\n"
        f"        }}\n"
        f"        z[i] = 0.5 * (lo + hi);\n"
        f"    }}\n"
        f"    const double scale = exp(U - top);\n"
        f"    for (int i = 0; i < N; ++i) {{\n"
        f"        double p0 = 0.0;\n"
        f"        double p1 = 1.0;\n"
        f"        double h = 1.0;\n"
        f"        double sm = 0.0;\n"
        f"        for (int k = 0; k < N; ++k) {{\n"
        f"            h = h * b[k];\n"
        f"            sm = sm + p1 * p1 / h;\n"
        f"            const double pn = (z[i] - a[k]) * p1 - b[k] * p0;\n"
        f"            p0 = p1;\n"
        f"            p1 = pn;\n"
        f"        }}\n"
        f"        w[i] = scale / sm;\n"
        f"        x[i] = xlo + dsc * z[i];\n"
        f"    }}\n"
        f"}}\n"
        f"template <int N>\n"
        f"{qualifier} __forceinline__ void {prefix}_yukawa(double T, double U, "
        f"double (&x)[N], double (&w)[N]) {{\n"
        f"    if (U == 0.0) {{\n"
        f"        {prefix}<N>(T, x, w);\n"
        f"        return;\n"
        f"    }}\n"
        f"    {f}<N, false>(T, U, x, w);\n"
        f"}}\n"
        f"template <int N>\n"
        f"{qualifier} __forceinline__ void {prefix}_slater(double T, double U, "
        f"double (&x)[N], double (&w)[N]) {{\n"
        f"    if (U == 0.0) {{\n"
        f"        for (int i = 0; i < N; ++i) {{\n"
        f"            x[i] = nan(\"\");\n"
        f"            w[i] = nan(\"\");\n"
        f"        }}\n"
        f"        return;\n"
        f"    }}\n"
        f"    {f}<N, true>(T, U, x, w);\n"
        f"}}\n"
    )
