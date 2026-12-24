"""The F12 Rys rules (#814): a quadrature route to the 40-digit `G_m(T, U)`
and the exact rule built on it, and the fp64 Yukawa and Slater Rys rules
with their device text.

- THE GROUND TRUTH. `rys.exact.g_exact` (decimal tanh-sinh): `U = 0` is
  `boys_exact`; the `erfc` closed forms of `G_0` and `G_(-1)` (float64, so
  to ~1e-14); its own step halved (level 6 against 7) to 60 digits; and
  `-dG_m/dU = G_(m-1) - G_m`, the Slater identity, by a central difference
  at 50 digits.
- A SECOND ROUTE. `g_exact` against `rys.yukawa_exact` (#816's closed
  forms and recurrence), `m` in -1..16, to 35 digits.
- THE RULE. `rys.roots.roots_weights_f12` against
  `rys.exact.roots_weights_exact_f12` (moments from `g_exact`, Chebyshev,
  Newton): every `N` in 1..5, both operators. Nodes within `NODE_TOL`
  relative, weights within `WEIGHT_TOL kappa` (measured worst 3.4e-15 and
  1.1e-14 kappa on the slow grid); `SUM w x^m` reproduces the moments for
  `m <= 2N - 1`. The fast grid is a corner-and-middle subset, the slow one
  `T` 0..1e6 (densely across the Coulomb `T_SWITCH`, which the F12 rule
  does not have) crossed with `U` 1e-6..300.
- `U = 0`: Yukawa IS the Coulomb rule (bitwise), Slater is NaN.
- THE DEVICE TEXT, compiled as host C++ (g++, `-ffp-contract=off`): bitwise
  the host rule, as test_rys_roots.py's for `fj_rys<N>`.
- `ir.RysF12`: its checks, the writers' spelling, `emit/gpu.py`'s refusal.
"""

from __future__ import annotations

import decimal
import math
import shutil
import subprocess
from decimal import Decimal

import pytest

from felizjueves.emit import cuda, gpu, hip
from felizjueves.emit._c import EmitError
from felizjueves.eri.density_fit.kernel_rmetric import (
    build_rmetric_kernel,
    rmetric_spec,
)
from felizjueves.ir import Decl, Kernel, Lit, Param, RysF12, Scalar, Space, Var
from felizjueves.performance.device import by_name
from felizjueves.rys import roots as R
from felizjueves.rys.exact import (
    boys_exact,
    g_exact,
    roots_weights_exact_f12,
)
from felizjueves.rys.yukawa_exact import yukawa_exact
from felizjueves.spec import Operator

NODE_TOL = 1e-14
WEIGHT_TOL = 3e-14  # x kappa
NS = range(1, R.N_MAX + 1)
OPS = R.F12_OPERATORS

# the fast grid: corners and a middle, paired (each pair is ten 40-digit rules)
FAST_TU = ((0.0, 1e-6), (1.0, 1.0), (30.0, 0.1), (300.0, 10.0), (1e6, 300.0))
FAST_U = (1e-6, 0.1, 1.0, 10.0, 300.0)
SLOW_T = (0.0, 1e-300, 1e-10, 1e-3, 0.1, 1.0, 5.0, 30.0, 79.0, 80.0, 81.0,
          300.0, 1e3, 1e4, 1e5, 1e6)
SLOW_U = (1e-6, 1e-5, 1e-4, 1e-2, 0.1, 0.5, 1.0, 3.0, 10.0, 30.0, 100.0,
          300.0)


def _kappa(T: float, U: float) -> float:
    top = 2.0 * math.sqrt(T * U) if T > U else T + U
    return 1.0 + U + top


def _erfcx(z: float) -> float:
    return math.exp(z * z) * math.erfc(z)


# --- the ground truth -----------------------------------------------------------


def test_g_at_u_zero_is_the_boys_function() -> None:
    with decimal.localcontext() as ctx:
        ctx.prec = 40
        for T in (0.0, 1e-3, 7.0, 80.0, 500.0, 1e6):
            g = g_exact(0, 12, T, 0.0)
            f = boys_exact(12, Decimal(T))
            for a, b in zip(g, f, strict=True):
                assert abs(a - b) <= Decimal(10) ** -38 * b, T


@pytest.mark.parametrize("T,U", [(0.001, 1e-6), (0.7, 0.3), (5.0, 5.0),
                                 (30.0, 1e-6), (30.0, 2.0), (3.0, 300.0)])
def test_g0_and_gm1_are_the_erfc_closed_forms(T, U) -> None:
    """`G_0 = sqrt(pi) / (4 sqrt T) e^-T (erfcx(b - a) - erfcx(b + a))` and
    `G_-1 = sqrt(pi) / (4 sqrt U) e^-T (erfcx(a + b) + erfcx(b - a))`, `a =
    sqrt T`, `b = sqrt U`: `INT exp(-a^2 t^2 - b^2 / t^2) dt` in closed form
    (its two `erf(a t +- b / t)` antiderivatives), in float64."""
    with decimal.localcontext() as ctx:
        ctx.prec = 40
        gm1, g0 = (float(v) for v in g_exact(-1, 0, T, U))
    a, b = math.sqrt(T), math.sqrt(U)
    c0 = (math.sqrt(math.pi) / (4 * a) * math.exp(-T)
          * (_erfcx(b - a) - _erfcx(b + a)))
    cm1 = (math.sqrt(math.pi) / (4 * b) * math.exp(-T)
           * (_erfcx(a + b) + _erfcx(b - a)))
    # float64's own bound: `exp(z^2)` carries `z^2`'s rounding, and G_0's
    # form is a difference of two erfcx (measured worst 1.6e-16 of this)
    k = 1.0 + (a + b) ** 2
    cancel = (_erfcx(b - a) + _erfcx(b + a)) / (_erfcx(b - a) - _erfcx(b + a))
    assert abs(cm1 - gm1) <= 1e-15 * k * gm1
    assert abs(c0 - g0) <= 1e-15 * k * cancel * g0


@pytest.mark.parametrize("T,U", [(0.0, 1e-6), (30.0, 1e-6), (1e6, 0.1),
                                 (1e6, 300.0), (0.0, 300.0)])
def test_the_quadrature_has_converged(T, U) -> None:
    from felizjueves.rys import exact as X

    with decimal.localcontext() as ctx:
        ctx.prec = 60
        a = g_exact(-1, 9, T, U)
        old = X._TS_LEVEL
        try:
            X._TS_LEVEL = old + 1
            b = g_exact(-1, 9, T, U)
        finally:
            X._TS_LEVEL = old
        for x, y in zip(a, b, strict=True):
            assert abs(x - y) <= Decimal(10) ** -58 * y, (T, U)


def test_the_slater_moment_is_minus_dg_du() -> None:
    """`-dG_m/dU = G_(m-1) - G_m`, by a central difference at 50 digits:
    the identity the Slater fundamental is built on."""
    with decimal.localcontext() as ctx:
        ctx.prec = 50
        for T, U in ((0.4, 0.9), (30.0, 2.0), (2.0, 40.0)):
            h = Decimal("1e-20")
            Ud = Decimal(U)
            up = g_exact(0, 4, T, Ud + h)
            dn = g_exact(0, 4, T, Ud - h)
            mid = g_exact(-1, 4, T, Ud)
            for m in range(5):
                d = -(up[m] - dn[m]) / (2 * h)
                want = mid[m] - mid[m + 1]
                assert abs(d - want) <= Decimal(10) ** -30 * want, (T, U, m)


# --- the second route ------------------------------------------------------------


@pytest.mark.parametrize("T", [0.0, 1e-3, 1.0, 30.0, 300.0, 1e4, 1e6])
def test_the_quadrature_route_is_the_closed_form_route(T) -> None:
    """`g_exact` (tanh-sinh in `decimal`) against `rys.yukawa_exact` (#816:
    the `erfcx` closed forms and the upward recurrence, its precision
    doubled until it settles): two 40-digit routes sharing nothing but the
    definition, `m` in -1..16, to 35 digits."""
    with decimal.localcontext() as ctx:
        ctx.prec = 40
        for U in (1e-8, 1e-6, 1e-3, 0.1, 1.0, 10.0, 300.0):
            a = g_exact(-1, 16, T, U)
            b = yukawa_exact(16, T, U)
            for m, (x, y) in enumerate(zip(a, b, strict=True), -1):
                assert abs(x - y) <= Decimal(10) ** -35 * y, (T, U, m)


# --- the fp64 rule --------------------------------------------------------------


def _measure(pairs) -> tuple[float, float, float]:
    wx = ww = wm = 0.0
    for T, U in pairs:
        with decimal.localcontext() as ctx:
            ctx.prec = 40
            g = [float(v) for v in g_exact(-1, 2 * R.N_MAX - 1, T, U)]
        k = _kappa(T, U)
        for op in OPS:
            mom = ([g[m] - g[m + 1] for m in range(2 * R.N_MAX)]
                   if op == "slater" else g[1:])
            for n in NS:
                xe, we = roots_weights_exact_f12(op, n, T, U)
                x, w = R.roots_weights_f12(op, n, T, U)
                if min(w) < 1e-290:  # under fp64's normal range
                    continue
                assert list(x) == sorted(x)
                wx = max(wx, max(abs(a - float(b)) / float(b)
                                 for a, b in zip(x, xe, strict=True)))
                ww = max(ww, max(abs(a - float(b)) / float(b)
                                 for a, b in zip(w, we, strict=True)) / k)
                for m in range(2 * n):
                    got = sum(wi * xi ** m for xi, wi in zip(x, w,
                                                            strict=True))
                    wm = max(wm, abs(got - mom[m]) / mom[m] / k)
    return wx, ww, wm


def test_the_rule_meets_the_40_digit_route() -> None:
    wx, ww, wm = _measure(FAST_TU)
    print(f"\nF12 rule (fast grid): nodes {wx:.2e}, weights {ww:.2e} kappa, "
          f"moments {wm:.2e} kappa")
    assert wx <= NODE_TOL and ww <= WEIGHT_TOL and wm <= WEIGHT_TOL


@pytest.mark.slow  # 192 (T, U) pairs of 40-digit moments
def test_the_rule_meets_the_40_digit_route_densely() -> None:
    wx, ww, wm = _measure([(T, U) for T in SLOW_T for U in SLOW_U])
    print(f"\nF12 rule (slow grid): nodes {wx:.2e}, weights {ww:.2e} kappa, "
          f"moments {wm:.2e} kappa")
    assert wx <= NODE_TOL and ww <= WEIGHT_TOL and wm <= WEIGHT_TOL


@pytest.mark.parametrize("n", NS)
def test_yukawa_at_u_zero_is_the_coulomb_rule_and_slater_is_nan(n) -> None:
    for T in (0.0, 0.5, 79.0, 80.0, 1e4):
        assert R.roots_weights_f12("yukawa", n, T, 0.0) == R.roots_weights(n, T)
        x, w = R.roots_weights_f12("slater", n, T, 0.0)
        assert all(math.isnan(v) for v in (*x, *w))


def test_refusals() -> None:
    for bad in (0, R.N_MAX + 1):
        with pytest.raises(ValueError):
            R.roots_weights_f12("yukawa", bad, 1.0, 1.0)
    for T, U in ((-1.0, 1.0), (1.0, -1.0), (math.inf, 1.0), (1.0, math.nan)):
        with pytest.raises(ValueError):
            R.roots_weights_f12("slater", 2, T, U)
    with pytest.raises(ValueError, match="not one of"):
        R.roots_weights_f12("coulomb", 2, 1.0, 1.0)
    with pytest.raises(ValueError):
        roots_weights_exact_f12("coulomb", 2, 1.0, 1.0)


def test_the_legendre_rule_integrates_its_polynomials() -> None:
    x, w = R.legendre_rule(R.F12_POINTS)
    assert list(x) == sorted(x) and len(x) == R.F12_POINTS
    for k in range(2 * R.F12_POINTS):
        got = math.fsum(wi * xi ** k for xi, wi in zip(x, w, strict=True))
        assert abs(got - (2.0 / (k + 1) if k % 2 == 0 else 0.0)) < 1e-15


# --- the device text ------------------------------------------------------------

_HARNESS = """\
#include <cmath>
#include <cstdio>
using std::exp;
using std::expm1;
using std::fabs;
using std::log;
using std::log1p;
using std::nan;
using std::sqrt;
#define __device__
#define __forceinline__ inline
#define __constant__ static const
{text}
template <int N> void run(int op, double T, double U) {{
    double x[N], w[N];
    if (op) {{
        fj_rys_slater<N>(T, U, x, w);
    }} else {{
        fj_rys_yukawa<N>(T, U, x, w);
    }}
    for (int i = 0; i < N; ++i) printf("%a %a\\n", x[i], w[i]);
}}
int main() {{
    int n, op;
    double T, U;
    while (scanf("%d %d %lf %lf", &n, &op, &T, &U) == 4) {{
        switch (n) {{
        case 1: run<1>(op, T, U); break;
        case 2: run<2>(op, T, U); break;
        case 3: run<3>(op, T, U); break;
        case 4: run<4>(op, T, U); break;
        case 5: run<5>(op, T, U); break;
        }}
    }}
}}
"""


@pytest.mark.skipif(shutil.which("g++") is None, reason="no g++")
def test_the_device_text_is_the_host_rule_bitwise(tmp_path) -> None:
    assert R.N_MAX == 5  # the harness's switch
    src = tmp_path / "f12.cpp"
    src.write_text(_HARNESS.format(
        text=R.device_text() + R.device_text_f12()))
    exe = tmp_path / "f12"
    subprocess.run(["g++", "-O2", "-std=c++17", "-Wall", "-Wextra", "-Werror",
                    "-ffp-contract=off", "-o", str(exe), str(src)],
                   check=True, capture_output=True)
    cases = [(n, op, T, U) for n in NS for op in (0, 1)
             for T in (*SLOW_T, 2.5e5) for U in (0.0, *FAST_U, 1e-8)]
    out = subprocess.run([str(exe)], input="".join(
        f"{n} {op} {T!r} {U!r}\n" for n, op, T, U in cases),
        capture_output=True, text=True, check=True).stdout.split()
    got = iter(float.fromhex(v) for v in out)

    def same(a: float, b: float) -> bool:
        return a == b or (math.isnan(a) and math.isnan(b))

    for n, op, T, U in cases:
        x, w = R.roots_weights_f12(OPS[op], n, T, U)
        for i in range(n):
            gx, gw = next(got), next(got)
            assert same(gx, x[i]) and same(gw, w[i]), (n, op, T, U, i)


# --- ir.RysF12 -------------------------------------------------------------------


def _kernel(extent=3, op="yukawa", u_type=Scalar.F64) -> Kernel:
    return Kernel("k", (Param("T", Scalar.F64), Param("U", u_type)), (
        Decl("x", Scalar.F64, (Lit(extent),), Space.LOCAL),
        Decl("w", Scalar.F64, (Lit(3),), Space.LOCAL),
        RysF12("x", "w", 3, Var("T"), Var("U"), op),
    ))


def test_ir_rys_f12_checks_its_arrays_and_operator() -> None:
    _kernel()
    with pytest.raises(ValueError, match="extent 3"):
        _kernel(extent=4)
    with pytest.raises(ValueError, match="op"):
        RysF12("x", "w", 3, Var("T"), Var("U"), "coulomb")
    with pytest.raises(ValueError):
        RysF12("x", "x", 3, Var("T"), Var("U"), "slater")
    with pytest.raises(ValueError):
        RysF12("x", "w", 0, Var("T"), Var("U"), "slater")


def test_the_writers_spell_the_rule_and_gpu_refuses_it() -> None:
    for op, word in ((Operator.YUKAWA, "yukawa"), (Operator.SLATER, "slater")):
        k = build_rmetric_kernel(rmetric_spec(1, 2, op))
        for mod, arch in ((cuda, "sm_86"), (hip, "gfx1200")):
            text = mod.emit(k, by_name(arch))
            assert f"fj_rys_{word}<2>(T, U, rys_x, rys_w);" in text
            assert "__forceinline__ void fj_rys(double T" in text
            assert "__forceinline__ void fj_rys_f12(double T, double U" in text
            assert "fj_boys" not in text
        with pytest.raises(EmitError, match="Rys"):
            gpu.emit(k, by_name("sm_86"))
