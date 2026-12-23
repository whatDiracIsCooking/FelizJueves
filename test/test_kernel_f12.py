"""The F12 operators on the MMD engine (#815): `(P|Q)` and `(mn|P)` of the
Yukawa `exp(-g r12)/r12` and the Slater `exp(-g r12)`, interpreted, in
every d0 mode of `(mn|P)`.

THE FOUNDATION IS #816's: the fundamental `ir.Yukawa` (`G_m(T, U)`, its
fp64 routine `rys.yukawa`, held to the 40-digit `rys.yukawa_exact` in
test_yukawa.py), and the host, `eri.density_fit.metric` / `eri3` with
`reference.pq.operator_pq` injected -- the MMD route with the fundamental
swapped, its `G_m` from the 40-digit route -- which test_kernel_hgp_f12.py
holds to the Coulomb host at `g = 0`, a central difference in `g`
(Slater = -d/dg Yukawa) and the s-shell closed forms in erfc. This file
holds the MMD KERNELS to that host.

WHAT IS HELD, AND TO WHAT.

- THE KERNELS, interpreted with `rys.yukawa.moments` injected, against the
  host element by element, `|X - host| <= ULPS * eps * scale`, `scale` the
  host's absolute-value twin over the F12 tower twin (`tower`, the Coulomb
  suite's `pq_tower` on `|[0]^(m)|` of the operator), at two exponents, `g`
  and `2g` (`GS`, the HGP suite's pair): `ULPS` is the HGP suite's, 16 for
  Yukawa and 128 for Slater (the fp64 `G_(m-1) - G_m` of the
  boundary-value branch near `U = 3` loses a digit, test_yukawa.py). Every
  metric class at `lP + lQ <= 4` and every `(mn|P)` class at L <= 4; the
  low-stack forms at two classes each.
- YUKAWA AT g = 0 is the Coulomb kernel, interpreted, at the Coulomb bar
  (`fj_yukawa` at `U = 0` is `F_m`: round-off, not bitwise).
- THE PACKED AND SPHERICAL MODES (`peri3_`, `speri3_`, `ssperi3_`) against
  the square kernel's tensor contracted on the host by `aux_harmonics`.

No card: these are interpreted (no card has run an F12 unit).
"""

from __future__ import annotations

from functools import cache

import numpy as np
import pytest
import test_kernel_eri3 as te
import test_kernel_metric as tm
from eri3_driver import zeroed
from tiers import by_l

from felizjueves.ao.shell import Basis, Shell, cartesians
from felizjueves.eri.density_fit.eri3 import (
    class_block,
    eri3_block_and_scale,
    eri3_classes,
    packed_cells,
    packed_columns,
    place_staged,
    spherical_offsets,
)
from felizjueves.eri.density_fit.eri3_drive import (
    eri3_tensor_kernel,
    launch_packed,
)
from felizjueves.eri.density_fit.kernel_eri3 import (
    aux_harmonics,
    build_eri3_kernel,
    eri3_spec,
)
from felizjueves.eri.density_fit.kernel_metric import (
    build_metric_kernel,
    metric_spec,
)
from felizjueves.eri.density_fit.metric import (
    class_block as metric_class_block,
)
from felizjueves.eri.density_fit.metric import (
    metric_block_and_scale,
    metric_classes,
)
from felizjueves.eri.density_fit.metric import (
    place_staged as metric_place,
)
from felizjueves.eri.density_fit.metric_drive import metric_matrix_kernel
from felizjueves.ir import Yukawa, walk
from felizjueves.mmd.recurrence import G_PARAM
from felizjueves.reference.boys import boys
from felizjueves.reference.pq import operator_fundamental, operator_pq
from felizjueves.rys.yukawa import moments
from felizjueves.spec import F12_OPERATORS, Operator

EPS = 2.0 ** -52
ULPS = {Operator.YUKAWA: 16, Operator.SLATER: 128}  # the HGP suite's bars
TOL_ULPS = te.TOL_ULPS  # 16, the Coulomb bar (Yukawa at g = 0)
OPERATORS = F12_OPERATORS
GS = (0.9, 1.8)  # g and 2g, the HGP suite's pair
METRIC_CLASSES = [(p, q) for p in range(3) for q in range(p, 5 - p)
                  if p + q <= 4]
ERI3_CLASSES = te.CLASSES  # the 22 at L <= 4


def _mid(c):
    return f"{'spdfg'[c[0]]}|{'spdfg'[c[1]]}"


def _mparam(c):
    p = by_l(c, sum(c), id=_mid(c))
    if max(c) <= 1:
        return p
    return pytest.param(*p.values, id=p.id, marks=(*p.marks, pytest.mark.slow))


def _eparam(c):
    return te._param(c)


def tower(operator: Operator, g: float):
    """`test_kernel_metric.pq_tower` on the F12 fundamentals: the |.| twin
    of the tower, every term added as its absolute value, the scale the
    bar is stated in."""
    def scale(p, q, R, theta):
        X = tuple(abs(x) for x in R)

        @cache
        def t(r, m):
            if any(x < 0 for x in r):
                return 0.0
            if r == (0, 0, 0):
                return abs(operator_fundamental(m, R, theta,
                                                operator=str(operator), g=g))
            d = next(k for k in range(3) if r[k] > 0)
            r1 = list(r)
            r1[d] -= 1
            r2 = list(r1)
            r2[d] -= 1
            return r1[d] * t(tuple(r2), m + 1) + X[d] * t(tuple(r1), m + 1)

        return t((p[0] + q[0], p[1] + q[1], p[2] + q[2]), 0)

    return scale


# --- the metric kernels -----------------------------------------------------


def _metric_host(aux, ran, operator, g):
    n = aux.n_ao
    want = [[0.0] * n for _ in range(n)]
    scale = [[0.0] * n for _ in range(n)]
    owned = [[0.0] * n for _ in range(n)]
    sh = aux.shells
    for c in metric_classes(aux):
        if (c.lP, c.lQ) not in ran:
            continue
        f, t = operator_pq(str(operator), g), tower(operator, g)
        for k in range(c.n_pair):
            blk = metric_class_block(c, k, pq=f)
            metric_place(c, k, blk, want)
            p, q = c.pairs[k]
            metric_place(c, k, metric_block_and_scale(sh[p], sh[q], pq=t)[1],
                         scale)
            metric_place(c, k, [[1.0] * len(r) for r in blk], owned)
    return np.array(want), np.abs(np.array(scale)), np.array(owned) == 1.0


def _check(got, want, scale, owned, label, ulps=TOL_ULPS):
    err = np.abs(got - want)
    pos = owned & (scale > 0)
    worst = float(np.max(err[pos] / (EPS * scale[pos]))) if pos.any() else 0.0
    print(f"\n{label}: max |kernel - host| = {err.max():.2e}, worst "
          f"{worst:.2f} eps scale")
    assert np.all(err[owned] <= ulps * EPS * scale[owned]), label
    assert np.all(got[~owned] == 0.0)


@pytest.mark.parametrize("g", GS)
@pytest.mark.parametrize("operator", OPERATORS)
@pytest.mark.parametrize("cls", [_mparam(c) for c in METRIC_CLASSES])
def test_the_metric_kernel_is_the_host(cls, operator, g):
    run = metric_matrix_kernel(tm.SYNTHETIC, boys=boys, classes={cls},
                               threads=5, operator=operator, g=g, yukawa=moments)
    assert run.ran == (cls,)
    want, scale, owned = _metric_host(tm.SYNTHETIC, {cls}, operator, g)
    assert owned.any()
    _check(run.M, want, scale, owned, f"({_mid(cls)}) {operator} g={g}",
           ULPS[operator])
    assert np.array_equal(run.M, run.M.T)


@pytest.mark.parametrize("operator", OPERATORS)
@pytest.mark.parametrize("cls", [_mparam((0, 1)), _mparam((1, 2))])
def test_the_low_stack_metric_is_the_host(cls, operator):
    from felizjueves.eri.density_fit import metric_drive as md
    g = GS[1]
    got = None
    for c in metric_classes(tm.SYNTHETIC):
        if (c.lP, c.lQ) == cls:
            got = md.launch_class(c, np.zeros((tm.SYNTHETIC.n_ao,) * 2),
                                  boys=boys, threads=5, lowstack=True,
                                  operator=operator, g=g, yukawa=moments)
    want, scale, owned = _metric_host(tm.SYNTHETIC, {cls}, operator, g)
    _check(got, want, scale, owned, f"low-stack ({_mid(cls)}) {operator}",
           ULPS[operator])


@pytest.mark.parametrize("cls", [_mparam(c) for c in METRIC_CLASSES])
def test_the_yukawa_metric_at_g_zero_is_the_coulomb_kernel(cls):
    y = metric_matrix_kernel(tm.SYNTHETIC, boys=boys, classes={cls},
                             threads=5, operator=Operator.YUKAWA, g=0.0,
                             yukawa=moments).M
    c = metric_matrix_kernel(tm.SYNTHETIC, boys=boys, classes={cls},
                             threads=5).M
    _, scale, owned = tm._host(tm.SYNTHETIC, {cls})
    _check(y, c, scale, owned, f"({_mid(cls)}) yukawa(0) vs coulomb")


# --- the (mn|P) kernels -----------------------------------------------------


def _eri3_host(basis, aux, ran, operator, g):
    n, naux = basis.n_ao, aux.n_ao
    z = [[[0.0] * naux for _ in range(n)] for _ in range(n)]
    want, scale, owned = (np.array(z).tolist() for _ in range(3))
    for c in eri3_classes(basis, aux):
        if (c.la, c.lb, c.lP) not in ran:
            continue
        f, t = operator_pq(str(operator), g), tower(operator, g)
        for k in range(len(c.cells)):
            blk = class_block(c, k, pq=f)
            place_staged(c, k, blk, want)
            a, b, p = c.cells[k]
            place_staged(c, k, eri3_block_and_scale(
                basis.shells[a], basis.shells[b], aux.shells[p], pq=t)[1],
                scale)
            place_staged(c, k, [[[1.0] * len(r) for r in pl] for pl in blk],
                         owned)
    return np.array(want), np.abs(np.array(scale)), np.array(owned) == 1.0


@pytest.mark.parametrize("g", GS)
@pytest.mark.parametrize("operator", OPERATORS)
@pytest.mark.parametrize("cls", [_eparam(c) for c in ERI3_CLASSES])
def test_the_eri3_kernel_is_the_host(cls, operator, g):
    run = eri3_tensor_kernel(te.SYNTHETIC, te.SYNTHETIC_AUX, boys=boys,
                             classes={cls}, threads=5, operator=operator,
                             g=g, yukawa=moments)
    assert run.ran == (cls,)
    want, scale, owned = _eri3_host(te.SYNTHETIC, te.SYNTHETIC_AUX, {cls},
                                    operator, g)
    assert owned.any()
    _check(run.T, want, scale, owned, f"({te._id(cls)}) {operator} g={g}",
           ULPS[operator])
    assert np.array_equal(run.T, run.T.transpose(1, 0, 2))


@pytest.mark.parametrize("operator", OPERATORS)
@pytest.mark.parametrize("cls", [_eparam((0, 1, 1)), _eparam((1, 1, 2))])
def test_the_low_stack_eri3_is_the_host(cls, operator):
    from felizjueves.eri.density_fit import eri3_drive as ed
    g = GS[0]
    n, naux = te.SYNTHETIC.n_ao, te.SYNTHETIC_AUX.n_ao
    for c in eri3_classes(te.SYNTHETIC, te.SYNTHETIC_AUX):
        if (c.la, c.lb, c.lP) == cls:
            got = ed.launch_class(c, np.zeros((n, n, naux)), boys=boys,
                                  threads=5, lowstack=True,
                                  operator=operator, g=g, yukawa=moments)
    want, scale, owned = _eri3_host(te.SYNTHETIC, te.SYNTHETIC_AUX, {cls},
                                    operator, g)
    _check(got, want, scale, owned, f"low-stack ({te._id(cls)}) {operator}",
           ULPS[operator])


@pytest.mark.parametrize("cls", [_eparam(c) for c in ERI3_CLASSES])
def test_the_yukawa_eri3_at_g_zero_is_the_coulomb_kernel(cls):
    y = eri3_tensor_kernel(te.SYNTHETIC, te.SYNTHETIC_AUX, boys=boys,
                           classes={cls}, threads=5, operator=Operator.YUKAWA,
                           g=0.0, yukawa=moments).T
    c = eri3_tensor_kernel(te.SYNTHETIC, te.SYNTHETIC_AUX, boys=boys,
                           classes={cls}, threads=5).T
    _, scale, owned = te._host(te.SYNTHETIC, te.SYNTHETIC_AUX, {cls})
    _check(y, c, scale, owned, f"({te._id(cls)}) yukawa(0) vs coulomb")


# --- the packed and spherical modes, against the square kernel ---------------

A, B, C = te.A, te.B, te.C
MODES = {"packed": {}, "spherical_aux": {"spherical_aux": True},
         "spherical": {"spherical_aux": True, "spherical_bra": True}}
MODE_CLASSES = [(a, a, p) for a in range(4) for p in range(7)
                if 2 * a + p <= 6]


def _modeparam(c):
    p = by_l(c, sum(c), id=te._id(c) if max(c) <= 4 else str(c))
    if max(c) <= 1 and sum(c) <= 2:
        return p
    return pytest.param(*p.values, id=p.id, marks=(*p.marks, pytest.mark.slow))


@cache
def _bases(la: int, lP: int) -> tuple[Basis, Basis]:
    ao = Basis((Shell(la, A, (0.8,), (1.0,)),
                Shell(la, B, (1.1, 0.35), (0.6, 0.5))))
    aux = Basis((Shell(lP, C, (0.7, 0.3), (0.8, 0.4)),
                 Shell(lP, A, (1.2,), (1.0,))))
    return ao, aux


@pytest.mark.parametrize("mode", list(MODES))
@pytest.mark.parametrize("operator", OPERATORS)
@pytest.mark.parametrize("am", [_modeparam(c) for c in MODE_CLASSES])
def test_the_packed_and_spherical_modes_are_the_square_contracted(
        am, operator, mode):
    """Every cell's block of the packed (`peri3_`), spherical-aux
    (`speri3_`) and fully spherical (`ssperi3_`) kernel against the square
    kernel's tensor contracted on the host by `aux_harmonics` (the identity
    on the Cartesian sides), within `TOL_ULPS (nq + nA + nB)` eps of the
    contracted |.| of the square block, every slot the class owns written
    and no other."""
    la, _, lP = am
    g = GS[1]
    ao, aux = _bases(la, lP)
    (cls,) = eri3_classes(ao, aux)
    square = eri3_tensor_kernel(ao, aux, boys=boys, threads=5,
                                operator=operator, g=g,
                                yukawa=moments).T
    kw = MODES[mode]
    sa, sb = kw.get("spherical_aux", False), kw.get("spherical_bra", False)
    cols, n_col = packed_columns([cls], spherical_bra=sb)
    offs, n_aux = (spherical_offsets(aux) if sa
                   else (tuple(aux.offsets), aux.n_ao))
    cells = packed_cells(cls, cols, n_aux, offs)
    got = launch_packed(cls, cells, zeroed(cls, cells, n_col, n_aux,
                                           spherical_aux=sa,
                                           spherical_bra=sb),
                        boys=boys, threads=5, operator=operator, g=g,
                        yukawa=moments, **kw).reshape(-1)

    def cmat(l, sph):  # noqa: E741
        return (np.array(aux_harmonics(l)) if sph
                else np.eye(len(cartesians(l))))

    ca, cp = cmat(la, sb), cmat(lP, sa)
    nA, nq = len(cartesians(la)), len(cartesians(lP))
    tol = TOL_ULPS * (nq + 2 * nA) * EPS
    stored = np.zeros(got.shape, dtype=bool)
    for a_sh, b_sh, p_sh in cls.cells:
        oa, ob, op = ao.offsets[a_sh], ao.offsets[b_sh], aux.offsets[p_sh]
        blk = square[oa:oa + nA, ob:ob + nA, op:op + nq]
        want = np.einsum("ia,jb,mq,abq->ijm", ca, ca, cp, blk)
        bound = np.einsum("ia,jb,mq,abq->ijm", np.abs(ca), np.abs(ca),
                          np.abs(cp), np.abs(blk))
        sA, sP = ca.shape[0], cp.shape[0]
        at = (cols[(a_sh, b_sh)] * n_aux + offs[p_sh]
              + n_aux * np.arange(sA * sA).reshape(sA, sA)[:, :, None]
              + np.arange(sP))
        err = np.abs(got[at] - want)
        assert np.all(err <= tol * np.max(bound) + 0.0), (am, mode)
        stored[at] = True
    assert not np.isnan(got[stored]).any()
    assert np.isnan(got[~stored]).all()


# --- the kernels' shape ---------------------------------------------------------


@pytest.mark.parametrize("operator", OPERATORS)
def test_an_f12_kernel_is_the_coulomb_one_plus_g(operator):
    for build, spec, coul in (
            (build_metric_kernel, metric_spec(1, 2, operator), (1, 2)),
            (build_eri3_kernel, eri3_spec(1, 1, 2, operator), (1, 1, 2))):
        k, c = build(spec), build(coul)
        assert k.name == c.name + "_" + str(operator)
        assert [p.name for p in k.params] == [*(p.name for p in c.params),
                                              G_PARAM]
        (fill,) = [s for s in walk(k.body) if isinstance(s, Yukawa)]
        assert fill.slater == (operator is Operator.SLATER)
        assert fill.top == sum(coul)
        assert not any(isinstance(s, Yukawa) for s in walk(c.body))


@pytest.mark.parametrize("kw", [{"packed": True, "spherical_aux": True,
                                 "rolled": True},
                                {"packed": True, "spherical_aux": True,
                                 "mixed": True}])
def test_the_rolled_and_mixed_forms_are_coulombs(kw):
    with pytest.raises(ValueError, match="F12"):
        build_eri3_kernel(eri3_spec(1, 1, 1, Operator.YUKAWA), **kw)
