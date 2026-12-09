"""`kernel_dneri3`: the three-center DF third- and fourth-derivative
kernels, interpreted.

THE WITNESS is `hessian.host_dneri3.eri3_derivative` (held to central
finite differences of the independent d2 host, and its d4 to those of its
own d3, test/test_hessian_host_dneri3.py), which takes ANOTHER ROUTE on
every centre: it differentiates each 3-D Cartesian as a list of moved
Cartesians, the aux one included, where the kernel operates per axis by a
coefficient recurrence on the AO pair and shifts the Hermite tower for the
aux centre. Per class, one launch over every staged cell into a zeroed `T`,
against the host over the same cells; then translational invariance in
every slot and full permutation symmetry, which nothing in the kernel
assumes; the warp's width, which moves only the rounding (#632); and `T`
added to, not overwritten.

ROUND-OFF, NOT BITWISE: `|T_kernel - T_host| <= TOL max(twin)`, `TOL =
16 eps`, `twin` the host's `absolute=True` sum, as test_kernel_d2eri3.py.
Measured <= 0.14 eps of the twin at d3 and <= 0.29 eps at d4 (worst
`d4eri3_000`) over every class below (2026-11-30). `Gam` is a random
tensor, not symmetric in `(m, n)`.

SCOPE: test_kernel_geri3.py's basis (every l to g, swapped cells, diagonal
and off-diagonal la == lb pairs, contracted shells). `L` for the tier cut
is `la + lb + lP + n`, the Hermite order the derivative reaches; at most
`FAST_L_MAX` is fast. Interpreted: every class with `la + lb + lP <= 3`
at d3 and `<= 2` at d4 (the interpreter costs seconds to a minute a class
there, the host as much again), and `d3eri3_040`, the cheapest class the
g ladder added (FJ#789: 13 s interpreted); above that the kernel is the
same rolled text with larger loop bounds, compiled
(test/test_emit_dneri3.py) but not interpreted.

THE SPANNING WINDOWS (`span=True`, the default from `dneri3_span`): the
per-item form BITWISE, forced at low classes over contracted shells, with
windows that straddle record pairs and bra records (kernel_d2eri3's #1346
check, the order raised). THE TWO-CENTRE FORM (`two_centre=True`): against
the host at the bar above, with the same invariance and symmetry checks.
"""

from __future__ import annotations

import numpy as np
import pytest
from df_grad_launch import run_dneri3
from test_kernel_d2_df_ladder import _contracted_bases
from test_kernel_geri3 import AUX, BASIS, CLASSES, NUCLEI, _cells, _gam, _id
from tiers import by_l

from felizjueves.hessian import host_dneri3
from felizjueves.hessian.kernel_dneri3 import (
    COMP_TABLE,
    OPS_TABLE,
    SIGN_TABLE,
    SPAN_SHARED_BYTES,
    WP_TABLE,
    WQ_TABLE,
    XIDX_TABLE,
    XPTR_TABLE,
    ZEROED_T,
    bra_components,
    build_dneri3_kernel,
    components,
    dneri3_name,
    dneri3_plan,
    dneri3_span,
    dneri3_spec,
    expansion,
    launch_shape,
    span_bra_slots,
)
from felizjueves.hessian.kernel_h1e import ATOMIC_REASON
from felizjueves.ir import (
    AtomicAdd,
    Decl,
    Intent,
    Note,
    Raw,
    Space,
    WarpReduce,
    walk,
)
from felizjueves.reference.boys import boys
from felizjueves.reference.pq import pq
from felizjueves.spec import Engine, Operator, Spec, Target

EPS = 2.0 ** -52
TOL = 16 * EPS  # of max(twin): the module docstring
SCOPE = {3: 3, 4: 2}  # the largest la + lb + lP interpreted at each order


def _close(got, want, scale: float, what: str) -> None:
    err = float(np.abs(got - want).max())
    print(f"\n{what}: {err / scale / EPS:.2f} eps of the twin")
    assert err <= TOL * scale, f"{what}: {err / scale / EPS:.1f} eps"


def _cid(nc) -> str:
    n, c = nc
    return f"d{n}-{_id(c)}"


CASES = [by_l((n, c), sum(c) + n, id=_cid((n, c)))
         for n in (3, 4) for c in CLASSES if sum(c) <= SCOPE[n]]
G_CASE = (3, (0, 4, 0))  # the g ladder's cheapest class (FJ#789)
CASES.append(by_l(G_CASE, 7, id=_cid(G_CASE)))


@pytest.mark.parametrize("case", CASES)
def test_one_launch_over_the_class_is_the_host_derivative(case) -> None:
    _against_the_host(*case)


def _against_the_host(n, cls, **form) -> None:
    Gam = _gam(BASIS, AUX)
    T, ran = run_dneri3(BASIS, AUX, NUCLEI, Gam, n, boys=boys, classes={cls},
                        **form)
    assert ran == (cls,)
    cells = _cells(BASIS, AUX, cls)
    want = np.array(host_dneri3.eri3_derivative(BASIS, AUX, Gam, NUCLEI, n,
                                                pq=pq, cells=cells))
    twin = np.array(host_dneri3.eri3_derivative(
        BASIS, AUX, Gam, NUCLEI, n, pq=pq, cells=cells, absolute=True))
    scale = float(twin.max())
    _close(T, want, scale, f"d{n}eri3 {cls} {form}")
    # Three centres, each differentiated on its own: invariance is a check.
    for slot in range(n):
        assert np.abs(T.sum(axis=2 * slot)).max() <= TOL * scale
    swap = [2, 3, 0, 1, *range(4, 2 * n)]
    assert np.abs(T - T.transpose(swap)).max() <= TOL * scale


def test_the_warp_width_moves_only_the_rounding() -> None:
    """One warp per cell (#632): one lane, four, or more lanes than the
    cell has items sum the same terms in another order, and stride the
    scatter differently."""
    cls = (0, 1, 1)
    Gam = _gam(BASIS, AUX)
    twin = np.array(host_dneri3.eri3_derivative(
        BASIS, AUX, Gam, NUCLEI, 3, pq=pq, cells=_cells(BASIS, AUX, cls),
        absolute=True))
    one, _ = run_dneri3(BASIS, AUX, NUCLEI, Gam, 3, boys=boys,
                        classes={cls}, lanes=1)
    for lanes in (4, 16):
        T, _ = run_dneri3(BASIS, AUX, NUCLEI, Gam, 3, boys=boys,
                          classes={cls}, lanes=lanes)
        _close(T, one, float(twin.max()), f"d3eri3 {cls} {lanes} lanes")


def test_t_is_added_to_not_overwritten() -> None:
    Gam = _gam(BASIS, AUX)
    T0 = np.arange(729.0).reshape((3, 3) * 3)
    T, _ = run_dneri3(BASIS, AUX, NUCLEI, Gam, 3, boys=boys,
                      classes={(0, 0, 0)}, T=T0.copy())
    want, _ = run_dneri3(BASIS, AUX, NUCLEI, Gam, 3, boys=boys,
                         classes={(0, 0, 0)})
    assert np.abs(T - (T0 + want)).max() <= 8 * EPS * np.abs(T0).max()


# --- the two-centre form ----------------------------------------------------


@pytest.mark.parametrize("cls", [by_l(c, sum(c) + 3, id=f"d3-{_id(c)}")
                                 for c in ((0, 0, 0), (0, 1, 1), (1, 1, 1),
                                           (1, 2, 0))])
def test_the_two_centre_form_is_the_host_derivative(cls) -> None:
    """56 components contracted, the 109 with an aux slot formed per cell
    by d/dC = -(d/dA + d/dB): the host at the same bar, the same
    invariance and symmetry (exact here by construction)."""
    _against_the_host(3, cls, two_centre=True)


def test_the_two_centre_tables() -> None:
    for n in (3, 4):
        bra = bra_components(n)
        assert len(bra) == {3: 56, 4: 126}[n]
        comps = components(n)
        ex = expansion(n)
        for comp, terms in zip(comps, ex, strict=True):
            m = sum(c == 2 for c, _ in comp)
            assert len(terms) == 2 ** m
            if m == 0:
                assert terms == (bra.index(comp),)
    k = build_dneri3_kernel((3, 1, 1, 1), two_centre=True)
    t = {c.name: c.values for c in k.consts}
    assert len(t[OPS_TABLE]) == 6 * 56 and len(t[XPTR_TABLE]) == 166
    assert len(t[XIDX_TABLE]) == t[XPTR_TABLE][-1] == sum(
        map(len, expansion(3)))
    plain = build_dneri3_kernel((3, 1, 1, 1))
    assert k.name == plain.name and k.params == plain.params
    q = [s for s in walk(k.body) if isinstance(s, Decl) and s.name == "Q"]
    assert [d.shape[0].value for d in q] == [56]


# --- the spanning windows ---------------------------------------------------


def test_the_spanning_windows_are_the_classes_at_the_bar() -> None:
    """`dneri3_span`: at d3 the classes whose per-item form passes or nears
    41,120 B of sm_86 stack (module docstring), never at d4."""
    spans = {(a, b, p) for a in range(5) for b in range(a, 5)
             for p in range(9) if dneri3_span((3, a, b, p))}
    assert spans == {(3, 4, 8), *((4, 4, p) for p in range(9))}
    assert not any(dneri3_span((4, a, b, p)) for a in range(4)
                   for b in range(a, 4) for p in range(7))
    k = build_dneri3_kernel((3, 4, 4, 8))
    shared = {s.name: s for s in walk(k.body)
              if isinstance(s, Decl) and s.space is Space.SHARED}
    assert set(shared) == {"R", "Es"}
    size = sum(int(d.shape[0].value) for d in shared.values())
    assert 8 * size <= SPAN_SHARED_BYTES
    assert span_bra_slots(2 * 1540, 512) == 1
    assert span_bra_slots(2 * 364, 512) == 2
    plain = build_dneri3_kernel((3, 0, 1, 1))
    assert not any(isinstance(s, Decl) and s.space is Space.SHARED
                   for s in walk(plain.body))
    for kw, match in ((dict(window=32), "spanning windows' alone"),
                      (dict(span=False, bra_slots=1),
                       "spanning windows' alone"),
                      (dict(span=True, window=0), "positive int"),
                      (dict(span=True, bra_slots=0), "positive int")):
        with pytest.raises(ValueError, match=match):
            build_dneri3_kernel((3, 0, 1, 1), **kw)


@pytest.mark.parametrize("case", [
    by_l(((0, 1, 1), 4, {}), 5, id="d3-011-contracted-4lanes"),
    by_l(((0, 1, 1), 4, dict(window=7, bra_slots=1)), 5,
         id="d3-011-window-7-one-bra-slot"),
    by_l(((1, 1, 0), 2, dict(window=8, bra_slots=2)), 5,
         id="d3-110-contracted-2lanes"),
    by_l(((0, 1, 1), 4, dict(two_centre=True, window=5)), 5,
         id="d3-011-two-centre-window-5")])
def test_the_spanning_windows_are_the_per_item_form_bitwise(case) -> None:
    """Windows that straddle record pairs and bra records, or are cut at a
    bra slot's end, at warp widths that do and do not divide them: the
    same statements, items and order as the per-item form, so BITWISE
    (kernel_d2eri3's #1346 check)."""
    cls, lanes, kw = case
    basis, aux = _contracted_bases(cls)
    Gam = np.random.default_rng(5).standard_normal(
        (basis.n_ao, basis.n_ao, aux.n_ao))
    tc = {"two_centre": kw["two_centre"]} if "two_centre" in kw else {}
    item, _ = run_dneri3(basis, aux, NUCLEI, Gam, 3, boys=boys,
                         classes={cls}, lanes=lanes, span=False, **tc)
    span, ran = run_dneri3(basis, aux, NUCLEI, Gam, 3, boys=boys,
                           classes={cls}, lanes=lanes, span=True, **kw)
    assert ran == (cls,)
    assert np.abs(item).max() > 0
    assert np.array_equal(item, span), cls


# --- the kernel's shape -------------------------------------------------------


def test_the_key_and_the_name() -> None:
    assert dneri3_spec(3, 0, 1, 2).key() == "coulomb/d3/(0,1|2)/b1/eri3/literal"
    assert dneri3_spec(4, 0, 1, 2).key() == "coulomb/d4/(0,1|2)/b1/eri3/literal"
    assert dneri3_name((3, 0, 1, 2)) == "d3eri3_012"
    assert dneri3_name((4, 3, 3, 6)) == "d4eri3_336"
    assert dneri3_name((3, 0, 11, 0)) == "d3eri3_0_11_0"
    assert build_dneri3_kernel(dneri3_spec(4, 0, 1, 2)).name == "d4eri3_012"


def test_a_lower_order_key_another_target_or_engine_is_refused() -> None:
    for spec in (Spec(Operator.COULOMB, 2, (1, 0, 0), Target.ERI3),
                 Spec(Operator.COULOMB, 1, (1, 0, 0), Target.ERI3)):
        with pytest.raises(ValueError, match="not a d3 or higher"):
            build_dneri3_kernel(spec)
    with pytest.raises(ValueError, match="derivative order 3 on target"):
        Spec(Operator.COULOMB, 3, (1, 0), Target.DQ)
    with pytest.raises(ValueError, match="derivative order 4 on target"):
        Spec(Operator.COULOMB, 4, (1, 0), Target.JAB)
    with pytest.raises(ValueError, match="derivative order 4 on target"):
        Spec(Operator.COULOMB, 4, (1, 0, 0), Target.ERI3, engine=Engine.HGP)
    with pytest.raises(ValueError, match="derivative order 5"):
        Spec(Operator.COULOMB, 5, (1, 0, 0), Target.ERI3)


def test_the_tower_is_n_orders_up() -> None:
    for n in (3, 4):
        _, order = dneri3_plan((n, 1, 1, 1))
        assert max(sum(r) for r, _ in order) == 3 + n


def test_the_parameters_and_the_one_output() -> None:
    for n in (3, 4):
        k = build_dneri3_kernel((n, 0, 1, 1))
        assert [p.name for p in k.params] == [
            "n_cell", "n_bra_rec", "n_aux_rec", "n_ao", "n_aux", "n_atom",
            "zeta_ab", "P", "XPA", "XPB", "s_ab", "ea_bra", "eb_ket", "A",
            "alpha", "s_aux", "ab_rec0", "ab_rec1", "p_rec0", "p_rec1",
            "off_a", "off_b", "off_p", "atom_a", "atom_b", "atom_p", "M", "T"]
        out = [q for q in k.params if q.intent is Intent.OUT]
        assert [q.name for q in out] == ["T"] and len(out[0].shape) == 2 * n


def test_the_constant_tables() -> None:
    for n, lP in ((3, 1), (4, 2)):
        comps = components(n)
        assert len(comps) == {3: 165, 4: 495}[n]
        assert comps == host_dneri3.components(n)
        k = build_dneri3_kernel((n, 1, 1, lP))
        t = {c.name: c.values for c in k.consts}
        assert len(t[COMP_TABLE]) == 9 ** n
        assert sorted(set(t[COMP_TABLE])) == list(range(len(comps)))
        for c, comp in enumerate(comps):
            # every ordering of a component lands on it, once each
            assert t[COMP_TABLE].count(c) == len(
                host_dneri3.permutations(comp))
            m = sum(cc == 2 for cc, _ in comp)
            assert t[SIGN_TABLE][c] == (-1.0) ** (lP + m)
            ups = t[OPS_TABLE][6 * c + 3:6 * c + 6]
            assert sum(ups) == m
        assert len(t[WP_TABLE]) == len(t[WQ_TABLE]) == (n + 1) * (n + 2) // 2


def test_every_write_is_an_atomic_add_into_t_and_nothing_is_unrolled() -> None:
    for n in (3, 4):
        nodes = list(walk(build_dneri3_kernel((n, 1, 1, 1)).body))
        adds = [s for s in nodes if isinstance(s, AtomicAdd)]
        # ONE rolled scatter, ONE rolled reduction: the low-stack form
        assert len(adds) == 1 and adds[0].dst.array == "T"
        assert len(adds[0].dst.at) == 2 * n
        assert sum(isinstance(s, WarpReduce) for s in nodes) == 1
        notes = {s.prov for s in nodes if isinstance(s, Note)}
        assert ATOMIC_REASON in notes and ZEROED_T in notes
        assert not any(isinstance(s, Raw) for s in nodes)


def test_launch_shape() -> None:
    assert launch_shape(7, 32) == (7, (1, 32))
    for bad in ((0, 32), (7, 0), (7, 1.0)):
        with pytest.raises(ValueError, match="not a positive int"):
            launch_shape(*bad)
