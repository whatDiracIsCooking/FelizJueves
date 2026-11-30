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
there, the host as much again); above that the kernel is the same rolled
text with larger loop bounds, compiled (test/test_emit_dneri3.py) but not
interpreted.
"""

from __future__ import annotations

import numpy as np
import pytest
from df_grad_launch import run_dneri3
from test_kernel_geri3 import AUX, BASIS, CLASSES, NUCLEI, _cells, _gam, _id
from tiers import by_l

from felizjueves.hessian import host_dneri3
from felizjueves.hessian.kernel_dneri3 import (
    COMP_TABLE,
    OPS_TABLE,
    SIGN_TABLE,
    WP_TABLE,
    WQ_TABLE,
    ZEROED_T,
    build_dneri3_kernel,
    components,
    dneri3_name,
    dneri3_plan,
    dneri3_spec,
    launch_shape,
)
from felizjueves.hessian.kernel_h1e import ATOMIC_REASON
from felizjueves.ir import AtomicAdd, Intent, Note, Raw, WarpReduce, walk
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


@pytest.mark.parametrize("case", CASES)
def test_one_launch_over_the_class_is_the_host_derivative(case) -> None:
    n, cls = case
    Gam = _gam(BASIS, AUX)
    T, ran = run_dneri3(BASIS, AUX, NUCLEI, Gam, n, boys=boys, classes={cls})
    assert ran == (cls,)
    cells = _cells(BASIS, AUX, cls)
    want = np.array(host_dneri3.eri3_derivative(BASIS, AUX, Gam, NUCLEI, n,
                                                pq=pq, cells=cells))
    twin = np.array(host_dneri3.eri3_derivative(
        BASIS, AUX, Gam, NUCLEI, n, pq=pq, cells=cells, absolute=True))
    scale = float(twin.max())
    _close(T, want, scale, f"d{n}eri3 {cls}")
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
        Spec(Operator.COULOMB, 3, (1, 0), Target.JAB)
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
