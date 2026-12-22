"""`kernel_xsxeri`: the scatter kernel at first derivative (#811), interpreted.

THE WITNESS is `gradient.host_xsxeri.window`, defined from the square (every
place of the window, its oriented target's term differentiated by each of
the four functions' centres) and not from the tasks: no shell pair, task,
role or ownership rule of `packed.scatter_classes` is consulted. So the
kernel's staging, its ownership, its orientation at a place and at its
transpose, and the diagonal window's left slots are all checked, not
restated. The host's derivatives are `host_gather.quartet_derivatives`,
held to central differences and to libcint's `int2e_ip1_cart` in
test/test_kernel_ggather.py; here they are carried to solid harmonics.

- PER CLASS: one launch of every class a pass stages over a two-atom s, p, d
  basis (one s contracted, so a task has several record pairs), the three
  terms of `packed.G_PASSES` taken in turn, each at a scale, into a window
  BELOW THE DIAGONAL and a DIAGONAL WINDOW, each cutting shell pairs,
  against the host restricted to the class's integrals
  (`host_gather.in_class`): every class with `la + lb + lc + ld <= 3`
  (`slow` above `L + 1 = FAST_L_MAX` by `tiers.by_l`, as the gather's).
- f (`slow`): (ff|ff) in both windows and three mixed f classes on an s,
  p, f basis with an f shell on each atom (one f shell alone gives
  one-centre (ff|ff), whose derivatives vanish by parity), none vacuous.
- A WHOLE PASS at s and p: every class of each term into each window, the
  host unrestricted -- every place has one owner, none written twice.
- THE WINDOW: a launch into a window is a bigger window's launch, cut; the
  bigger one holds elements outside the smaller.
- NO INVARIANCE USED: the four slots sum to zero per element below the
  diagonal, within 16 eps of the window's largest twin: the kernel
  derives every centre.

THE ROW-PAIR FORM (`row_pair=True`, FreeBreakfast#3206's Layout B), against
the host's `row_pair` window, the same definition at every place of the
square. Its tasks are staged here from the pass's as that prototype stages
them (`_row_pair`): each task with `diag` 0, and for a task whose two shell
pairs differ its MIRROR, the m, n and l, s roles swapped -- so the host,
which reads no task, checks the mirrors too:

- PER CLASS: every class with `la + lb + lc + ld <= 3` (L = 4 `slow`) on the
  s, p, d basis, the three terms in turn, into a FULL-WIDTH window (rows
  cutting shell pairs by every column: below, on and above the diagonal)
  and a window wholly ABOVE the diagonal; through f (`slow`): (ff|ff) and
  the mixed f classes on the s, p, f basis.
- A WHOLE PASS at s and p into a full-width window: one owner per place
  and slot over the whole square.
- The skipped centres change nothing: the row-pair form's m and n slots
  are the four-centre form's, bit for bit, below the diagonal.

ROUND-OFF: per element and slot `|out - host| <= TOL S`, `TOL = 16 eps`,
`S` the host's `absolute=True` twin of the same value (test_kernel_eri_full's
`TOL_ULPS = 16`); a diagonal window's l and s slots are exactly zero.
"""

from __future__ import annotations

from dataclasses import replace
from functools import cache

import numpy as np
import pytest
from tiers import by_l

from felizjueves.ao.shell import Basis, Shell
from felizjueves.eri.density_fit.kernel_eri3 import aux_harmonics
from felizjueves.eri.full_eri import kernel_eri
from felizjueves.eri.full_eri.packed import (
    TERMS,
    n_functions,
    pair_index,
    scatter_classes,
)
from felizjueves.gradient import host_xsxeri as hx
from felizjueves.gradient.kernel_ggather import build_gather_kernel
from felizjueves.gradient.kernel_xsxeri import (
    L_MAX,
    N_ROW_PAIR_SLOT,
    N_SLOT,
    OUT,
    PARAMS,
    build_xsxeri_kernel,
    launch_shape,
    task_threads,
    xsxeri_name,
    xsxeri_spec,
)
from felizjueves.ir import AtomicAdd, Intent, Raw, walk
from felizjueves.ir.interp import Interpreter, Launch
from felizjueves.reference.boys import boys
from felizjueves.reference.pq import one_centre

EPS = 2.0 ** -52
TOL = 16 * EPS

_A, _B = (0.0, 0.1, -0.2), (1.4, -0.3, 0.5)


def _basis(spec: list[tuple[int, tuple, tuple, tuple]]) -> Basis:
    return Basis(tuple(Shell(l, at, e, c) for l, at, e, c in spec))  # noqa: E741


SPD = _basis([(0, _A, (1.1, 0.4), (0.7, 0.5)), (2, _A, (0.6,), (1.0,)),
              (1, _B, (0.7,), (1.0,)), (0, _B, (0.9,), (1.0,)),
              (2, _B, (0.8,), (1.0,)), (1, _A, (0.5,), (1.0,))])
SPF = _basis([(0, _A, (1.1,), (1.0,)), (1, _A, (0.7,), (1.0,)),
              (3, _B, (0.6,), (1.0,)), (3, _A, (0.8,), (1.0,))])
SP = _basis([(0, _A, (1.1, 0.4), (0.7, 0.5)), (1, _A, (0.6,), (1.0,)),
             (1, _B, (0.7,), (1.0,)), (0, _B, (0.9,), (1.0,))])
CASES = {"spd": SPD, "spf": SPF, "sp": SP}
SCALE = {"mn|ls": 1.0, "ml|ns": -0.25, "ms|nl": -0.25}

# (rows, cols) of packed pairs, each cutting shell pairs: one below the
# diagonal, one on it (rows == cols)
WINDOWS = {
    "spd": {"below": ((100, 171), (3, 90)), "diag": ((40, 120), (40, 120))},
    "spf": {"below": ((120, 171), (12, 100)), "diag": ((60, 150), (60, 150))},
    "sp": {"below": ((20, 36), (2, 19)), "diag": ((5, 30), (5, 30))},
}
# the row-pair form's windows: rows cutting shell pairs by every column, and
# one wholly above the diagonal
ROW_PAIR_WINDOWS = {
    "spd": {"wide": ((40, 120), (0, 171)), "above": ((3, 90), (100, 171))},
    "spf": {"wide": ((60, 150), (0, 171)), "above": ((12, 100), (120, 171))},
    "sp": {"wide": ((5, 30), (0, 36))},
}


def _n_sph(name: str) -> int:
    return n_functions(CASES[name], True)[1]


def _int_arrays(c, basis: Basis) -> dict[str, np.ndarray]:
    raw = {**c.arrays(), **hx.xsxeri_arrays(c, basis),
           "brec0": list(c.bra.rec0), "brec1": list(c.bra.rec1),
           "krec0": list(c.ket.rec0), "krec1": list(c.ket.rec1)}
    ints = ("off", "task", "brec", "krec")
    return {k: np.array(v, dtype=np.int32 if k.startswith(ints)
                        else np.float64) for k, v in raw.items()}


def _launch(name: str, term: str, c, rows, cols, threads: int = 8, *,
            row_pair: bool = False) -> np.ndarray:
    """One class's launch into the window `rows` x `cols`, from zero."""
    basis = CASES[name]
    ns = _n_sph(name)
    n_row, n_col = rows[1] - rows[0], cols[1] - cols[0]
    grid, block = launch_shape(c.n_task, c.am, threads)
    n_slot = N_ROW_PAIR_SLOT if row_pair else N_SLOT
    return Interpreter(build_xsxeri_kernel(c.am, row_pair=row_pair),
                       launch=Launch(grid, block, 1), boys=boys).run(
        n_task=c.n_task, n_brec=c.bra.n_rec, n_krec=c.ket.n_rec,
        n_bpair=c.bra.n_pair, n_kpair=c.ket.n_pair, n_ao=ns, row0=rows[0],
        n_row=n_row, n_col=n_col, col0=cols[0], scale=SCALE[term],
        pidx=np.array(pair_index(ns), np.int32),
        out=np.zeros((n_slot, n_row, n_col)), **_int_arrays(c, basis))[OUT]


def _row_pair(c):
    """The pass's launch staged as Layout B stages it (module docstring):
    every task with `diag` 0, and the mirror of each whose shell pairs
    differ (A's `diag` 0), its row and column roles swapped."""
    bra, ket, role = [], [], []
    for tb, tk, (pm, pn, pl, ps, diag) in zip(
            c.task_bra, c.task_ket, c.task_role, strict=True):
        for r in [(pm, pn, pl, ps, 0)] + ([] if diag else
                                          [(pl, ps, pm, pn, 0)]):
            bra.append(tb)
            ket.append(tk)
            role.append(r)
    return replace(c, task_bra=tuple(bra), task_ket=tuple(ket),
                   task_role=tuple(role))


@cache
def _derivs(name: str, am, absolute: bool) -> np.ndarray:
    return hx.spherical_derivatives(
        CASES[name], one_centre=one_centre, harmonics=aux_harmonics,
        absolute=absolute, am=am)


def _host(name: str, term: str, rows, cols, am, *, absolute: bool = False,
          row_pair: bool = False):
    return hx.window(CASES[name], term, rows, cols, SCALE[term],
                     one_centre=one_centre, harmonics=aux_harmonics,
                     absolute=absolute, am=am, D=_derivs(name, am, absolute),
                     row_pair=row_pair)


def _classes(name: str, term: str, rows) -> list:
    """The pass's launches over the window's rows: every task with a
    place `(max, min)` in them, which holds every place of the window --
    a below-diagonal one's and a diagonal one's transposes alike."""
    return list(scatter_classes(CASES[name], term, rows, True))


def _check(got: np.ndarray, name: str, term: str, rows, cols, am, *,
           row_pair: bool = False) -> float:
    want = _host(name, term, rows, cols, am, row_pair=row_pair)
    scale = _host(name, term, rows, cols, am, absolute=True,
                  row_pair=row_pair)
    assert got.shape == want.shape
    if hx.is_diagonal(rows, cols) and not row_pair:  # l and s are left
        assert not got[6:].any() and not want[6:].any()
    err = np.abs(got - want)
    worst = float(np.max(err / np.maximum(scale, 1e-300))) / EPS
    assert np.all(err <= TOL * scale), f"{am} {term}: {worst:.2f} eps"
    return worst


def _case(name: str, term: str, kind: str, am, *,
          vacuous_ok: bool = True) -> None:
    rows, cols = WINDOWS[name][kind]
    cs = [c for c in _classes(name, term, rows) if c.am == am]
    assert cs or vacuous_ok, f"{am} has no task in rows {rows}"
    if not cs:
        pytest.skip(f"{am} has no task in rows {rows}")
    (c,) = cs
    nonzero = _host(name, term, rows, cols, am).any()
    assert nonzero or vacuous_ok, f"{am} {term} {kind}: vacuous"
    if not nonzero:
        pytest.skip(f"{am} {term}: every derivative in {kind} is zero "
                    "(one-centre integrals of odd parity)")
    got = _launch(name, term, c, rows, cols)
    assert got.any(), f"{am} {term} {kind}: nothing written"
    worst = _check(got, name, term, rows, cols, am)
    print(f"\n{am} {term} {kind}: worst {worst:.2f} eps of S")


def _row_pair_case(name: str, term: str, kind: str, am, *,
                   vacuous_ok: bool = True) -> None:
    """The row-pair form of one class into one of ROW_PAIR_WINDOWS: its
    tasks staged over every row the window's rows or columns reach (a
    place above the diagonal is its transpose's task's), mirrored."""
    rows, cols = ROW_PAIR_WINDOWS[name][kind]
    reach = (min(rows[0], cols[0]), max(rows[1], cols[1]))
    cs = [_row_pair(c) for c in _classes(name, term, reach) if c.am == am]
    assert cs or vacuous_ok, f"{am} has no task in rows {reach}"
    if not cs:
        pytest.skip(f"{am} has no task in rows {reach}")
    (c,) = cs
    nonzero = _host(name, term, rows, cols, am, row_pair=True).any()
    assert nonzero or vacuous_ok, f"{am} {term} {kind}: vacuous"
    if not nonzero:
        pytest.skip(f"{am} {term}: every derivative in {kind} is zero "
                    "(one-centre integrals of odd parity)")
    got = _launch(name, term, c, rows, cols, row_pair=True)
    assert got.any(), f"{am} {term} {kind}: nothing written"
    worst = _check(got, name, term, rows, cols, am, row_pair=True)
    print(f"\n{am} {term} row pair {kind}: worst {worst:.2f} eps of S")


def _staged(name: str) -> list[tuple[int, int, int, int]]:
    return sorted({c.am for t in TERMS
                   for c in scatter_classes(CASES[name], t, None, True)})


SPD_CLASSES = [am for am in _staged("spd") if sum(am) <= 4]


def _id(am, term: str, kind: str) -> str:
    return "".join(map(str, am)) + "-" + {
        "mn|ls": "J", "ml|ns": "KL", "ms|nl": "KS"}[term] + "-" + kind


@pytest.mark.parametrize("case", [
    by_l((am, TERMS[i % 3], kind), sum(am) + 1,
         id=_id(am, TERMS[i % 3], kind))
    for i, am in enumerate(SPD_CLASSES) for kind in ("below", "diag")])
def test_each_class_is_the_host_in_a_window(case) -> None:
    am, term, kind = case
    _case("spd", term, kind, am)


@pytest.mark.slow
@pytest.mark.parametrize("case", [
    ((3, 3, 3, 3), "mn|ls", "diag"), ((3, 3, 3, 3), "ml|ns", "below"),
    ((0, 3, 1, 3), "ms|nl", "below"), ((0, 3, 0, 3), "mn|ls", "below"),
    ((1, 3, 3, 3), "ml|ns", "below")],
    ids=lambda c: _id(*c))
def test_an_f_class_is_the_host_in_a_window(case) -> None:
    am, term, kind = case
    _case("spf", term, kind, am, vacuous_ok=False)


@pytest.mark.parametrize("kind", ["below", "diag"])
@pytest.mark.parametrize("term", TERMS, ids=("J", "KL", "KS"))
def test_a_whole_pass_is_the_host_at_s_and_p(term, kind) -> None:
    """Every class of the pass into one window, the host unrestricted:
    every place of the window has exactly one owner per slot (a place
    written twice, or by no task, would miss the host)."""
    rows, cols = WINDOWS["sp"][kind]
    got = sum(_launch("sp", term, c, rows, cols)
              for c in _classes("sp", term, rows))
    _check(got, "sp", term, rows, cols, None)


def test_a_window_is_a_bigger_windows_launch_cut() -> None:
    """THE WINDOW: an element outside it is skipped, nothing else moves --
    the launch into a window is, bit for bit, the launch into a window
    holding it, cut to it, and the bigger window holds written elements
    the smaller does not."""
    am, term = (0, 1, 1, 2), "mn|ls"
    big, small = ((90, 171), (0, 90)), ((110, 150), (20, 60))
    (c,) = [c for c in _classes("spd", term, big[0]) if c.am == am]
    got_big = _launch("spd", term, c, *big)
    got_small = _launch("spd", term, c, *small)
    cut = got_big[:, 20:60, 20:60]
    assert np.array_equal(cut, got_small)
    outside = got_big.copy()
    outside[:, 20:60, 20:60] = 0.0
    assert outside.any() and got_small.any()


def test_the_four_slots_sum_to_zero_below_the_diagonal() -> None:
    """NO TRANSLATIONAL INVARIANCE IS USED: the kernel derives all four
    centres, so their sum per element and direction is zero only to
    round-off -- within the bar of the window's largest twin, as the
    gather's invariance check (an element near zero carries the `E`
    tables' own round-off, which a twin formed from the finished tables
    does not bound element by element; there the host's sum misses zero by
    as much)."""
    term, kind = "ml|ns", "below"
    rows, cols = WINDOWS["spd"][kind]
    for am in [(0, 1, 1, 2), (1, 1, 1, 1)]:
        (c,) = [c for c in _classes("spd", term, rows) if c.am == am]
        got = _launch("spd", term, c, rows, cols).reshape(4, 3, *(
            r[1] - r[0] for r in (rows, cols)))
        scale = _host("spd", term, rows, cols, am, absolute=True).reshape(
            got.shape)
        assert np.abs(got).max() > 0.0
        total = np.abs(got.sum(axis=0))
        assert total.max() <= TOL * scale.sum(axis=0).max(), am


def test_threads_change_nothing() -> None:
    """The block width moves no add: each element's adds are one thread's,
    in its record order."""
    am, term = (0, 2, 1, 1), "ms|nl"
    rows, cols = WINDOWS["spd"]["below"]
    (c,) = [c for c in _classes("spd", term, rows) if c.am == am]
    one, many = (_launch("spd", term, c, rows, cols, t) for t in (1, 32))
    assert np.array_equal(one, many)


def test_the_kernel_names_itself_and_its_contract() -> None:
    k = build_xsxeri_kernel((1, 2, 3, 3))
    assert k.name == "xsxeri_1233" == xsxeri_name((1, 2, 3, 3))
    assert tuple(p.name for p in k.params) == PARAMS
    intents = {p.name: p.intent for p in k.params}
    assert intents[OUT] is Intent.OUT
    assert [p.name for p in k.params if p.intent is Intent.OUT] == [OUT]
    out = next(p for p in k.params if p.name == OUT)
    assert len(out.shape) == 3
    adds = [s for s in walk(k.body) if isinstance(s, AtomicAdd)]
    assert len(adds) == 4 and all(a.dst.array == OUT for a in adds)
    assert not any(isinstance(s, Raw) for s in walk(k.body))
    assert all(t.name.startswith("xsxeri_1233_hc") for t in k.consts)
    assert task_threads((1, 2, 3, 3)) == 15
    assert launch_shape(10, (1, 2, 3, 3), 32) == (5, (32, 1))
    assert xsxeri_spec(1, 2, 3, 3).derivative_order == 1
    assert build_xsxeri_kernel(xsxeri_spec(0, 1, 0, 1)) == \
        build_xsxeri_kernel((0, 1, 0, 1))
    for bad, msg in (((1, 0, 0, 0), "la <= lb"), ((0, 0, 2, 1), "la <= lb"),
                     ((0, 0, 0, L_MAX + 1), "through f")):
        with pytest.raises(ValueError, match=msg):
            build_xsxeri_kernel(bad)
    with pytest.raises(ValueError, match="d1 Target.ERI"):
        build_xsxeri_kernel(kernel_eri.eri_spec(0, 0, 0, 0))


def test_the_existing_kernels_are_not_its_name() -> None:
    """The d1 scatter adds a name; the pass's kernel and the gather keep
    theirs (their IR, byte for byte, is held in the PR: an IR hash of every
    eri_/seri_/sxeri_/dense_/gsxeri_ class through (ff|ff), before and
    after)."""
    am = (1, 1, 2, 2)
    names = {kernel_eri.build_scatter_kernel(am).name,
             build_gather_kernel(am).name, build_xsxeri_kernel(am).name}
    assert names == {"sxeri_1122", "gsxeri_1122", "xsxeri_1122"}


@pytest.mark.parametrize("case", [
    by_l((am, TERMS[i % 3], kind), sum(am) + 1,
         id=_id(am, TERMS[i % 3], kind))
    for i, am in enumerate(SPD_CLASSES) for kind in ("wide", "above")])
def test_each_class_row_pair_is_the_host_in_a_window(case) -> None:
    am, term, kind = case
    _row_pair_case("spd", term, kind, am)


@pytest.mark.slow
@pytest.mark.parametrize("case", [
    ((3, 3, 3, 3), "mn|ls", "wide"), ((3, 3, 3, 3), "ml|ns", "above"),
    ((0, 3, 1, 3), "ms|nl", "wide"), ((0, 3, 0, 3), "mn|ls", "above"),
    ((1, 3, 3, 3), "ml|ns", "wide")],
    ids=lambda c: _id(*c))
def test_an_f_class_row_pair_is_the_host_in_a_window(case) -> None:
    am, term, kind = case
    _row_pair_case("spf", term, kind, am, vacuous_ok=False)


@pytest.mark.parametrize("term", TERMS, ids=("J", "KL", "KS"))
def test_a_whole_row_pair_pass_is_the_host_at_s_and_p(term) -> None:
    """Every class of the pass, mirrored, into a full-width window, the host
    unrestricted: every place of the whole square in its rows has exactly
    one owner per slot, above the diagonal as below."""
    rows, cols = ROW_PAIR_WINDOWS["sp"]["wide"]
    got = sum(_launch("sp", term, _row_pair(c), rows, cols, row_pair=True)
              for c in _classes("sp", term, (0, cols[1])))
    _check(got, "sp", term, rows, cols, None, row_pair=True)


def test_the_row_pair_slots_are_the_four_centre_forms() -> None:
    """Skipping the l and s centres moves no add: below the diagonal the
    row-pair form's two rectangles are the four-centre form's first two,
    bit for bit -- each place's one owner the same element of the same
    block, routed by a mirror's roles where the four-centre form writes it
    across the transpose."""
    am, term = (0, 1, 1, 2), "ml|ns"
    rows, cols = WINDOWS["spd"]["below"]
    (c,) = [c for c in _classes("spd", term, rows) if c.am == am]
    four = _launch("spd", term, c, rows, cols)
    two = _launch("spd", term, _row_pair(c), rows, cols, row_pair=True)
    assert four[:6].any() and np.array_equal(two, four[:6])


def test_the_row_pair_form_names_itself_and_its_contract() -> None:
    k = build_xsxeri_kernel((1, 2, 3, 3), row_pair=True)
    assert k.name == "rxsxeri_1233" == xsxeri_name((1, 2, 3, 3),
                                                   row_pair=True)
    assert tuple(p.name for p in k.params) == PARAMS
    out = next(p for p in k.params if p.name == OUT)
    assert out.shape[0].value == N_ROW_PAIR_SLOT == 6
    adds = [s for s in walk(k.body) if isinstance(s, AtomicAdd)]
    assert len(adds) == 2 and all(a.dst.array == OUT for a in adds)
    assert not any(isinstance(s, Raw) for s in walk(k.body))
    assert all(t.name.startswith("rxsxeri_1233_hc") for t in k.consts)
    assert build_xsxeri_kernel((0, 1, 0, 1)) != build_xsxeri_kernel(
        (0, 1, 0, 1), row_pair=True)
