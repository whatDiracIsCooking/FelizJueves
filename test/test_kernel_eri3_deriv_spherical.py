"""The spherical modes of every MMD nuclear derivative of `(mn|P)`,
interpreted: `ssgeri3_` (d1, contracted), `ssxeri3_` (d1, uncontracted),
`ssd2eri3_` (d2), `ssd3eri3_` / `ssd4eri3_` (d3 / d4).

THE CONTRACT. The contracted kernels read `Gam` in real solid harmonics on
all three indices (`aux_harmonics`' convention, the `ssperi3_` fit's) at
spherical offsets (`eri3.spherical_offsets` of each basis) and compute in
Cartesians: since the derivative is linear in `Gam`, the result is the
Cartesian kernel's over `Gam_cart = c^la c^lb c^lP Gam_sph` (the transpose
of each shell's table on each index). The uncontracted `ssxeri3_` writes
`X` in solid harmonics on all three indices: the Cartesian `X` with each
index carried by its shell's table, `X_sph = c X_cart c^T c^T`.

THE WITNESS is the Cartesian kernel itself (each held to its host
elsewhere: test_kernel_geri3.py, test_kernel_xeri3.py,
test_kernel_d2eri3.py, test_kernel_dneri3.py), over the transformed `Gam`,
and for `ssxeri3_` its output transformed on the host. NOT BITWISE: the
spherical kernels form each Cartesian weight as a sum over the spherical
ones, in another order. THE BOUND is `TOL = 16 eps` of a twin scale: the
host's absolute twin over `|c|^T |Gam_sph|` on each index (`d2`, `d3`,
`d4`), test_kernel_geri3.py's split-centre scale over the same (`d1`), and
`|c| |X_cart| |c|^T |c|^T` (`ssxeri3_`).

SCOPE: test_kernel_geri3.py's bases (every l to g on both sides, swapped
cells, diagonal and off-diagonal `la == lb` pairs, contracted shells).
`ssgeri3_` every class at `la + lb + lP <= 4` in both forms, and its
several densities' form (`_d3`) at five classes, the unrolled `(22|0)`
among them, at one, two and three densities, BITWISE each density alone;
`ssxeri3_`
the same, also over a strict aux block with the rest of `X` NaN;
`ssd2eri3_` every class at `la + lb + lP <= 3` and the `compact`,
`shared` and `span` variants at one d class, and its several densities'
form (`_d3`) at four classes and one, two and three densities, and in
every variant at two, each density alone to the bound (not bitwise:
`kernel_d2eri3`'s SEVERAL DENSITIES); `ssd3eri3_` at `la + lb + lP
<= 3` and `ssd4eri3_` at `<= 2`, where the interpreter is affordable
(test_kernel_dneri3.py's scope). `L` for the tier cut is `la + lb + lP +
n`.
"""

from __future__ import annotations

from functools import cache

import numpy as np
import pytest
from df_grad_launch import (
    eri3_arrays,
    n_spherical,
    run_d2eri3,
    run_dneri3,
    run_eri3,
    run_xeri3,
)
from test_kernel_geri3 import AUX, BASIS, CLASSES, NUCLEI, _cells, _id, _scale
from tiers import by_l

from felizjueves.eri.density_fit.eri3 import eri3_classes
from felizjueves.eri.density_fit.kernel_eri3 import aux_harmonics
from felizjueves.gradient.kernel_geri3 import build_geri3_kernel, geri3_name
from felizjueves.gradient.kernel_xeri3 import build_xeri3_kernel, xeri3_name
from felizjueves.hessian import host_dneri3, host_eri3
from felizjueves.hessian.kernel_d2eri3 import (
    build_d2eri3_kernel,
    d2eri3_name,
    d2eri3_pair_lane,
)
from felizjueves.hessian.kernel_dneri3 import build_dneri3_kernel, dneri3_name
from felizjueves.reference.boys import boys
from felizjueves.reference.pq import pq

EPS = 2.0 ** -52
TOL = 16 * EPS  # of the twin scale: the module docstring


@cache
def _u(which: str) -> np.ndarray:
    """`[n_sph, n_cart]`: each shell's `aux_harmonics` block on the
    diagonal."""
    b = BASIS if which == "ao" else AUX
    u = np.zeros((n_spherical(b), b.n_ao))
    r = 0
    for sh, c0 in zip(b.shells, b.offsets, strict=True):
        blk = np.array(aux_harmonics(sh.l))
        u[r:r + blk.shape[0], c0:c0 + blk.shape[1]] = blk
        r += blk.shape[0]
    return u


def _gam_sph(seed: int = 7) -> np.ndarray:
    """A random spherical `Gam`, not symmetric in `(m, n)`."""
    return np.random.default_rng(seed).standard_normal(
        (n_spherical(BASIS), n_spherical(BASIS), n_spherical(AUX)))


def _cart(gs: np.ndarray, absolute: bool = False) -> np.ndarray:
    """`Gam_cart[a, b, q] = SUM c[mu][a] c[nu][b] c[m][q] Gam_sph[mu, nu,
    m]`, or the same over `|c|` and `|Gam_sph|`."""
    u, up = _u("ao"), _u("aux")
    if absolute:
        u, up, gs = np.abs(u), np.abs(up), np.abs(gs)
    return np.einsum("ma,nb,pq,mnp->abq", u, u, up, gs, optimize=True)


def _close(got, want, scale: float, what: str) -> None:
    err = float(np.abs(got - want).max())
    print(f"\n{what}: {err / scale / EPS:.2f} eps of the twin")
    assert scale > 0
    assert err <= TOL * scale, f"{what}: {err / scale / EPS:.1f} eps"


def _case(n: int, c) -> object:
    return by_l(c, sum(c) + n, id=_id(c))


# --- d1, contracted: ssgeri3_ -------------------------------------------------


@pytest.mark.parametrize("lowstack", [False, True], ids=["unrolled", "lowstack"])
@pytest.mark.parametrize("cls", [_case(1, c) for c in CLASSES])
def test_ssgeri3_is_geri3_over_the_cartesian_gamma(cls, lowstack) -> None:
    gs = _gam_sph()
    got, ran = run_eri3(BASIS, AUX, NUCLEI, gs, boys=boys, classes={cls},
                        lowstack=lowstack, spherical=True)
    assert ran == (cls,)
    want, _ = run_eri3(BASIS, AUX, NUCLEI, _cart(gs), boys=boys,
                       classes={cls}, lowstack=lowstack)
    scale = _scale(BASIS, AUX, NUCLEI, _cart(gs, absolute=True),
                   _cells(BASIS, AUX, cls))
    _close(got, want, scale, f"{geri3_name(cls, spherical=True)} "
           f"lowstack={lowstack}")


# --- d1, uncontracted: ssxeri3_ ------------------------------------------------


def _x_sph(xc: np.ndarray, absolute: bool = False) -> np.ndarray:
    u, up = _u("ao"), _u("aux")
    if absolute:
        u, up, xc = np.abs(u), np.abs(up), np.abs(xc)
    return np.einsum("ma,nb,pq,kabq->kmnp", u, u, up, xc, optimize=True)


@pytest.mark.parametrize("cls", [_case(1, c) for c in CLASSES])
def test_ssxeri3_is_xeri3_carried_to_the_harmonics(cls) -> None:
    """Every slot of the class's cells within the bound, and only those
    written (`X` starts NaN but on the cells' slots, which the caller
    zeroes, #2535)."""
    owned = _owned(cls)
    nan = np.where(owned, 0.0, np.nan)[None].repeat(3, axis=0)
    got, ran = run_xeri3(BASIS, AUX, NUCLEI, boys=boys, classes={cls},
                         spherical=True, X=nan)
    assert ran == (cls,)
    xc, _ = run_xeri3(BASIS, AUX, NUCLEI, boys=boys, classes={cls})
    want, bound = _x_sph(xc), _x_sph(xc, absolute=True)
    assert np.isnan(got[:, ~owned]).all()
    assert not np.isnan(got[:, owned]).any()
    _close(got[:, owned], want[:, owned], float(bound.max()),
           xeri3_name(cls, spherical=True))


def _owned(cls, aux_shells: range | None = None) -> np.ndarray:
    """`[n_sph, n_sph, n_aux_sph]`: the slots the class's cells own."""
    sh = range(len(AUX.shells)) if aux_shells is None else aux_shells
    so = np.cumsum([0] + [2 * s.l + 1 for s in BASIS.shells])
    sp = np.cumsum([0] + [2 * s.l + 1 for s in AUX.shells])
    base = sp[sh.start] if len(sh) else 0
    out = np.zeros((so[-1], so[-1], sum(2 * AUX.shells[n].l + 1 for n in sh)),
                   dtype=bool)
    for i, j, n in _cells(BASIS, AUX, cls):
        if n not in sh:
            continue
        p = slice(sp[n] - base, sp[n + 1] - base)
        out[so[i]:so[i + 1], so[j]:so[j + 1], p] = True
        out[so[j]:so[j + 1], so[i]:so[i + 1], p] = True
    return out


def test_ssxeri3_over_a_strict_aux_block() -> None:
    """The aux shells 2..3 only (d and f), `aux0` and `n_blk` spherical:
    the block's slots are the full run's columns, every other entry
    untouched."""
    cls, block = (1, 2, 3), range(3, 4)
    sp = np.cumsum([0] + [2 * s.l + 1 for s in AUX.shells])
    n_blk = int(sp[block.stop] - sp[block.start])
    owned = _owned(cls, block)
    assert owned.shape[-1] == n_blk
    nan = np.where(owned, 0.0, np.nan)[None].repeat(3, axis=0)
    got, _ = run_xeri3(BASIS, AUX, NUCLEI, boys=boys, classes={cls},
                       aux_shells=block, spherical=True, X=nan)
    full, _ = run_xeri3(BASIS, AUX, NUCLEI, boys=boys, classes={cls},
                        spherical=True)
    assert np.isnan(got[:, ~owned]).all()
    cols = slice(int(sp[block.start]), int(sp[block.stop]))
    assert np.array_equal(got[:, owned], full[..., cols][:, owned])


@pytest.mark.parametrize("cls", [(1, 2, 3), (2, 2, 1)], ids=_id)
def test_ssxeri3_over_a_row_window(cls) -> None:
    """THE ROW WINDOW (FreeBreakfast#2705): the rows of shells 1..2 alone,
    `X[3, n_row, n_ao, n_blk]` from `row0`, are the whole block's rows bit
    for bit, every other entry untouched; a diagonal class (2, 2) among
    them, whose dB side the window and the diagonal both gate."""
    so = np.cumsum([0] + [2 * s.l + 1 for s in BASIS.shells])
    rows = range(int(so[1]), int(so[3]))
    owned = _owned(cls)[rows.start:rows.stop]
    nan = np.where(owned, 0.0, np.nan)[None].repeat(3, axis=0)
    got, _ = run_xeri3(BASIS, AUX, NUCLEI, boys=boys, classes={cls},
                       spherical=True, X=nan, rows=rows)
    full, _ = run_xeri3(BASIS, AUX, NUCLEI, boys=boys, classes={cls},
                        spherical=True)
    assert owned.any()
    assert np.isnan(got[:, ~owned]).all()
    assert np.array_equal(got[:, owned], full[:, rows.start:rows.stop][:, owned])


# --- d2: ssd2eri3_ -------------------------------------------------------------

D2_CLASSES = [c for c in CLASSES if sum(c) <= 3]


def _d2_scale(gs, cls) -> float:
    return float(np.array(host_eri3.eri3_hessian(
        BASIS, AUX, _cart(gs, absolute=True), NUCLEI, pq=pq,
        cells=_cells(BASIS, AUX, cls), absolute=True)).max())


@pytest.mark.parametrize("cls", [_case(2, c) for c in D2_CLASSES])
def test_ssd2eri3_is_d2eri3_over_the_cartesian_gamma(cls) -> None:
    gs = _gam_sph()
    got, ran = run_d2eri3(BASIS, AUX, NUCLEI, gs, boys=boys, classes={cls},
                          spherical=True)
    assert ran == (cls,)
    want, _ = run_d2eri3(BASIS, AUX, NUCLEI, _cart(gs), boys=boys,
                         classes={cls}, lowstack=True)
    _close(got, want, _d2_scale(gs, cls), d2eri3_name(cls, spherical=True))


@pytest.mark.slow
@pytest.mark.parametrize("variant", [
    {"compact": True}, {"shared": True}, {"compact": True, "span": True}],
    ids=["compact", "shared", "span"])
def test_ssd2eri3_variants_take_the_same_weights(variant) -> None:
    """The low-stack variants move where tables and the tower live, never
    the weights: each spherical variant is the plain spherical kernel to
    rounding (the plain one is bitwise its Cartesian twin's arithmetic
    order but for the weights)."""
    cls, gs = (0, 2, 1), _gam_sph()
    plain, _ = run_d2eri3(BASIS, AUX, NUCLEI, gs, boys=boys, classes={cls},
                          spherical=True)
    got, _ = run_d2eri3(BASIS, AUX, NUCLEI, gs, boys=boys, classes={cls},
                        spherical=True, **variant)
    _close(got, plain, _d2_scale(gs, cls), f"ssd2eri3 {cls} {variant}")


@pytest.mark.parametrize(("cls", "lanes"), [
    ((1, 1, 0), 4), ((1, 1, 1), 2), ((1, 2, 1), 2)],
    ids=["pp|s", "pp|p", "pd|p"])
def test_ssd2eri3_pair_a_lane_takes_the_same_terms(cls, lanes) -> None:
    """A RECORD PAIR A LANE (kernel_d2eri3): at `lanes` a warp the cells
    of that many pairs or more give a lane whole pairs and the rest take
    the per-item items, against the per-item form at the same width. The
    same terms in another order, so the two agree to rounding."""
    assert d2eri3_pair_lane(cls)
    pairs = [(c1 - c0) * (p1 - p0) for c0, c1, p0, p1 in _cell_records(cls)]
    assert min(pairs) < lanes <= max(pairs)
    gs = _gam_sph()
    paired, _ = run_d2eri3(BASIS, AUX, NUCLEI, gs, boys=boys, classes={cls},
                           spherical=True, lanes=lanes)
    items, _ = run_d2eri3(BASIS, AUX, NUCLEI, gs, boys=boys, classes={cls},
                          spherical=True, lanes=lanes, pair_lane=False)
    _close(paired, items, _d2_scale(gs, cls), f"ssd2eri3 {cls} pair a lane")


def test_the_pair_lane_classes() -> None:
    """Every class but `la = 0 < lb` takes a record pair a lane."""
    assert [c for c in CLASSES if not d2eri3_pair_lane(c)] == [
        c for c in CLASSES if c[0] == 0 < c[1]]


def _cell_records(cls) -> list[tuple[int, int, int, int]]:
    """Each cell of `cls`: its bra and aux record ranges."""
    (c,) = [c for c in eri3_classes(BASIS, AUX) if (c.la, c.lb, c.lP) == cls]
    a = eri3_arrays(c, BASIS, AUX, NUCLEI)
    return [(int(a["ab_rec0"][i]), int(a["ab_rec1"][i]),
             int(a["p_rec0"][i]), int(a["p_rec1"][i]))
            for i in range(c.n_cell)]


# --- d3, d4: ssd3eri3_ / ssd4eri3_ ---------------------------------------------

SCOPE = {3: 3, 4: 2}  # test_kernel_dneri3.py's
DN_CASES = [by_l((n, c), sum(c) + n, id=f"d{n}-{_id(c)}")
            for n in (3, 4) for c in CLASSES if sum(c) <= SCOPE[n]
            and max(c) >= 1]


@pytest.mark.parametrize("case", DN_CASES)
def test_ssdneri3_is_dneri3_over_the_cartesian_gamma(case) -> None:
    n, cls = case
    gs = _gam_sph()
    got, ran = run_dneri3(BASIS, AUX, NUCLEI, gs, n, boys=boys,
                          classes={cls}, spherical=True)
    assert ran == (cls,)
    want, _ = run_dneri3(BASIS, AUX, NUCLEI, _cart(gs), n, boys=boys,
                         classes={cls})
    scale = float(np.array(host_dneri3.eri3_derivative(
        BASIS, AUX, _cart(gs, absolute=True), NUCLEI, n, pq=pq,
        cells=_cells(BASIS, AUX, cls), absolute=True)).max())
    _close(got, want, scale, dneri3_name((n, *cls), spherical=True))


# --- the kernels' shape --------------------------------------------------------


def test_the_names() -> None:
    assert geri3_name((0, 2, 3), spherical=True) == "ssgeri3_023"
    assert xeri3_name((0, 2, 3), spherical=True) == "ssxeri3_023"
    assert d2eri3_name((0, 2, 3), spherical=True) == "ssd2eri3_023"
    assert dneri3_name((3, 0, 2, 3), spherical=True) == "ssd3eri3_023"
    assert dneri3_name((4, 3, 3, 6), spherical=True) == "ssd4eri3_336"
    assert build_xeri3_kernel((1, 2, 3), spherical=True).name == "ssxeri3_123"
    assert (build_d2eri3_kernel((1, 2, 3), spherical=True).name
            == "ssd2eri3_123")
    assert (build_dneri3_kernel((3, 1, 2, 3), spherical=True).name
            == "ssd3eri3_123")


def test_the_spherical_d2_is_the_low_stack_form_alone() -> None:
    with pytest.raises(ValueError, match="low-stack form's alone"):
        build_d2eri3_kernel((0, 0, 0), lowstack=False, spherical=True)


def test_the_tables_are_named_after_the_kernel() -> None:
    """Two spherical units of one library must not share a table name,
    whichever memory the tables live in (#766)."""
    for k in (build_geri3_kernel((2, 3, 4), lowstack=True, spherical=True),
              build_xeri3_kernel((2, 3, 4), spherical=True),
              build_d2eri3_kernel((2, 3, 4), spherical=True),
              build_dneri3_kernel((3, 2, 3, 4), spherical=True)):
        sc = [c.name for c in k.consts if "_sc" in c.name]
        assert sc and all(c.startswith(k.name + "_sc") for c in sc), k.name
        assert all(c.global_memory for c in k.consts), k.name


def test_s_and_p_need_no_tables() -> None:
    """At s and p the tables are the identity, read straight: no CSR
    table in a unit whose shells are all s or p."""
    for k in (build_xeri3_kernel((0, 1, 1), spherical=True),
              build_d2eri3_kernel((1, 1, 0), spherical=True),
              build_dneri3_kernel((3, 0, 1, 1), spherical=True)):
        assert not [c for c in k.consts if "_sc" in c.name], k.name


# --- d1, several densities: ssgeri3_..._d{max_dens} ---------------------------

DENS_CLASSES = [(0, 0, 0), (1, 1, 0), (0, 2, 1), (1, 2, 1), (2, 2, 0)]


@pytest.mark.parametrize("n_dens", [1, 2, 3], ids=lambda n: f"n{n}")
@pytest.mark.parametrize("cls", [_case(1, c) for c in DENS_CLASSES])
def test_ssgeri3_over_several_densities_is_each_density_alone(
        cls, n_dens) -> None:
    """SEVERAL DENSITIES (#2773): one launch of the `max_dens = 3` kernel
    at `n_dens` densities is, BITWISE, `n_dens` launches of the
    one-density low-stack kernel, `G[d]` from `M[d]` alone: each density's
    terms are the same products in the same order, only the derivative
    sums shared. `n_dens` below the cap leaves the rest unread and
    unwritten (the `G` slabs past it are not passed)."""
    gs = [_gam_sph(seed) for seed in range(7, 7 + n_dens)]
    got, ran = run_eri3(BASIS, AUX, NUCLEI, np.stack(gs), boys=boys,
                        classes={cls}, spherical=True, max_dens=3)
    assert ran == (cls,)
    assert got.shape == (n_dens, len(NUCLEI), 3)
    for d, g in enumerate(gs):
        want, _ = run_eri3(BASIS, AUX, NUCLEI, g, boys=boys, classes={cls},
                           lowstack=True, spherical=True)
        assert np.array_equal(got[d], want), (d, np.abs(got[d] - want).max())
        assert np.abs(want).max() > 0


def test_several_densities_shape() -> None:
    """The name, the `n_dens` parameter after `n_atom`, the forms that
    refuse it, and `max_dens = 1` the one-density kernel unchanged."""
    k = build_geri3_kernel((1, 2, 3), spherical=True, max_dens=6)
    assert k.name == "ssgeri3_123_d6"
    names = [p.name for p in k.params]
    assert names[names.index("n_atom") + 1] == "n_dens"
    assert geri3_name((0, 0, 0), spherical=True, max_dens=1) == "ssgeri3_000"
    one = build_geri3_kernel((1, 2, 3), spherical=True, max_dens=1)
    assert one == build_geri3_kernel((1, 2, 3), spherical=True)
    for bad in ({"spherical": False}, {"lowstack": False},
                {"compact": True, "shared": True}):
        args = {"spherical": True, **bad}
        with pytest.raises(ValueError, match="several densities"):
            build_geri3_kernel((1, 1, 1), max_dens=2, **args)
    with pytest.raises(ValueError, match="at least 1"):
        build_geri3_kernel((1, 1, 1), spherical=True, max_dens=0)


# --- d2, several densities: ssd2eri3_..._d{max_dens} --------------------------

D2_DENS_CLASSES = [(0, 0, 0), (1, 1, 0), (0, 2, 1), (1, 1, 1)]


def _each_alone(cls, gs, got, what: str, **form) -> None:
    """Each density's slab of a several-density launch against the
    one-density spherical kernel over that density alone, in the same
    form, to the module's bound of its twin scale."""
    assert got.shape == (len(gs), len(NUCLEI), 3, len(NUCLEI), 3)
    for d, g in enumerate(gs):
        want, _ = run_d2eri3(BASIS, AUX, NUCLEI, g, boys=boys,
                             classes={cls}, spherical=True, **form)
        assert np.abs(want).max() > 0
        _close(got[d], want, _d2_scale(g, cls), f"{what} density {d}")


@pytest.mark.parametrize("n_dens", [1, 2, 3], ids=lambda n: f"n{n}")
@pytest.mark.parametrize("cls", [_case(2, c) for c in D2_DENS_CLASSES])
def test_ssd2eri3_over_several_densities_is_each_density_alone(
        cls, n_dens) -> None:
    """SEVERAL DENSITIES (kernel_d2eri3, #792): one launch of the
    `max_dens = 3` kernel at `n_dens` densities is `n_dens` launches of
    the one-density kernel, `H[d]` from `M[d]` alone, to rounding: the
    element's contractions are formed once and each density's weight
    scales their sum. `n_dens` below the cap leaves the rest unread and
    unwritten (the slabs past it are not passed)."""
    gs = np.stack([_gam_sph(seed) for seed in range(7, 7 + n_dens)])
    got, ran = run_d2eri3(BASIS, AUX, NUCLEI, gs, boys=boys, classes={cls},
                          spherical=True, max_dens=3)
    assert ran == (cls,)
    _each_alone(cls, gs, got, d2eri3_name(cls, spherical=True, max_dens=3))


@pytest.mark.slow
@pytest.mark.parametrize("variant", [
    {"compact": True}, {"compact": True, "shared": True},
    {"compact": True, "span": True}, {"pair_lane": False}],
    ids=["compact", "shared", "span", "per_item"])
def test_ssd2eri3_variants_over_several_densities(variant) -> None:
    """Every low-stack variant shares the element's body, so each takes
    several densities: two densities a launch at (sd|p), each against the
    one-density kernel of the same variant."""
    cls = (0, 2, 1)
    gs = np.stack([_gam_sph(seed) for seed in (7, 8)])
    got, _ = run_d2eri3(BASIS, AUX, NUCLEI, gs, boys=boys, classes={cls},
                        spherical=True, max_dens=2, **variant)
    _each_alone(cls, gs, got, f"ssd2eri3 {cls} {variant}", **variant)


def test_ssd2eri3_a_record_pair_a_lane_over_several_densities() -> None:
    """A RECORD PAIR A LANE over several densities: at two lanes a warp
    (pd|p)'s cells take both paths, each density against the one-density
    kernel at the same width."""
    cls = (1, 2, 1)
    gs = np.stack([_gam_sph(seed) for seed in (7, 8)])
    got, _ = run_d2eri3(BASIS, AUX, NUCLEI, gs, boys=boys, classes={cls},
                        spherical=True, lanes=2, max_dens=2)
    _each_alone(cls, gs, got, f"ssd2eri3 {cls} pair a lane", lanes=2)


def test_several_densities_d2_shape() -> None:
    """The name, the `n_dens` parameter after `n_atom`, the Cartesian
    input refusing it, and `max_dens = 1` the one-density kernel
    unchanged."""
    k = build_d2eri3_kernel((1, 2, 3), spherical=True, max_dens=4)
    assert k.name == "ssd2eri3_123_d4"
    names = [p.name for p in k.params]
    assert names[names.index("n_atom") + 1] == "n_dens"
    assert d2eri3_name((0, 0, 0), spherical=True, max_dens=1) == "ssd2eri3_000"
    for form in ({}, {"compact": True}, {"compact": True, "span": True},
                 {"compact": True, "shared": True}):
        one = build_d2eri3_kernel((1, 2, 3), spherical=True, max_dens=1,
                                  **form)
        assert one == build_d2eri3_kernel((1, 2, 3), spherical=True, **form)
    with pytest.raises(ValueError, match="several densities"):
        build_d2eri3_kernel((1, 1, 1), max_dens=2)
    with pytest.raises(ValueError, match="at least 1"):
        build_d2eri3_kernel((1, 1, 1), spherical=True, max_dens=0)
