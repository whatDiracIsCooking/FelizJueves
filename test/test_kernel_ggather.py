"""`kernel_ggather`: the Gamma-gather (#798, #795 part 3), interpreted.

THE WITNESS is `gradient.host_gather.gather_gradient`, defined from the
slab (every element of the range, its term at the oriented target, carried
to a four-index weight) and not from the tasks: no shell pair, task, role
or ownership rule of `packed.scatter_classes` is consulted, and it
differentiates all four centres where the kernel takes the fourth by
translational invariance. So the kernel's staging, its reads of `Gam` at
`sxeri_`'s places under `sxeri_`'s guard, and its invariance rule are all
checked, not restated. The host is held to central differences of the
energy it differentiates (`eri.eri_block`, itself held to libcint) and to
libcint's `int2e_ip1_cart` directly.

- PER CLASS AND PASS: one launch of every class the pass stages over a
  two-atom s, p, d basis (one s contracted, so a task has several record
  pairs), each of the three terms of `packed.G_PASSES` (Coulomb, the two
  exchange orders) at a scale, against the host restricted to the class's
  integrals (`host_gather.in_class`): every staged class with `la + lb +
  lc + ld <= 4` (`slow` above `L + 1 = FAST_L_MAX` by `tiers.by_l`), over
  the whole slab and over a row range that cuts the triangle.
- g (`slow`): (ss|sg), (sg|sg) and (ps|pg) on an s, p, g basis.
- THE HOST: central differences of `SUM W (mn|ls)` at s, p, d
  (`slow`), and translational invariance.
- LIBCINT (`oracle`, `slow`): `int2e_ip1_cart` contracted with the host's
  Cartesian weight at (sg|sg), all four centres, gate 1e-12 of `max|G|`
  (#795).

ROUND-OFF: `|G_kernel - G_host| <= TOL scale`, `TOL = 16 eps`, `scale` the
host's `absolute=True` twin summed over the four centre positions and the
atoms (per axis, its max): the kernel's `gD = -(gA + gB + gC)` carries the
other three centres' round-off onto D's atom, so the scale is the whole
twin, not one atom's.
"""

from __future__ import annotations

from functools import cache

import numpy as np
import pytest
from tiers import by_l

from felizjueves.ao.shell import Basis, Shell
from felizjueves.eri.density_fit.kernel_eri3 import aux_harmonics
from felizjueves.eri.full_eri.packed import (
    G_PASSES,
    TERMS,
    n_functions,
    pair_index,
    row_range,
    scatter_classes,
)
from felizjueves.gradient import host_gather as hg
from felizjueves.gradient.kernel_ggather import (
    PARAMS,
    build_gather_kernel,
    gather_name,
    gather_pq_spec,
    launch_shape,
)
from felizjueves.ir import AtomicAdd, Intent, WarpReduce, walk
from felizjueves.ir.interp import Interpreter, Launch
from felizjueves.reference.boys import boys
from felizjueves.reference.pq import one_centre

EPS = 2.0 ** -52
TOL = 16 * EPS
WITNESS_TOL = 1e-12

_A, _B = (0.0, 0.1, -0.2), (1.4, -0.3, 0.5)
NUCLEI = ((1.0, _A), (2.0, _B))


def _basis(spec: list[tuple[int, tuple, tuple, tuple]]) -> Basis:
    return Basis(tuple(Shell(l, at, e, c) for l, at, e, c in spec))  # noqa: E741


SPD = _basis([(0, _A, (1.1, 0.4), (0.7, 0.5)), (2, _A, (0.6,), (1.0,)),
              (1, _B, (0.7,), (1.0,)), (0, _B, (0.9,), (1.0,)),
              (2, _B, (0.8,), (1.0,)), (1, _A, (0.5,), (1.0,))])
SPG = _basis([(0, _A, (1.1,), (1.0,)), (1, _A, (0.7,), (1.0,)),
              (0, _B, (0.9,), (1.0,)), (4, _B, (0.55,), (1.0,))])
CASES = {"spd": SPD, "spg": SPG}
SCALE = {"mn|ls": 1.0, "ml|ns": -0.25, "ms|nl": -0.25}


@cache
def _gam(name: str, rows) -> np.ndarray:
    _, n_row, n_col = row_range(CASES[name], rows, True)
    return np.random.default_rng(3 + n_row).standard_normal((n_row, n_col))


def _int_arrays(c, basis: Basis) -> dict[str, np.ndarray]:
    raw = {**c.arrays(), **hg.gather_arrays(c, basis, NUCLEI),
           "brec0": list(c.bra.rec0), "brec1": list(c.bra.rec1),
           "krec0": list(c.ket.rec0), "krec1": list(c.ket.rec1)}
    ints = ("off", "atom", "task", "brec", "krec")
    return {k: np.array(v, dtype=np.int32 if k.startswith(ints)
                        else np.float64) for k, v in raw.items()}


def _launch(name: str, term: str, c, rows, lanes: int = 4) -> np.ndarray:
    """One class's gather launch over its pass's staging."""
    basis = CASES[name]
    r0, n_row, n_col = row_range(basis, rows, True)
    _, ns = n_functions(basis, True)
    grid, block = launch_shape(c.n_task, lanes)
    return Interpreter(build_gather_kernel(c.am),
                       launch=Launch(grid, block, lanes), boys=boys).run(
        n_task=c.n_task, n_brec=c.bra.n_rec, n_krec=c.ket.n_rec,
        n_bpair=c.bra.n_pair, n_kpair=c.ket.n_pair, n_ao=ns, row0=r0,
        n_row=n_row, n_col=n_col, n_atom=len(NUCLEI), scale=SCALE[term],
        pidx=np.array(pair_index(ns), np.int32), Gam=_gam(name, rows),
        G=np.zeros((len(NUCLEI), 3)), **_int_arrays(c, basis))["G"]


def _host(name: str, term: str, rows, am, *, absolute: bool = False):
    return hg.gather_gradient(
        CASES[name], NUCLEI, term, _gam(name, rows), rows, SCALE[term],
        one_centre=one_centre, harmonics=aux_harmonics, absolute=absolute,
        am=am)


def _check(name: str, term: str, rows, am) -> None:
    (c,) = [c for c in scatter_classes(CASES[name], term, rows, True)
            if c.am == am]
    got = _launch(name, term, c, rows)
    want = _host(name, term, rows, am)
    scale = float(_host(name, term, rows, am, absolute=True).sum(
        axis=(0, 1)).max())
    assert scale > 0.0
    err = float(np.abs(got - want).max())
    assert err <= TOL * scale, f"{am} {term}: {err / scale / EPS:.2f} eps"


def _staged(name: str, rows=None) -> list[tuple[int, int, int, int]]:
    return sorted({c.am for t in TERMS
                   for c in scatter_classes(CASES[name], t, rows, True)})


SPD_CLASSES = [am for am in _staged("spd") if sum(am) <= 4]
RANGE = (20, 120)  # of SPD's 171 packed rows: cuts the triangle twice


def test_the_spd_basis_stages_every_class_through_l_4() -> None:
    pairs = [(a, b) for a in range(3) for b in range(a, 3)]
    want = {frozenset((p, q)) for p in pairs for q in pairs
            if sum(p) + sum(q) <= 4}
    got = [frozenset((am[:2], am[2:])) for am in SPD_CLASSES]
    assert len(got) == len(set(got)) and set(got) == want
    assert row_range(SPD, None, True)[1] == 171


def _id(am, term: str) -> str:
    return "".join(map(str, am)) + "-" + {"mn|ls": "J", "ml|ns": "KL",
                                          "ms|nl": "KS"}[term]


@pytest.mark.parametrize("case", [
    by_l((am, t), sum(am) + 1, id=_id(am, t))
    for am in SPD_CLASSES for t in TERMS])
def test_each_class_is_the_host_over_the_whole_slab(case) -> None:
    am, term = case
    _check("spd", term, None, am)


@pytest.mark.parametrize("case", [
    by_l((am, t), sum(am) + 1, id=_id(am, t))
    for am in SPD_CLASSES if sum(am) <= 3 for t in TERMS])
def test_each_class_is_the_host_over_a_row_range(case) -> None:
    am, term = case
    if am not in _staged("spd", RANGE):
        pytest.skip(f"{am} has no task in rows {RANGE}")
    _check("spd", term, RANGE, am)


@pytest.mark.slow
@pytest.mark.parametrize("case", [
    ((0, 0, 0, 4), "mn|ls"), ((0, 4, 0, 4), "ml|ns"),
    ((0, 1, 1, 4), "ms|nl")], ids=lambda c: _id(*c))
def test_a_g_class_is_the_host(case) -> None:
    am, term = case
    _check("spg", term, None, am)


def test_the_passes_are_the_whole_functional_at_s_and_p() -> None:
    """Every class of every G pass into one G: the host's whole gradient
    of `SUM Gam . G_slab` over an s, p basis, translationally invariant."""
    basis = _basis([(0, _A, (1.1, 0.4), (0.7, 0.5)), (1, _A, (0.6,), (1.0,)),
                    (1, _B, (0.7,), (1.0,)), (0, _B, (0.9,), (1.0,))])
    CASES["sp"] = basis
    try:
        got, want, scale = np.zeros((2, 3)), np.zeros((2, 3)), 0.0
        for p in G_PASSES:
            assert SCALE[p.term] == p.scale
            for c in scatter_classes(basis, p.term, None, True):
                got += _launch("sp", p.term, c, None)
            want += _host("sp", p.term, None, None)
            scale += float(_host("sp", p.term, None, None,
                                 absolute=True).sum(axis=(0, 1)).max())
        assert np.abs(got - want).max() <= TOL * scale
        assert np.abs(got.sum(axis=0)).max() <= TOL * scale
    finally:
        del CASES["sp"]


def test_lanes_change_only_the_reduction_order() -> None:
    am, term = (0, 1, 0, 2), "ml|ns"
    (c,) = [c for c in scatter_classes(SPD, term, None, True) if c.am == am]
    one, many = (_launch("spd", term, c, None, n) for n in (1, 32))
    scale = float(np.abs(one).max())
    assert np.abs(one - many).max() <= TOL * scale


def test_the_kernel_names_itself_and_its_contract() -> None:
    k = build_gather_kernel((1, 2, 3, 4))
    assert k.name == "gsxeri_1234" == gather_name((1, 2, 3, 4))
    assert tuple(p.name for p in k.params) == PARAMS
    intents = {p.name: p.intent for p in k.params}
    assert intents["G"] is Intent.OUT and intents["Gam"] is not Intent.OUT
    adds = [s for s in walk(k.body) if isinstance(s, AtomicAdd)]
    assert len(adds) == 12 and all(a.dst.array == "G" for a in adds)
    assert sum(isinstance(s, WarpReduce) for s in walk(k.body)) == 12
    assert gather_pq_spec(1, 2, 3, 4).am == (2, 2, 3, 4)
    for bad in ((1, 0, 0, 0), (0, 0, 2, 1)):
        with pytest.raises(ValueError, match="la <= lb"):
            build_gather_kernel(bad)


# ---------------------------------------------------------------------------
# The host held: central differences, invariance (`slow`)
# ---------------------------------------------------------------------------


@pytest.mark.slow
@pytest.mark.parametrize("term", TERMS)
def test_the_host_is_central_differences_of_its_energy(term) -> None:
    """`E(R) = SUM Wc[a, b, c, d] (ab|cd)` by `eri.eri_block` (held to
    libcint, test_ao_eri.py) at displaced nuclei; step 1e-5, gate 1e-7 of
    `max|G|` (the difference's truncation, not the round-off)."""
    from felizjueves.eri.eri import eri_block
    from felizjueves.reference.pq import pq

    spec = [(0, 0, (1.1, 0.4), (0.7, 0.5)), (2, 0, (0.6,), (1.3,)),
            (1, 1, (0.7,), (1.2,)), (0, 1, (0.9,), (1.0,))]

    def basis_at(c: list[tuple]) -> Basis:
        return _basis([(l, c[a], e, w) for l, a, e, w in spec])  # noqa: E741

    base = basis_at([_A, _B])
    _, n_row, n_col = row_range(base, None, True)
    gam = np.random.default_rng(3).standard_normal((n_row, n_col))

    def energy(b: Basis) -> float:
        Wc = hg.cartesian_weights(b, hg.target_weights(b, term, gam, None,
                                                       0.7),
                                  harmonics=aux_harmonics)
        sh, off = b.shells, b.offsets
        E = 0.0
        for q in np.ndindex(*(len(sh),) * 4):
            w = Wc[tuple(slice(off[x], off[x] + sh[x].n_cart) for x in q)]
            blk = np.array(eri_block((sh[q[0]], sh[q[1]]),
                                     (sh[q[2]], sh[q[3]]), pq=pq))
            E += float(np.sum(blk.reshape(w.shape) * w))
        return E

    G = hg.gather_gradient(base, NUCLEI, term, gam, None, 0.7,
                           one_centre=one_centre, harmonics=aux_harmonics)
    h = 1e-5
    fd = np.zeros((2, 3))
    for at in range(2):
        for k in range(3):
            plus, minus = [list(_A), list(_B)], [list(_A), list(_B)]
            plus[at][k] += h
            minus[at][k] -= h
            fd[at, k] = (energy(basis_at([tuple(x) for x in plus]))
                         - energy(basis_at([tuple(x) for x in minus]))
                         ) / (2 * h)
    assert np.abs(G - fd).max() <= 1e-7 * np.abs(G).max()
    assert np.abs(G.sum(axis=0)).max() <= 1e-13 * np.abs(G).max()


# ---------------------------------------------------------------------------
# libcint's witness at g (`oracle`: PySCF at run time)
# ---------------------------------------------------------------------------


@cache
def _libcint_spg():
    """SPG in PySCF, Cartesian; `int2e_ip1_cart` (`ip[k, a, b, c, d] =
    (nabla_k a b|c d)`, an electron derivative: minus the centre's)."""
    gto = pytest.importorskip("pyscf.gto")
    from oracle import basis as ob
    mol = gto.M(atom=f"H1 {_A[0]} {_A[1]} {_A[2]}; H2 {_B[0]} {_B[1]} "
                     f"{_B[2]}", unit="bohr",
                basis={"H1": [[0, [1.1, 1.0]], [1, [0.7, 1.0]]],
                       "H2": [[4, [0.55, 1.0]], [0, [0.9, 1.0]]]},
                cart=True, verbose=0)
    basis = ob.from_mole(mol)
    assert [s.l for s in basis.shells] == [s.l for s in SPG.shells]
    ip = mol.intor("int2e_ip1_cart", comp=3)
    nao = int(mol.nao_nr())
    return basis, ip.reshape(3, nao, nao, nao, nao), mol


@pytest.mark.oracle
@pytest.mark.slow
def test_a_g_class_is_libcints_int2e_ip1() -> None:
    """THE LIBCINT WITNESS (#795): the (sg|sg) gather of the first exchange
    pass, kernel against `-SUM Wc ip1` on all four centres -- `d/dA (ab|cd)
    = -ip1[a, b, c, d]`, `d/dB = -ip1[b, a, c, d]`, `d/dC = -ip1[c, d, a,
    b]`, `d/dD = -ip1[d, c, a, b]` -- over the class's integrals, the
    weight the host's (`cartesian_weights` of `target_weights`), within
    `WITNESS_TOL` of `max|G|`."""
    basis, ip, mol = _libcint_spg()
    am, term = (0, 4, 0, 4), "ml|ns"
    assert row_range(basis, None, True) == row_range(SPG, None, True)
    Wc = hg.cartesian_weights(basis, hg.target_weights(
        basis, term, _gam("spg", None), None, SCALE[term]),
        harmonics=aux_harmonics)
    sh, off = basis.shells, basis.offsets
    keep = np.zeros_like(Wc)
    for q in np.ndindex(*(len(sh),) * 4):
        if hg.in_class([sh[x].l for x in q], am):
            sl = tuple(slice(off[x], off[x] + sh[x].n_cart) for x in q)
            keep[sl] = Wc[sl]
    fn_atom = np.concatenate([[mol.bas_atom(i)] * sh[i].n_cart
                              for i in range(len(sh))])
    want = np.zeros((2, 3))
    for k in range(3):
        for pos, perm in enumerate(("abcd", "bacd", "cdab", "dcab")):
            g = -np.einsum(f"{perm},abcd->" + "abcd"[pos], ip[k], keep)
            np.add.at(want[:, k], fn_atom, g)
    CASES["spg_libcint"] = basis
    try:
        (c,) = [c for c in scatter_classes(basis, term, None, True)
                if c.am == am]
        got = _launch("spg_libcint", term, c, None)
    finally:
        del CASES["spg_libcint"]
    scale = float(np.abs(want).max())
    assert scale > 0.0
    err = float(np.abs(got - want).max())
    assert err <= WITNESS_TOL * scale, f"{err / scale:.2e} of max|G|"


# ---------------------------------------------------------------------------
# THE J GRADIENT, OPTION (b) (#796): the gather over a density
# ---------------------------------------------------------------------------


def _ds(name: str) -> np.ndarray:
    _, ns = n_functions(CASES[name], True)
    X = np.random.default_rng(17).standard_normal((ns, ns))
    return X @ X.T / ns


def _j_slab(name: str) -> np.ndarray:
    """The Coulomb pass's weight of `E_J = 1/2 SUM D D (mn|ls)` as a whole
    slab: `f_mn f_ls D_mn D_ls`, halved on the diagonal."""
    Ds = _ds(name)
    _, ns = n_functions(CASES[name], True)
    pidx = pair_index(ns)
    pairs = {pidx[m][n]: (m, n) for m in range(ns) for n in range(m + 1)}
    n_pp = len(pairs)
    gam = np.zeros((n_pp, n_pp))
    for pr in range(n_pp):
        m, n = pairs[pr]
        for pc in range(pr + 1):
            l_, s = pairs[pc]
            w = Ds[m, n] * Ds[l_, s] * (1 + (n < m)) * (1 + (s < l_))
            gam[pr, pc] = w * (0.5 if pr == pc else 1.0)
    return gam


def _j_launch(name: str, c) -> np.ndarray:
    basis = CASES[name]
    _, ns = n_functions(basis, True)
    grid, block = launch_shape(c.n_task, 4)
    n_pp = ns * (ns + 1) // 2
    return Interpreter(build_gather_kernel(c.am, density=True),
                       launch=Launch(grid, block, 4), boys=boys).run(
        n_task=c.n_task, n_brec=c.bra.n_rec, n_krec=c.ket.n_rec,
        n_bpair=c.bra.n_pair, n_kpair=c.ket.n_pair, n_ao=ns, row0=0,
        n_row=n_pp, n_col=n_pp, n_atom=len(NUCLEI), scale=1.0,
        pidx=np.array(pair_index(ns), np.int32), M=_ds(name),
        G=np.zeros((len(NUCLEI), 3)), **_int_arrays(c, basis))["G"]


@pytest.mark.parametrize("am", [
    by_l(am, sum(am) + 1, id="".join(map(str, am)))
    for am in SPD_CLASSES if sum(am) <= 3])
def test_option_b_is_the_gather_over_the_j_weight(am) -> None:
    """Each class of `gjb_` against the host gather over the slab of the J
    weight (16 eps of its twin): the weight formed in the kernel from `M`
    is the slab's, place by place."""
    (c,) = [c for c in scatter_classes(SPD, "mn|ls", None, True)
            if c.am == am]
    gam = _j_slab("spd")
    got = _j_launch("spd", c)
    kw = dict(one_centre=one_centre, harmonics=aux_harmonics, am=am)
    want = hg.gather_gradient(SPD, NUCLEI, "mn|ls", gam, None, 1.0, **kw)
    scale = float(hg.gather_gradient(SPD, NUCLEI, "mn|ls", gam, None, 1.0,
                                     absolute=True, **kw).sum(
        axis=(0, 1)).max())
    assert scale > 0.0
    assert np.abs(got - want).max() <= TOL * scale


@pytest.mark.slow
def test_option_b_is_the_coulomb_gradient_over_every_class() -> None:
    """Every class of the s, p, d basis into one `G`: `host.coulomb_gradient`
    (the bra-only option (a)'s host, over `Cᵀ Ds C`), within 1e-13 of
    `max|G|`, and `SUM_A G = 0`."""
    from felizjueves.gradient import host

    basis = SPD
    Ds = _ds("spd")
    C = _cart_of(basis)
    Dc = C.T @ Ds @ C
    Dc = (Dc + Dc.T) / 2
    got = sum(_j_launch("spd", c)
              for c in scatter_classes(basis, "mn|ls", None, True))
    want = np.array(host.coulomb_gradient(
        basis, Dc.tolist(), NUCLEI, one_centre=one_centre))
    assert np.abs(got - want).max() <= 1e-13 * np.abs(want).max()
    assert np.abs(got.sum(axis=0)).max() <= 1e-13 * np.abs(want).max()


def _cart_of(basis: Basis) -> np.ndarray:
    """The block-diagonal `C[n_sph, n_cart]` of `aux_harmonics`."""
    rows = [np.array(aux_harmonics(s.l)) if s.l > 1
            else np.eye(s.n_cart) for s in basis.shells]
    out = np.zeros((sum(r.shape[0] for r in rows),
                    sum(r.shape[1] for r in rows)))
    i = j = 0
    for r in rows:
        out[i:i + r.shape[0], j:j + r.shape[1]] = r
        i += r.shape[0]
        j += r.shape[1]
    return out


def test_option_b_names_itself_and_takes_the_density() -> None:
    from felizjueves.gradient.kernel_ggather import PARAMS_J

    k = build_gather_kernel((0, 1, 2, 3), density=True)
    assert k.name == "gjb_0123" == gather_name((0, 1, 2, 3), density=True)
    assert tuple(p.name for p in k.params) == PARAMS_J
    assert PARAMS_J[-2:] == ("M", "G") and "Gam" not in PARAMS_J
