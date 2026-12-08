"""`kernel_gjab`'s SPHERICAL INPUT and SEVERAL DENSITIES, and `kernel_dq`'s
spherical density (#795), interpreted.

THE WITNESSES:

- THE CARTESIAN KERNEL over the Cartesian density `M = Cᵀ Ms C`, shell
  block by shell block (`C[mu, i] = aux_harmonics(l)[mu][i]`), the
  spherical forms' own reduction: `ssgjab_` against the low-stack `gjab_`,
  `dq_*_sph` against `dq_*_ao`, on synthetic records (every kernel here is
  linear in its density and reads the geometry only through its records, so
  random records, densities and `Jp` rows exercise every term). Every class
  through (gg). At s and p the transform is the identity and the forms are
  the Cartesian text's arithmetic: `==`.
- SEVERAL DENSITIES: `ssgjab_..._d{N}`'s `G[d]` is the one-density
  `ssgjab_`'s over `M[d]` and `Jp[d]`, `==`, at `n_dens` of 1, `N - 1`
  and `N`, every array sized by `n_dens` (so the interpreter's bounds
  checks see any read or write of a density past it).
- THE HOST: `gradient.host.coulomb_gradient` over the Cartesian `Cᵀ Ds C`,
  per bra class of a basis with s, p, d and g shells, against `ssgjab_`
  over the spherical `Ds` and the host's `J_p` -- every bra class with
  `la + lb <= 2` against kets through `lc + ld = 2` (so every quartet with
  `la + lb + lc + ld <= 4`) and the g classes (sg), (pg) and (gg) against
  every ket of the g basis (`slow`).

ROUND-OFF. Against the Cartesian kernel: `|G_sph - G_cart| <= TOL scale`,
`scale` the Cartesian kernel's `max |G|` over `|C|ᵀ |Ms| |C|` and `|Jp|`,
`TOL = 16 eps`. Against the host: `test_kernel_gjab.py`'s split-centre
scale and its `TOL`, the host run over the same Cartesian density.
"""

from __future__ import annotations

from functools import cache

import numpy as np
import pytest
from test_kernel_gjab import _arrays
from tiers import by_l

from felizjueves.ao.shell import Basis, Shell
from felizjueves.eri.density_fit.kernel_eri3 import aux_harmonics
from felizjueves.eri.j_coulomb.kernel_dq import build_dq_kernel, dq_shape
from felizjueves.eri.j_coulomb.kernel_dq import launch_shape as dq_launch
from felizjueves.gradient import host
from felizjueves.gradient.kernel_gjab import (
    build_gjab_kernel,
    gjab_name,
    launch_shape,
    n_p1,
)
from felizjueves.ir import Var
from felizjueves.ir.interp import Interpreter, Launch
from felizjueves.mmd import e_fragment as ef
from felizjueves.reference.pq import one_centre

EPS = 2.0 ** -52
TOL = 16 * EPS
LMAX = 4
PAIR_CLASSES = [(a, b) for a in range(LMAX + 1) for b in range(a, LMAX + 1)]


# ---------------------------------------------------------------------------
# The transform
# ---------------------------------------------------------------------------


def _C(l: int) -> np.ndarray:  # noqa: E741
    return np.array(aux_harmonics(l))


def _layout(ls: list[int]) -> tuple[list[int], list[int], int, int]:
    """Cartesian and spherical first functions of each shell, and both
    widths."""
    oc, os_, nc, ns = [], [], 0, 0
    for l in ls:  # noqa: E741
        oc.append(nc)
        os_.append(ns)
        nc += len(ef.cartesians(l))
        ns += 2 * l + 1
    return oc, os_, nc, ns


def _to_cart(ls: list[int], Ms: np.ndarray) -> np.ndarray:
    """`Cᵀ Ms C`, shell block by shell block (the leading axes kept)."""
    oc, os_, nc, _ = _layout(ls)
    out = np.zeros((*Ms.shape[:-2], nc, nc))
    for i, li in enumerate(ls):
        for j, lj in enumerate(ls):
            blk = Ms[..., os_[i]:os_[i] + 2 * li + 1,
                     os_[j]:os_[j] + 2 * lj + 1]
            out[..., oc[i]:oc[i] + len(ef.cartesians(li)),
                oc[j]:oc[j] + len(ef.cartesians(lj))] = (
                _C(li).T @ blk @ _C(lj))
    return out


def _abs_cart(ls: list[int], Ms: np.ndarray) -> np.ndarray:
    oc, os_, nc, _ = _layout(ls)
    out = np.zeros((*Ms.shape[:-2], nc, nc))
    for i, li in enumerate(ls):
        for j, lj in enumerate(ls):
            blk = np.abs(Ms[..., os_[i]:os_[i] + 2 * li + 1,
                            os_[j]:os_[j] + 2 * lj + 1])
            out[..., oc[i]:oc[i] + len(ef.cartesians(li)),
                oc[j]:oc[j] + len(ef.cartesians(lj))] = (
                np.abs(_C(li)).T @ blk @ np.abs(_C(lj)))
    return out


# ---------------------------------------------------------------------------
# gjab on synthetic records
# ---------------------------------------------------------------------------

# Every momentum twice, so each class has a diagonal shell pair and an
# off-diagonal one of equal momenta.
SHELLS = [0, 1, 2, 3, 4, 4, 3, 2, 1, 0]
N_ATOM = 3


def _pairs(la: int, lb: int) -> list[tuple[int, int]]:
    return [(i, j) for i, li in enumerate(SHELLS)
            for j, lj in enumerate(SHELLS)
            if (li, lj) == (la, lb) and (la != lb or i <= j)]


@cache
def _records(la: int, lb: int) -> tuple[dict, dict]:
    """Two records a shell pair, random geometry: the Cartesian arrays and
    the spherical ones (the offsets the only difference)."""
    rng = np.random.default_rng(100 * la + lb)
    oc, os_, _, _ = _layout(SHELLS)
    recs = [(i, j) for i, j in _pairs(la, lb) for _ in range(2)]
    n = len(recs)
    common = dict(
        n_rec=n, n_atom=N_ATOM, n_rows=n,
        zeta_ab=rng.uniform(0.6, 2.5, n),
        XPA=rng.uniform(-0.6, 0.6, (n, 3)), XPB=rng.uniform(-0.6, 0.6, (n, 3)),
        s=rng.uniform(0.3, 1.2, n), ea_bra=rng.uniform(0.2, 1.4, n),
        eb_ket=rng.uniform(0.2, 1.4, n),
        row=np.arange(n, dtype=np.int32),
        atom_a=rng.integers(0, N_ATOM, n, dtype=np.int32),
        atom_b=rng.integers(0, N_ATOM, n, dtype=np.int32))
    cart = dict(common, off_a=np.array([oc[i] for i, _ in recs], np.int32),
                off_b=np.array([oc[j] for _, j in recs], np.int32))
    sph = dict(common, off_a=np.array([os_[i] for i, _ in recs], np.int32),
               off_b=np.array([os_[j] for _, j in recs], np.int32))
    return cart, sph


def _inputs(la: int, lb: int, n_dens: int) -> tuple[np.ndarray, np.ndarray]:
    """`Ms[n_dens, n_sph, n_sph]` (not symmetric: the weight rule's mirror
    is exercised) and `Jp[n_dens, n_rec, n_p1]`."""
    rng = np.random.default_rng(7 + 10 * la + lb)
    _, _, _, ns = _layout(SHELLS)
    n = _records(la, lb)[0]["n_rec"]
    return (rng.standard_normal((n_dens, ns, ns)),
            rng.standard_normal((n_dens, n, n_p1(la, lb))))


def _run(kernel, arrays: dict, n_ao: int, M, Jp, G_shape, **extra):
    n = arrays["n_rec"]
    grid, block = launch_shape(n, 3)
    return Interpreter(kernel, launch=Launch(grid, block, 1)).run(
        **arrays, n_ao=n_ao, M=M, Jp=Jp, G=np.zeros(G_shape), **extra)["G"]


def _cartesian(la: int, lb: int, M, Jp) -> np.ndarray:
    _, _, nc, _ = _layout(SHELLS)
    return _run(build_gjab_kernel((la, lb), lowstack=True),
                _records(la, lb)[0], nc, M, Jp, (N_ATOM, 3))


def _spherical(la: int, lb: int, Ms, Jp) -> np.ndarray:
    _, _, _, ns = _layout(SHELLS)
    return _run(build_gjab_kernel((la, lb), spherical=True),
                _records(la, lb)[1], ns, Ms, Jp, (N_ATOM, 3))


@pytest.mark.parametrize("cls", [by_l(c, sum(c) + 1, id=f"{c[0]}{c[1]}")
                                 for c in PAIR_CLASSES])
def test_the_spherical_input_is_the_cartesian_kernel_over_ct_ms_c(cls):
    la, lb = cls
    Ms, Jp = _inputs(la, lb, 1)
    got = _spherical(la, lb, Ms[0], Jp[0])
    want = _cartesian(la, lb, _to_cart(SHELLS, Ms[0]), Jp[0])
    if la <= 1 and lb <= 1:
        assert got.tolist() == want.tolist()
        return
    scale = np.abs(_cartesian(la, lb, _abs_cart(SHELLS, Ms[0]),
                              np.abs(Jp[0]))).max()
    assert scale > 0.0
    err = np.abs(got - want).max()
    assert err <= TOL * scale, f"{cls}: {err / scale / EPS:.2f} eps"


@pytest.mark.parametrize("case", [
    by_l(((0, 0), 3), 1, id="00_d3"), by_l(((1, 2), 2), 4, id="12_d2"),
    by_l(((2, 2), 4), 5, id="22_d4"), by_l(((3, 4), 3), 8, id="34_d3"),
    by_l(((4, 4), 2), 9, id="44_d2")])
def test_several_densities_are_each_density_alone_bitwise(case):
    cls, max_dens = case
    la, lb = cls
    _, _, _, ns = _layout(SHELLS)
    arrays = _records(la, lb)[1]
    Ms, Jp = _inputs(la, lb, max_dens)
    one = [_spherical(la, lb, Ms[d], Jp[d]) for d in range(max_dens)]
    kern = build_gjab_kernel(cls, spherical=True, max_dens=max_dens)
    for n_dens in sorted({1, max_dens - 1, max_dens} - {0}):
        G = _run(kern, arrays, ns, Ms[:n_dens], Jp[:n_dens],
                 (n_dens, N_ATOM, 3), n_dens=n_dens)
        for d in range(n_dens):
            assert G[d].tolist() == one[d].tolist(), (cls, n_dens, d)


def test_the_spherical_kernels_are_their_own_parameter_blocks() -> None:
    k = build_gjab_kernel((3, 4), spherical=True, max_dens=5)
    assert k.name == "ssgjab_34_d5" == gjab_name((3, 4), spherical=True,
                                                 max_dens=5)
    shape = {p.name: p.shape for p in k.params}
    nd = Var("n_dens")
    assert shape["M"][0] == shape["Jp"][0] == shape["G"][0] == nd
    assert [p.name for p in k.params][3] == "n_dens"
    one = build_gjab_kernel((3, 4), spherical=True)
    assert one.name == "ssgjab_34"
    assert "n_dens" not in {p.name for p in one.params}
    assert {c.name for c in one.consts} >= {"ssgjab_34_sc3_off",
                                           "ssgjab_34_sc4_val"}
    # the Cartesian kernels are untouched
    assert build_gjab_kernel((3, 4)).name == "gjab_34"
    with pytest.raises(ValueError, match="spherical=True"):
        build_gjab_kernel((1, 1), max_dens=2)
    with pytest.raises(ValueError, match="low-stack form only"):
        build_gjab_kernel((1, 1), spherical=True, lowstack=False)


# ---------------------------------------------------------------------------
# DQ, the spherical density
# ---------------------------------------------------------------------------


@cache
def _dq_records(lc: int, ld: int) -> tuple[dict, dict, int]:
    rng = np.random.default_rng(31 + 10 * lc + ld)
    oc, os_, _, _ = _layout(SHELLS)
    recs = [(i, j) for i, li in enumerate(SHELLS)
            for j, lj in enumerate(SHELLS) if (li, lj) == (lc, ld)
            for _ in range(2)]
    n = len(recs)
    common = dict(n_rec=n, eta=rng.uniform(0.6, 2.5, n),
                  XPA=rng.uniform(-0.6, 0.6, (n, 3)),
                  XPB=rng.uniform(-0.6, 0.6, (n, 3)),
                  s=rng.uniform(0.3, 1.2, n),
                  w=rng.choice([1.0, 2.0], n))
    cart = dict(common, off_c=np.array([oc[i] for i, _ in recs], np.int32),
                off_d=np.array([oc[j] for _, j in recs], np.int32))
    sph = dict(common, off_c=np.array([os_[i] for i, _ in recs], np.int32),
               off_d=np.array([os_[j] for _, j in recs], np.int32))
    return cart, sph, n


def _dq(kernel, arrays: dict, n: int, n_q: int, Dao) -> np.ndarray:
    grid, block = dq_launch(n, 4)
    return Interpreter(kernel, launch=Launch(grid, block, 1)).run(
        **arrays, n_ao=Dao.shape[0], Dao=Dao, D=np.zeros((n, n_q)),
        Dmax=np.zeros(n))["D"]


@pytest.mark.parametrize("cls", [by_l(c, sum(c), id=f"{c[0]}{c[1]}")
                                 for c in [(a, b) for a in range(LMAX + 1)
                                           for b in range(LMAX + 1)]])
def test_the_spherical_dq_is_the_ao_dq_over_ct_ds_c(cls) -> None:
    lc, ld = cls
    cart, sph, n = _dq_records(lc, ld)
    n_q = dq_shape(lc, ld)[1]
    _, _, _, ns = _layout(SHELLS)
    Ds = np.random.default_rng(3 + lc + ld).standard_normal((ns, ns))
    got = _dq(build_dq_kernel(cls, density="sph"), sph, n, n_q, Ds)
    want = _dq(build_dq_kernel(cls, density="ao", lowstack=True), cart, n,
               n_q, _to_cart(SHELLS, Ds))
    if lc <= 1 and ld <= 1:
        assert got.tolist() == want.tolist()
        return
    scale = np.abs(_dq(build_dq_kernel(cls, density="ao", lowstack=True),
                       {**cart, "XPA": np.abs(cart["XPA"]),
                        "XPB": np.abs(cart["XPB"])}, n, n_q,
                       _abs_cart(SHELLS, Ds))).max()
    err = np.abs(got - want).max()
    assert err <= TOL * scale, f"{cls}: {err / scale / EPS:.2f} eps"


def test_the_spherical_dq_names_itself() -> None:
    k = build_dq_kernel((4, 2), density="sph")
    assert k.name == "dq_4_2_sph"
    assert {c.name for c in k.consts} == {
        f"dq_4_2_sph_sc{l}_{p}" for l in (2, 4)  # noqa: E741
        for p in ("off", "idx", "val")}
    with pytest.raises(ValueError, match="low-stack form only"):
        build_dq_kernel((1, 1), density="sph", lowstack=False)


# ---------------------------------------------------------------------------
# Against the host, over the Cartesian Cᵀ Ds C
# ---------------------------------------------------------------------------

_A, _B, _C3 = (0.0, 0.1, -0.2), (1.4, -0.3, 0.5), (-0.6, 1.1, 0.8)


def _basis(ls_at: list[tuple[int, tuple, float]]) -> Basis:
    return Basis(tuple(Shell(m, at, (a,), (1.0,)) for m, at, a in ls_at))


# kets through lc + ld = 2: every quartet of a bra with la + lb <= 2 has
# la + lb + lc + ld <= 4
SPD = ((_basis([(0, _B, 0.9), (1, _B, 0.7), (0, _A, 1.1), (2, _A, 0.6),
                (1, _C3, 1.3), (2, _C3, 0.8)])),
       ((2.0, _A), (1.0, _B), (3.0, _C3)))
# one g shell, so the g classes meet every ket of the basis
SPDG = ((_basis([(0, _B, 0.9), (1, _B, 0.7), (4, _A, 0.5), (0, _A, 1.1),
                 (2, _C3, 0.8), (4, _C3, 0.6)])),
        ((2.0, _A), (1.0, _B), (3.0, _C3)))
CASES = {"spd": SPD, "spdg": SPDG}


@cache
def _host_case(name: str):
    basis, nuclei = CASES[name]
    ls = [s.l for s in basis.shells]
    _, _, _, ns = _layout(ls)
    X = np.random.default_rng(11).standard_normal((ns, ns))
    Ds = X @ X.T / ns
    Dc = _to_cart(ls, Ds)
    Dc = (Dc + Dc.T) / 2  # Cᵀ Ds C, symmetric to the bit the host demands
    return basis, nuclei, ls, Ds, Dc, host.coulomb_kets(basis, Dc)


def _sph_launch(basis: Basis, nuclei, ls: list[int], Ds, kets, la: int,
                lb: int) -> np.ndarray:
    """`ssgjab_` over every record of bra class `(la, lb)`, the spherical
    `Ds` at spherical offsets, the host's `J_p` from `kets`."""
    rec = host.records(basis, nuclei, la, lb)
    n = len(rec["s_ab"])
    jp = np.array([host.coulomb_jp(
        (rec["p_x"][r], rec["p_y"][r], rec["p_z"][r]), rec["zeta_ab"][r],
        la + lb + 1, kets, one_centre=one_centre) for r in range(n)])
    arrays = _arrays(rec)
    _, os_, _, ns = _layout(ls)
    by_off = dict(zip(basis.offsets, os_, strict=True))
    arrays["off_a"] = np.array([by_off[o] for o in arrays["off_a"]], np.int32)
    arrays["off_b"] = np.array([by_off[o] for o in arrays["off_b"]], np.int32)
    grid, block = launch_shape(n, 3)
    return Interpreter(build_gjab_kernel((la, lb), spherical=True),
                       launch=Launch(grid, block, 1)).run(
        n_rec=n, n_ao=ns, n_atom=len(nuclei), n_rows=n, Jp=jp, M=Ds,
        G=np.zeros((len(nuclei), 3)), row=np.arange(n, dtype=np.int32),
        **arrays)["G"]


def _host_check(name: str, la: int, lb: int) -> None:
    basis, nuclei, ls, Ds, Dc, kets = _host_case(name)
    pairs = host.class_pairs(basis, la, lb)
    assert pairs
    G = _sph_launch(basis, nuclei, ls, Ds, kets, la, lb)
    want = np.array(host.coulomb_gradient(
        basis, Dc, nuclei, one_centre=one_centre, pairs=pairs, kets=kets))
    sc = _scale_of(name, pairs)
    err = np.abs(G - want).max()
    assert err <= TOL * sc, f"({la}{lb}): {err / sc / EPS:.2f} eps of scale"


def _scale_of(name: str, pairs) -> float:
    """test_kernel_gjab.py's split-centre scale: each shell on its own
    row, each pair alone, `|.|`, folded back."""
    basis, nuclei, _, _, Dc, kets = _host_case(name)
    nat = len(nuclei)
    real = host.shell_atoms(basis, nuclei)
    rows = tuple(nat + i for i in range(len(basis.shells)))
    sc = np.zeros((nat, 3))
    for p in pairs:
        g = np.abs(np.array(host.coulomb_gradient(
            basis, Dc, nuclei, one_centre=one_centre, pairs=[p],
            atoms=rows, kets=kets)))
        for i, row in enumerate(rows):
            sc[real[i]] += g[row]
    return float(sc.max())


@pytest.mark.parametrize("cls", [(0, 0), (0, 1), (1, 1), (0, 2)],
                         ids=lambda c: f"{c[0]}{c[1]}")
def test_the_spherical_kernel_is_the_host_gradient(cls) -> None:
    _host_check("spd", *cls)


@pytest.mark.slow
@pytest.mark.parametrize("cls", [(0, 4), (1, 4), (4, 4)],
                         ids=lambda c: f"{c[0]}{c[1]}")
def test_a_g_class_is_the_host_gradient(cls) -> None:
    _host_check("spdg", *cls)


# ---------------------------------------------------------------------------
# libcint's witness at g (`oracle`: PySCF at run time)
# ---------------------------------------------------------------------------

WITNESS_TOL = 1e-12  # of max|G| (#795)


@cache
def _libcint_case():
    """Two atoms, each an s, a p and a g shell, one primitive each,
    Cartesian; a spherical `Ds` and its `Cᵀ Ds C`; libcint's
    `int2e_ip1_cart` contracted per `gjab` bra class as
    `oracle.generate.j_gradient_build` contracts it: `-2 SUM_b D_ab
    vj[k, a, b]`, `vj = ip1 . D` (the closed form of `Gam = D (x) D`), onto
    `atom(a)`."""
    gto = pytest.importorskip("pyscf.gto")
    from oracle import basis as ob
    mol = gto.M(atom="H1 0 0.1 -0.2; H2 1.4 -0.3 0.5", unit="bohr",
                basis={"H1": [[0, [1.1, 1.0]], [1, [0.8, 1.0]],
                              [4, [0.55, 1.0]]],
                       "H2": [[0, [0.9, 1.0]], [4, [0.6, 1.0]],
                              [1, [0.7, 1.0]]]},
                cart=True, verbose=0)
    basis = ob.from_mole(mol)
    nuclei = tuple((1.0, tuple(float(x) for x in mol.atom_coord(i)))
                   for i in range(mol.natm))
    ls = [s.l for s in basis.shells]
    _, _, _, ns = _layout(ls)
    X = np.random.default_rng(17).standard_normal((ns, ns))
    Ds = X @ X.T / ns
    Dc = _to_cart(ls, Ds)
    Dc = (Dc + Dc.T) / 2
    n, nao = mol.nbas, int(mol.nao_nr())
    loc = mol.ao_loc_nr(cart=True)
    out: dict[tuple[int, int], np.ndarray] = {}
    for s in range(n):
        ip = mol.intor("int2e_ip1_cart", comp=3,
                       shls_slice=(s, s + 1, 0, n, 0, n, 0, n))
        ss = slice(int(loc[s]), int(loc[s + 1]))
        assert ip.shape == (3, ss.stop - ss.start, nao, nao, nao)
        vj = np.einsum("xabcd,cd->xab", ip, Dc)
        for t in range(n):
            tt = slice(int(loc[t]), int(loc[t + 1]))
            key = (min(ls[s], ls[t]), max(ls[s], ls[t]))
            g = -2.0 * np.einsum("xab,ab->x", vj[:, :, tt], Dc[ss, tt])
            out.setdefault(key, np.zeros((mol.natm, 3)))[
                int(mol.bas_atom(s))] += g
    return basis, nuclei, ls, Ds, host.coulomb_kets(basis, Dc), out


@pytest.mark.oracle
@pytest.mark.slow
@pytest.mark.parametrize("cls", [(0, 4), (1, 4), (4, 4)],
                         ids=lambda c: f"{c[0]}{c[1]}")
def test_a_g_class_is_libcints_int2e_ip1(cls) -> None:
    """THE LIBCINT WITNESS (#795): `ssgjab_` over the spherical `Ds`, the
    host's `J_p`, against libcint's bra derivative of every quartet whose
    bra is class `cls`, within `WITNESS_TOL` of its `max|G|`. The file's
    key is the momenta alone, so `(la, lb)` is both orders' launches, as
    test_j_gradient_witness.py reads it."""
    basis, nuclei, ls, Ds, kets, want = _libcint_case()
    la, lb = cls
    G = sum(_sph_launch(basis, nuclei, ls, Ds, kets, *c)
            for c in {(la, lb), (lb, la)} if host.class_pairs(basis, *c))
    scale = float(np.abs(want[cls]).max())
    assert scale > 0.0
    err = float(np.abs(G - want[cls]).max())
    assert err <= WITNESS_TOL * scale, f"{cls}: {err / scale:.2e} of max|G|"
