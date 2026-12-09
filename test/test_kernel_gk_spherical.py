"""`kernel_gk`'s SPHERICAL INPUT (#797, #795 part 2), interpreted.

THE WITNESSES:

- THE CARTESIAN KERNEL over the Cartesian density `M = Cᵀ Ms C`, shell
  block by shell block (`C[mu, i] = aux_harmonics(l)[mu][i]`), the
  spherical form's own reduction: `ssgk_` against the rolled `gk_` on
  synthetic records (the kernel is bilinear in its density and reads the
  geometry only through its records, so random records and a random
  symmetric `Ms` exercise every term). Every K class with each `l <= 2`
  (81; above `L + 1 = FAST_L_MAX` `slow`), and g classes with the g shell
  on each of the four centres, two at once and at (gg|gg) (`slow`). At s
  and p the transform is the identity and the forms are the rolled
  Cartesian text's arithmetic: `==`.
- THE HOST: `gradient.host.exchange_gradient` over the Cartesian `Cᵀ Ds C`,
  per K class, against `ssgk_` over the spherical `Ds`: every K class with
  each `l <= 2` and `la + lc + lb + ld <= 4` on a two-atom s, p, d basis
  (an s, a p and a d shell on each atom, so every class has a two-centre
  quartet)
  (above `L + 1 = FAST_L_MAX` `slow`), and (gs|gs), (sg|ps) on an s, p, g
  one (`slow`).
- LIBCINT (`oracle`, `slow`): `int2e_ip1_cart` contracted with the closed
  form `Gam = D (x) D` as `oracle.generate.k_gradient_build` contracts it,
  at the g classes (gs|gs) and (sg|sp).

ROUND-OFF. Against the Cartesian kernel: `|G_sph - G_cart| <= TOL scale`,
`scale` the Cartesian kernel's `max |G|` over `|C|ᵀ |Ms| |C|`, `TOL = 16
eps`. Against the host: `test_kernel_gk.py`'s `absolute=True` twin and its
`TOL`, the host run over the same Cartesian density. Against libcint:
`WITNESS_TOL = 1e-12` of `max|G|` (#795).
"""

from __future__ import annotations

from functools import cache

import numpy as np
import pytest
from tiers import by_l

from felizjueves.ao.shell import Basis, Shell
from felizjueves.eri.density_fit.kernel_eri3 import aux_harmonics
from felizjueves.gradient import host
from felizjueves.gradient.kernel_gk import (
    PARAMS,
    build_gk_kernel,
    gk_name,
    launch_shape,
)
from felizjueves.ir.interp import Interpreter, Launch
from felizjueves.mmd import e_fragment as ef
from felizjueves.reference.boys import boys
from felizjueves.reference.pq import one_centre

EPS = 2.0 ** -52
TOL = 16 * EPS
WITNESS_TOL = 1e-12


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


def _to_cart(ls: list[int], Ms: np.ndarray, *, absolute: bool = False
             ) -> np.ndarray:
    """`Cᵀ Ms C` shell block by shell block (`|C|ᵀ |Ms| |C|` with
    `absolute`)."""
    oc, os_, nc, _ = _layout(ls)
    f = np.abs if absolute else (lambda x: x)
    out = np.zeros((nc, nc))
    for i, li in enumerate(ls):
        for j, lj in enumerate(ls):
            blk = f(Ms[os_[i]:os_[i] + 2 * li + 1, os_[j]:os_[j] + 2 * lj + 1])
            out[oc[i]:oc[i] + len(ef.cartesians(li)),
                oc[j]:oc[j] + len(ef.cartesians(lj))] = (
                f(_C(li)).T @ blk @ f(_C(lj)))
    return out


# ---------------------------------------------------------------------------
# ssgk_ on synthetic records, against the rolled Cartesian kernel
# ---------------------------------------------------------------------------

# Every momentum twice, so a class has two shell pairs of its momenta.
SHELLS = [0, 1, 2, 3, 4, 4, 3, 2, 1, 0]
N_ATOM = 3


def _pick(l: int) -> list[int]:  # noqa: E741
    return [i for i, x in enumerate(SHELLS) if x == l]


@cache
def _records(am: tuple[int, int, int, int], n_pairs: int) -> tuple[dict, dict]:
    """`n_pairs` bra and ket shell pairs of class `am`, one record each,
    random geometry: the Cartesian arrays and the spherical ones (the
    offsets the only difference)."""
    la, lc, lb, ld = am
    rng = np.random.default_rng(1000 * la + 100 * lc + 10 * lb + ld)
    oc, os_, _, _ = _layout(SHELLS)
    bras = [(i, k) for i in _pick(la) for k in _pick(lc)][:n_pairs]
    kets = [(j, m) for j in _pick(lb) for m in _pick(ld)][:n_pairs]
    nb, nk = len(bras), len(kets)
    common = dict(
        n_bra=nb, n_ket=nk, n_atom=N_ATOM,
        P=rng.uniform(-1, 1, (nb, 3)), zeta_ac=rng.uniform(0.6, 2.5, nb),
        XPA=rng.uniform(-0.6, 0.6, (nb, 3)),
        XPC=rng.uniform(-0.6, 0.6, (nb, 3)), s_ac=rng.uniform(0.3, 1.2, nb),
        ea_bra=rng.uniform(0.2, 1.4, nb), ec_bra=rng.uniform(0.2, 1.4, nb),
        atom_a=rng.integers(0, N_ATOM, nb, dtype=np.int32),
        atom_c=rng.integers(0, N_ATOM, nb, dtype=np.int32),
        Q=rng.uniform(-1, 1, (nk, 3)), eta=rng.uniform(0.6, 2.5, nk),
        XQB=rng.uniform(-0.6, 0.6, (nk, 3)),
        XQD=rng.uniform(-0.6, 0.6, (nk, 3)), s_bd=rng.uniform(0.3, 1.2, nk))

    def offs(o: list[int]) -> dict:
        return dict(
            off_a=np.array([o[i] for i, _ in bras], np.int32),
            off_c=np.array([o[k] for _, k in bras], np.int32),
            off_b=np.array([o[j] for j, _ in kets], np.int32),
            off_d=np.array([o[m] for _, m in kets], np.int32))

    return {**common, **offs(oc)}, {**common, **offs(os_)}


def _Ms(am) -> np.ndarray:
    _, _, _, ns = _layout(SHELLS)
    X = np.random.default_rng(7 + sum(am)).standard_normal((ns, ns))
    return X + X.T


def _run(kernel, arrays: dict, M: np.ndarray, lanes: int = 2) -> np.ndarray:
    grid, block = launch_shape(arrays["n_bra"], lanes)
    return Interpreter(kernel, launch=Launch(grid, block, lanes),
                       boys=boys).run(**arrays, n_ao=M.shape[0], M=M,
                                      G=np.zeros((N_ATOM, 3)))["G"]


def _differential(am, n_pairs: int) -> None:
    cart, sph = _records(am, n_pairs)
    Ms = _Ms(am)
    got = _run(build_gk_kernel(am, spherical=True), sph, Ms)
    rolled = build_gk_kernel(am, lowstack=True)
    want = _run(rolled, cart, _to_cart(SHELLS, Ms))
    if max(am) <= 1:
        assert got.tolist() == want.tolist()
        return
    scale = np.abs(_run(rolled, cart,
                        _to_cart(SHELLS, Ms, absolute=True))).max()
    assert scale > 0.0
    err = np.abs(got - want).max()
    assert err <= TOL * scale, f"{am}: {err / scale / EPS:.2f} eps"


SPD_CLASSES = [(a, c, b, d) for a in range(3) for c in range(3)
               for b in range(3) for d in range(3)]
# the g shell on each centre alone, on two at once, and the top classes
G_CLASSES = [(4, 0, 0, 0), (0, 4, 0, 0), (0, 0, 4, 0), (0, 0, 0, 4),
             (4, 4, 0, 0), (4, 0, 4, 0), (0, 4, 0, 4), (2, 4, 1, 3),
             (4, 2, 4, 2), (3, 4, 4, 4), (4, 4, 4, 4)]


def _id(am) -> str:
    return "".join(map(str, am))


@pytest.mark.parametrize("am", [by_l(c, sum(c) + 1, id=_id(c))
                                for c in SPD_CLASSES])
def test_the_spherical_input_is_the_rolled_kernel_over_ct_ms_c(am) -> None:
    _differential(am, 2)


@pytest.mark.slow
@pytest.mark.parametrize("am", G_CLASSES, ids=_id)
def test_a_g_class_is_the_rolled_kernel_over_ct_ms_c(am) -> None:
    """One bra and one ket record a class: a (gg|gg) quartet interprets
    for minutes."""
    _differential(am, 1)


def test_the_spherical_kernel_names_itself_and_keeps_the_contract() -> None:
    k = build_gk_kernel((4, 2, 3, 1), spherical=True)
    assert k.name == "ssgk_42_31" == gk_name((4, 2, 3, 1), spherical=True)
    assert tuple(p.name for p in k.params) == PARAMS
    assert {c.name for c in k.consts} == {
        f"ssgk_42_31_sc{l}_{p}" for l in (2, 3, 4)  # noqa: E741
        for p in ("off", "idx", "val")}
    # at s and p the transform is the identity: no table at all
    assert build_gk_kernel((1, 0, 1, 1), spherical=True).consts == ()
    # the Cartesian kernels are untouched
    assert build_gk_kernel((4, 2, 3, 1)).name == "gk_42_31"
    assert build_gk_kernel((4, 2, 3, 1)).consts == ()
    with pytest.raises(ValueError, match="rolled form only"):
        build_gk_kernel((1, 1, 1, 1), spherical=True, lowstack=False)


# ---------------------------------------------------------------------------
# Against the host, over the Cartesian Cᵀ Ds C
# ---------------------------------------------------------------------------

_A, _B = (0.0, 0.1, -0.2), (1.4, -0.3, 0.5)


def _basis(ls_at: list[tuple[int, tuple, float]]) -> Basis:
    return Basis(tuple(Shell(m, at, (a,), (1.0,)) for m, at, a in ls_at))


SPD = (_basis([(0, _A, 1.1), (2, _A, 0.6), (1, _A, 0.65), (1, _B, 0.7),
               (2, _B, 0.9), (0, _B, 0.8)]),
       ((2.0, _A), (1.0, _B)))
SPG = (_basis([(0, _A, 1.1), (4, _A, 0.55), (1, _B, 0.7), (0, _B, 0.9)]),
       ((2.0, _A), (1.0, _B)))
CASES = {"spd": SPD, "spg": SPG}


@cache
def _host_case(name: str):
    basis, nuclei = CASES[name]
    ls = [s.l for s in basis.shells]
    _, _, _, ns = _layout(ls)
    X = np.random.default_rng(11).standard_normal((ns, ns))
    Ds = X @ X.T / ns
    Dc = _to_cart(ls, Ds)
    Dc = (Dc + Dc.T) / 2  # Cᵀ Ds C, symmetric to the bit the host demands
    return basis, nuclei, ls, Ds, Dc


def _sph_launch(name: str, am) -> np.ndarray:
    """`ssgk_` over every record of K class `am`, the spherical `Ds` at
    spherical offsets."""
    basis, nuclei, ls, Ds, _ = _host_case(name)
    bra, ket = host.exchange_records(basis, nuclei, am)
    _, os_, _, ns = _layout(ls)
    by_off = dict(zip(basis.offsets, os_, strict=True))
    arrays = {k: np.array(v, dtype=np.int32 if k.startswith(("off", "atom"))
                          else np.float64) for k, v in {**bra, **ket}.items()}
    for k in ("off_a", "off_c", "off_b", "off_d"):
        arrays[k] = np.array([by_off[o] for o in arrays[k]], np.int32)
    n_bra, n_ket = len(bra["s_ac"]), len(ket["s_bd"])
    grid, block = launch_shape(n_bra, 4)
    return Interpreter(build_gk_kernel(am, spherical=True),
                       launch=Launch(grid, block, 4), boys=boys).run(
        n_bra=n_bra, n_ket=n_ket, n_ao=ns, n_atom=len(nuclei), M=Ds,
        G=np.zeros((len(nuclei), 3)), **arrays)["G"]


def _host_check(name: str, am) -> None:
    basis, nuclei, _, _, Dc = _host_case(name)
    quartets = host.class_quartets(basis, am)
    assert quartets
    G = _sph_launch(name, am)
    want, scale = (np.array(host.exchange_gradient(
        basis, Dc, nuclei, one_centre=one_centre, quartets=quartets,
        absolute=a)) for a in (False, True))
    sc = float(scale.max())
    assert sc > 0.0
    err = float(np.abs(G - want).max())
    assert err <= TOL * sc, f"{am}: {err / sc / EPS:.2f} eps of the twin"


HOST_CLASSES = [c for c in SPD_CLASSES if sum(c) <= 4]


@pytest.mark.parametrize("am", [by_l(c, sum(c) + 1, id=_id(c))
                                for c in HOST_CLASSES])
def test_the_spherical_kernel_is_the_host_gradient(am) -> None:
    _host_check("spd", am)


@pytest.mark.slow
@pytest.mark.parametrize("am", [(4, 0, 4, 0), (0, 4, 1, 0)], ids=_id)
def test_a_g_class_is_the_host_gradient(am) -> None:
    _host_check("spg", am)


# ---------------------------------------------------------------------------
# libcint's witness at g (`oracle`: PySCF at run time)
# ---------------------------------------------------------------------------


@cache
def _libcint_case():
    """SPG's molecule in PySCF, Cartesian; libcint's `int2e_ip1_cart`
    contracted per K class as `oracle.generate.k_gradient_build` contracts
    it (the closed form of `Gam = D (x) D`): with `ip1[k, a, c, b, d] =
    (nabla_k a c|b d)`, `-SUM D_ab D_cd ip1[k, a, c, b, d]` onto `atom(a)`
    and `-SUM D_ab D_cd ip1[k, c, a, b, d]` onto `atom(c)`, into the class
    `(l_a, l_c | l_b, l_d)`."""
    gto = pytest.importorskip("pyscf.gto")
    from oracle import basis as ob
    mol = gto.M(atom=f"H1 {_A[0]} {_A[1]} {_A[2]}; H2 {_B[0]} {_B[1]} "
                     f"{_B[2]}", unit="bohr",
                basis={"H1": [[0, [1.1, 1.0]], [4, [0.55, 1.0]]],
                       "H2": [[1, [0.7, 1.0]], [0, [0.9, 1.0]]]},
                cart=True, verbose=0)
    basis = ob.from_mole(mol)
    nuclei = tuple((1.0, tuple(float(x) for x in mol.atom_coord(i)))
                   for i in range(mol.natm))
    ls = [s.l for s in basis.shells]
    _, _, _, ns = _layout(ls)
    X = np.random.default_rng(17).standard_normal((ns, ns))
    Ds = X @ X.T / ns
    D = _to_cart(ls, Ds)
    D = (D + D.T) / 2
    n, nao = mol.nbas, int(mol.nao_nr())
    loc = mol.ao_loc_nr(cart=True)
    by_l = {lv: np.concatenate([np.arange(loc[i], loc[i + 1])
                                for i in range(n) if ls[i] == lv])
            for lv in sorted(set(ls))}
    out: dict[tuple[int, int, int, int], np.ndarray] = {}

    def add(key, atom, g) -> None:
        out.setdefault(key, np.zeros((mol.natm, 3)))[atom] += g

    for s in range(n):
        ip = mol.intor("int2e_ip1_cart", comp=3,
                       shls_slice=(s, s + 1, 0, n, 0, n, 0, n))
        ss = slice(int(loc[s]), int(loc[s + 1]))
        assert ip.shape == (3, ss.stop - ss.start, nao, nao, nao)
        atom = int(mol.bas_atom(s))
        for lt, T in by_l.items():
            for lu, U in by_l.items():
                for lv, V in by_l.items():
                    blk = ip[:, :, T][:, :, :, U][:, :, :, :, V]
                    add((ls[s], lt, lu, lv), atom, -np.einsum(
                        "xstuv,su,tv->x", blk, D[ss][:, U], D[np.ix_(T, V)]))
                    add((lt, ls[s], lu, lv), atom, -np.einsum(
                        "xstuv,tu,sv->x", blk, D[np.ix_(T, U)], D[ss][:, V]))
    return basis, nuclei, ls, Ds, out


@pytest.mark.oracle
@pytest.mark.slow
@pytest.mark.parametrize("am", [(4, 0, 4, 0), (0, 4, 0, 1)], ids=_id)
def test_a_g_class_is_libcints_int2e_ip1(am) -> None:
    """THE LIBCINT WITNESS (#795): `ssgk_` over the spherical `Ds` against
    libcint's bra derivative of every quartet of K class `am`, within
    `WITNESS_TOL` of its `max|G|`."""
    basis, nuclei, ls, Ds, want = _libcint_case()
    bra, ket = host.exchange_records(basis, nuclei, am)
    _, os_, _, ns = _layout(ls)
    by_off = dict(zip(basis.offsets, os_, strict=True))
    arrays = {k: np.array(v, dtype=np.int32 if k.startswith(("off", "atom"))
                          else np.float64) for k, v in {**bra, **ket}.items()}
    for k in ("off_a", "off_c", "off_b", "off_d"):
        arrays[k] = np.array([by_off[o] for o in arrays[k]], np.int32)
    n_bra, n_ket = len(bra["s_ac"]), len(ket["s_bd"])
    grid, block = launch_shape(n_bra, 4)
    G = Interpreter(build_gk_kernel(am, spherical=True),
                    launch=Launch(grid, block, 4), boys=boys).run(
        n_bra=n_bra, n_ket=n_ket, n_ao=ns, n_atom=len(nuclei), M=Ds,
        G=np.zeros((len(nuclei), 3)), **arrays)["G"]
    scale = float(np.abs(want[am]).max())
    assert scale > 0.0
    err = float(np.abs(G - want[am]).max())
    assert err <= WITNESS_TOL * scale, f"{am}: {err / scale:.2e} of max|G|"
