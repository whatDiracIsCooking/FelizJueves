"""The DF gradient kernels launched in the interpreter, and their arrays.

    metric_arrays(cls, aux, nuclei)             -> gmetric's arrays by name
    eri3_arrays(cls, basis, aux, nuclei)        -> geri3's arrays by name
    run_metric(aux, nuclei, W, *, boys, ...)    -> (G, classes run)
    ipmetric_arrays(cls)                        -> ipmetric's arrays by name
    run_ipmetric(aux, *, boys, ...)             -> (M1, classes run)
    run_eri3(basis, aux, nuclei, Gam, *, boys, ...) -> (G, classes run)
    run_d2metric(aux, nuclei, W, *, boys, ...)   -> (H, classes run)
    run_d2eri3(basis, aux, nuclei, Gam, *, boys, ...) -> (H, classes run)
    xeri3_arrays(cls, basis, aux, nuclei, keep)  -> xeri3's arrays by name
    run_xeri3(basis, aux, nuclei, *, boys, aux_shells=, ...) -> (X, classes run)

The staging is the d0 kernels' (`metric_classes`, `eri3_classes`), `s` passed
as `s_aux` (`kernel_metric.PARAM_OF`), plus `gradient.host_df`'s atoms and
exponents. One launch per class into one `G` (or `H`), zeroed here once.
`lowstack=` is the d1 builders' (#613): `None` their gate, `True` /
`False` either form forced. `run_eri3(engine=Engine.HGP)` launches the
HGP sibling `gradient.kernel_hgeri3` on the same arrays (it has one form, so
`lowstack` must stay `None` there).
`False` either form forced. `run_metric`'s `engine=Engine.HGP` launches
the HGP twin (`gradient.kernel_hgmetric`) on the same arrays instead.
`engine=Engine.RYS` on `run_metric` / `run_eri3` launches the Rys twins
(`gradient.kernel_rgmetric`, `gradient.kernel_rgeri3`, one form each) with
`rys.roots.roots_weights` injected as the rule.
Shared by test_kernel_gmetric.py, test_kernel_geri3.py,
test_kernel_d2metric.py, test_kernel_d2eri3.py and test/grad_df_driver.py
(which stages the same arrays for the card). `run_d2metric` is the d2
metric kernel (`hessian.kernel_d2metric`) on `run_metric`'s arrays, and
`run_d2eri3` the d2 three-center kernel (`hessian.kernel_d2eri3`) on
`run_eri3`'s, `H` in place of `G`; their `lowstack=` is the d2
builders' (#694), the same three-way choice. Each takes `engine=Engine.HGP`
too, launching the HGP twin (`hessian.kernel_hgd2metric`,
`hessian.kernel_hgd2eri3`, one form each) on the same arrays. `run_xeri3` is the
uncontracted d1 kernel (`gradient.kernel_xeri3`, #692) on `run_eri3`'s
arrays less the atoms, over one aux block and, optionally, a subset of its
cells.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from felizjueves.eri.density_fit.eri3 import (
    Eri3Class,
    eri3_classes,
    spherical_offsets,
)
from felizjueves.eri.density_fit.kernel_metric import PARAM_OF
from felizjueves.eri.density_fit.metric import MetricClass, metric_classes
from felizjueves.gradient import host_df
from felizjueves.gradient.kernel_geri3 import build_geri3_kernel
from felizjueves.gradient.kernel_gmetric import (
    build_gmetric_kernel,
    launch_shape,
)
from felizjueves.gradient.kernel_hgeri3 import build_hgeri3_kernel
from felizjueves.gradient.kernel_hgmetric import build_hgmetric_kernel
from felizjueves.gradient.kernel_ipmetric import build_ipmetric_kernel
from felizjueves.gradient.kernel_rgeri3 import build_rgeri3_kernel
from felizjueves.gradient.kernel_rgmetric import build_rgmetric_kernel
from felizjueves.gradient.kernel_xeri3 import build_xeri3_kernel
from felizjueves.hessian.kernel_d2eri3 import build_d2eri3_kernel
from felizjueves.hessian.kernel_d2eri3 import launch_shape as d2eri3_shape
from felizjueves.hessian.kernel_d2metric import build_d2metric_kernel
from felizjueves.hessian.kernel_dneri3 import build_dneri3_kernel
from felizjueves.hessian.kernel_dneri3 import launch_shape as dneri3_shape
from felizjueves.hessian.kernel_hgd2eri3 import build_hgd2eri3_kernel
from felizjueves.hessian.kernel_hgd2metric import build_hgd2metric_kernel
from felizjueves.ir.interp import Interpreter, Launch
from felizjueves.rys.roots import roots_weights
from felizjueves.spec import Engine

I32 = ("rec0", "rec1", "off_", "atom_")


def _np(name: str, v) -> np.ndarray:
    return np.array(v, dtype=np.int32 if any(s in name for s in I32)
                    else float)


def metric_arrays(cls: MetricClass, aux, nuclei) -> dict[str, np.ndarray]:
    out = {PARAM_OF.get(k, k): _np(k, v) for k, v in cls.arrays().items()}
    out |= {k: _np(k, v) for k, v in
            host_df.metric_records(cls, aux, nuclei).items()}
    return out


def ipmetric_arrays(cls: MetricClass) -> dict[str, np.ndarray]:
    """`ipmetric_`'s arrays: `kernel_metric`'s staging alone, no atoms
    (#693; run_ipmetric's and test_ipmetric_device.py's)."""
    return {PARAM_OF.get(k, k): _np(k, v) for k, v in cls.arrays().items()}


def eri3_arrays(cls: Eri3Class, basis, aux, nuclei
                ) -> dict[str, np.ndarray]:
    out = {PARAM_OF.get(k, k): _np(k, v) for k, v in cls.arrays().items()}
    out |= {k: _np(k, v) for k, v in
            host_df.eri3_records(cls, basis, aux, nuclei).items()}
    return out


def to_spherical(arrs: dict[str, np.ndarray], basis, aux
                 ) -> dict[str, np.ndarray]:
    """`arrs` (a three-center class's kernel arrays) with `off_a`, `off_b`
    and `off_p` moved from Cartesian to spherical function offsets
    (`eri3.spherical_offsets` of each basis, `2 l + 1` per shell): the
    staging of THE SPHERICAL-GAMMA INPUT and THE SPHERICAL OUTPUT."""
    out = dict(arrs)
    for names, b in ((("off_a", "off_b"), basis), (("off_p",), aux)):
        sph, _ = spherical_offsets(b)
        move = dict(zip(b.offsets, sph, strict=True))
        for k in names:
            if k in out:
                out[k] = np.array([move[int(v)] for v in out[k]],
                                  dtype=np.int32)
    return out


def n_spherical(b) -> int:
    """`b`'s count of real solid harmonics, `2 l + 1` per shell."""
    return spherical_offsets(b)[1]


def run_metric(aux, nuclei, W, *, boys, classes: Iterable | None = None,
               threads: int = 7, G: np.ndarray | None = None,
               lowstack: bool | None = None, engine: Engine = Engine.MMD):
    if engine is not Engine.MMD and lowstack is not None:
        raise ValueError(f"the {engine} gmetric twin has one form")
    want = None if classes is None else set(classes)
    G = np.zeros((len(nuclei), 3)) if G is None else G
    ran = []
    for cls in metric_classes(aux):
        if want is not None and (cls.lP, cls.lQ) not in want:
            continue
        grid, block = launch_shape(cls.n_pair, threads)
        c = (cls.lP, cls.lQ)
        kernel = (build_hgmetric_kernel(c) if engine is Engine.HGP else
                  build_rgmetric_kernel(c) if engine is Engine.RYS else
                  build_gmetric_kernel(c, lowstack=lowstack))
        G = Interpreter(kernel, launch=Launch(grid, block, 1), boys=boys,
                        rys=roots_weights if engine is Engine.RYS
                        else None).run(
            n_pair=cls.n_pair, n_rec=cls.n_rec, n_aux=aux.n_ao,
            n_atom=len(G), M=np.asarray(W, dtype=float), G=G,
            **metric_arrays(cls, aux, nuclei))["G"]
        ran.append((cls.lP, cls.lQ))
    return G, tuple(ran)


def run_ipmetric(aux, *, boys, classes: Iterable | None = None,
                 threads: int = 7, M1: np.ndarray | None = None):
    """The uncontracted d1 metric (`gradient.kernel_ipmetric`, #693) on
    `kernel_metric`'s arrays, one launch per class into `M1[3, n_aux,
    n_aux]` (zeroed here unless given)."""
    want = None if classes is None else set(classes)
    M1 = np.zeros((3, aux.n_ao, aux.n_ao)) if M1 is None else M1
    ran = []
    for cls in metric_classes(aux):
        if want is not None and (cls.lP, cls.lQ) not in want:
            continue
        grid, block = launch_shape(cls.n_pair, threads)
        M1 = Interpreter(build_ipmetric_kernel((cls.lP, cls.lQ)),
                         launch=Launch(grid, block, 1), boys=boys).run(
            n_pair=cls.n_pair, n_rec=cls.n_rec, n_aux=aux.n_ao, M1=M1,
            **ipmetric_arrays(cls))["M1"]
        ran.append((cls.lP, cls.lQ))
    return M1, tuple(ran)


def run_eri3(basis, aux, nuclei, Gam, *, boys,
             classes: Iterable | None = None, threads: int = 7,
             G: np.ndarray | None = None, lowstack: bool | None = None,
             compact: bool = False, shared: bool = False, lanes: int = 1,
             engine: Engine = Engine.MMD, spherical: bool = False,
             max_dens: int = 1):
    """The d1 `(mn|P)` kernels into `G[n_atom, 3]`; `spherical=True` runs
    `ssgeri3_` with `Gam` spherical on all three indices (THE SPHERICAL-
    GAMMA INPUT). `shared` is the builder's (THE BLOCK-SHARED TOWER,
    #779); `lanes` the emulated warp width, `threads` a multiple of it.
    `max_dens > 1` builds SEVERAL DENSITIES' kernel and launches it at
    `n_dens = len(Gam)`, `Gam[d]` into `G[d, n_atom, 3]`."""
    if engine is not Engine.MMD and (lowstack is not None or compact
                                     or shared or spherical
                                     or max_dens > 1):
        raise ValueError(f"the {engine} geri3 sibling has one form")
    want = None if classes is None else set(classes)
    many = max_dens > 1
    if G is None:
        G = (np.zeros((len(Gam), len(nuclei), 3)) if many
             else np.zeros((len(nuclei), 3)))
    ran = []
    for cls in eri3_classes(basis, aux):
        c = (cls.la, cls.lb, cls.lP)
        if want is not None and c not in want:
            continue
        grid, block = launch_shape(cls.n_cell, threads)
        kernel = (build_hgeri3_kernel(c) if engine is Engine.HGP
                  else build_rgeri3_kernel(c) if engine is Engine.RYS
                  else build_geri3_kernel(c, lowstack=lowstack,
                                          compact=compact, shared=shared,
                                          spherical=spherical,
                                          max_dens=max_dens))
        arrs = eri3_arrays(cls, basis, aux, nuclei)
        n_ao, n_aux = basis.n_ao, aux.n_ao
        if spherical:
            arrs = to_spherical(arrs, basis, aux)
            n_ao, n_aux = n_spherical(basis), n_spherical(aux)
        dens = {"n_dens": len(Gam)} if many else {}
        G = Interpreter(kernel,
                        launch=Launch(grid, block, lanes), boys=boys,
                        rys=roots_weights if engine is Engine.RYS
                        else None).run(
            n_cell=cls.n_cell, n_bra_rec=cls.n_bra_rec,
            n_aux_rec=cls.n_aux_rec, n_ao=n_ao, n_aux=n_aux,
            n_atom=G.shape[-2], M=np.asarray(Gam, dtype=float), G=G,
            **dens, **arrs)["G"]
        ran.append(c)
    return G, tuple(ran)


def xeri3_arrays(cls: Eri3Class, basis, aux, nuclei,
                 keep: Iterable[int] | None = None) -> dict[str, np.ndarray]:
    """`xeri3`'s arrays: `geri3`'s less the atoms, the per-cell ones
    restricted to the cells `keep` (indices into `cls.cells`, default all;
    the bra and aux record arrays stay whole)."""
    arrs = eri3_arrays(cls, basis, aux, nuclei)
    for k in ("atom_a", "atom_b", "atom_p"):
        del arrs[k]
    if keep is not None:
        idx = np.asarray(list(keep), dtype=np.int64)
        for k in Eri3Class.CELL_ARRAYS:
            arrs[k] = arrs[k][idx]
    return arrs


def split_cells(arrs: dict[str, np.ndarray], split: int
                ) -> dict[str, np.ndarray]:
    """`arrs` with each cell launched as SUB-CELLS (#2535): its bra record
    range `ab_rec0 .. ab_rec1` and its aux record range `p_rec0 .. p_rec1`
    each cut into `min(split, n)` near-equal ranges, every other per-cell
    field copied, so a cell becomes up to `split^2` sub-cells adding into
    its slots."""
    rows = []
    for c in range(len(arrs["ab_rec0"])):
        b0, b1 = int(arrs["ab_rec0"][c]), int(arrs["ab_rec1"][c])
        p0, p1 = int(arrs["p_rec0"][c]), int(arrs["p_rec1"][c])
        for bs in np.array_split(np.arange(b0, b1), min(split, b1 - b0)):
            for ps in np.array_split(np.arange(p0, p1), min(split, p1 - p0)):
                rows.append((c, int(bs[0]), int(bs[-1]) + 1, int(ps[0]),
                             int(ps[-1]) + 1))
    out = dict(arrs)
    idx = np.array([r[0] for r in rows], dtype=np.int64)
    for k in Eri3Class.CELL_ARRAYS:
        out[k] = arrs[k][idx]
    for j, k in enumerate(("ab_rec0", "ab_rec1", "p_rec0", "p_rec1"), 1):
        out[k] = np.array([r[j] for r in rows], dtype=np.int32)
    return out


def run_xeri3(basis, aux, nuclei, *, boys, classes: Iterable | None = None,
              aux_shells: range | None = None, cells: Iterable | None = None,
              threads: int = 7, X: np.ndarray | None = None,
              compact: bool = False, shared: bool = False, lanes: int = 1,
              spherical: bool = False, split: int = 1,
              rows: range | None = None):
    """The uncontracted `xeri3` kernels over ONE AUX BLOCK: the aux shells
    `aux_shells` (a contiguous range, default all), so `X` is `[3, n_ao,
    n_ao, n_blk]` from `aux0 = aux.offsets[aux_shells.start]`. `cells`, if
    given, further restricts the launch to those `(i, j, n)` cells (basis
    order, `i <= j`). `X` (default zeros) is passed in and returned;
    `compact` and `shared` are `build_xeri3_kernel`'s, `lanes` the
    emulated warp width. `spherical=True` runs `ssxeri3_`:
    `X` in real solid harmonics on all three indices, `aux0` and `n_blk`
    spherical too (THE SPHERICAL OUTPUT). `split > 1` launches each cell
    as its sub-cells (`split_cells`). `rows`, a range of AO rows that cuts
    no shell, is THE ROW WINDOW: `X` is `[3, len(rows), n_ao, n_blk]`."""
    sh = range(len(aux.shells)) if aux_shells is None else aux_shells
    if spherical:
        sph = spherical_offsets(aux)[0]
        aux0 = sph[sh.start] if len(sh) else 0
        n_blk = sum(2 * aux.shells[n].l + 1 for n in sh)
        n_ao = n_spherical(basis)
    else:
        aux0 = aux.offsets[sh.start] if len(sh) else 0
        n_blk = sum(aux.shells[n].n_cart for n in sh)
        n_ao = basis.n_ao
    want = None if classes is None else set(classes)
    only = None if cells is None else set(cells)
    win = range(n_ao) if rows is None else rows
    X = np.zeros((3, len(win), n_ao, n_blk)) if X is None else X
    ran = []
    for cls in eri3_classes(basis, aux):
        c = (cls.la, cls.lb, cls.lP)
        if want is not None and c not in want:
            continue
        keep = [i for i, (a, b, n) in enumerate(cls.cells) if n in sh and (
            only is None or (min(a, b), max(a, b), n) in only)]
        if not keep:
            continue
        arrs = xeri3_arrays(cls, basis, aux, nuclei, keep)
        if split > 1:
            arrs = split_cells(arrs, split)
        n_cell = len(arrs["ab_rec0"])
        grid, block = launch_shape(n_cell, threads)
        if spherical:
            arrs = to_spherical(arrs, basis, aux)
        X = Interpreter(build_xeri3_kernel(c, compact=compact, shared=shared,
                                           spherical=spherical),
                        launch=Launch(grid, block, lanes), boys=boys).run(
            n_cell=n_cell, n_bra_rec=cls.n_bra_rec,
            n_aux_rec=cls.n_aux_rec, n_ao=n_ao, n_blk=n_blk,
            aux0=aux0, row0=win.start, n_row=len(win), X=X, **arrs)["X"]
        ran.append(c)
    return X, tuple(ran)


def run_d2metric(aux, nuclei, W, *, boys, classes: Iterable | None = None,
                threads: int = 7, H: np.ndarray | None = None,
                lowstack: bool | None = None, engine: Engine = Engine.MMD):
    if engine is Engine.HGP and lowstack is not None:
        raise ValueError("the HGP d2metric twin has one form")
    want = None if classes is None else set(classes)
    n = len(nuclei)
    H = np.zeros((n, 3, n, 3)) if H is None else H
    ran = []
    for cls in metric_classes(aux):
        if want is not None and (cls.lP, cls.lQ) not in want:
            continue
        grid, block = launch_shape(cls.n_pair, threads)
        kernel = (build_hgd2metric_kernel((cls.lP, cls.lQ))
                  if engine is Engine.HGP else
                  build_d2metric_kernel((cls.lP, cls.lQ), lowstack=lowstack))
        H = Interpreter(kernel,
                        launch=Launch(grid, block, 1), boys=boys).run(
            n_pair=cls.n_pair, n_rec=cls.n_rec, n_aux=aux.n_ao,
            n_atom=len(H), M=np.asarray(W, dtype=float), H=H,
            **metric_arrays(cls, aux, nuclei))["H"]
        ran.append((cls.lP, cls.lQ))
    return H, tuple(ran)


def run_d2eri3(basis, aux, nuclei, Gam, *, boys,
               classes: Iterable | None = None, lanes: int = 4,
               H: np.ndarray | None = None, lowstack: bool | None = None,
               compact: bool = False, shared: bool = False,
               span: bool = False, window: int | None = None,
               bra_slots: int | None = None,
               engine: Engine = Engine.MMD, threads: int = 7,
               spherical: bool = False, pair_lane: bool | None = None,
               max_dens: int = 1):
    """The d2 `(mn|P)` kernels on `geri3`'s arrays, into `H[n_atom, 3,
    n_atom, 3]`, one warp of `lanes` per cell (`kernel_d2eri3.launch_shape`);
    `lowstack`, `compact`, `shared`, `span`, `window`, `bra_slots` and
    `pair_lane` are
    `build_d2eri3_kernel`'s. `engine=
    Engine.HGP` launches the HGP twin (`hessian.kernel_hgd2eri3`, one
    form) on the same arrays, one thread per cell (`kernel_hgeri3`'s
    mapping, `threads` a block). `spherical=True` runs `ssd2eri3_`, `Gam`
    spherical on all three indices (THE SPHERICAL-GAMMA INPUT).
    `max_dens > 1` builds SEVERAL DENSITIES' kernel and launches it at
    `n_dens = len(Gam)`, `Gam[d]` into `H[d, n_atom, 3, n_atom, 3]`."""
    if engine is Engine.HGP and lowstack is not None:
        raise ValueError("the HGP d2eri3 twin has one form")
    want = None if classes is None else set(classes)
    n = len(nuclei)
    many = max_dens > 1
    if H is None:
        H = np.zeros(((len(Gam),) if many else ()) + (n, 3, n, 3))
    ran = []
    for cls in eri3_classes(basis, aux):
        c = (cls.la, cls.lb, cls.lP)
        if want is not None and c not in want:
            continue
        if engine is Engine.HGP:
            grid, block = launch_shape(cls.n_cell, threads)
            launch = Launch(grid, block, 1)
            kernel = build_hgd2eri3_kernel(c)
        else:
            grid, block = d2eri3_shape(cls.n_cell, lanes)
            launch = Launch(grid, block, lanes)
            kernel = build_d2eri3_kernel(c, lowstack=lowstack,
                                         compact=compact, shared=shared,
                                         span=span, window=window,
                                         bra_slots=bra_slots,
                                         spherical=spherical,
                                         pair_lane=pair_lane,
                                         max_dens=max_dens)
        arrs = eri3_arrays(cls, basis, aux, nuclei)
        n_ao, n_aux = basis.n_ao, aux.n_ao
        if spherical:
            arrs = to_spherical(arrs, basis, aux)
            n_ao, n_aux = n_spherical(basis), n_spherical(aux)
        H = Interpreter(kernel, launch=launch, boys=boys).run(
            n_cell=cls.n_cell, n_bra_rec=cls.n_bra_rec,
            n_aux_rec=cls.n_aux_rec, n_ao=n_ao, n_aux=n_aux,
            n_atom=n, M=np.asarray(Gam, dtype=float), H=H,
            **({"n_dens": len(Gam)} if many else {}), **arrs)["H"]
        ran.append(c)
    return H, tuple(ran)


def run_dneri3(basis, aux, nuclei, Gam, order: int, *, boys,
               classes: Iterable | None = None, lanes: int = 4,
               T: np.ndarray | None = None, spherical: bool = False,
               **form):
    """The order-`order` (3, 4) `(mn|P)` kernels (`hessian.kernel_dneri3`)
    on `geri3`'s arrays, into `T[n_atom, 3] * order`, one warp of `lanes`
    per cell; `classes` are `(la, lb, lP)` triples. `spherical=True` runs
    `ssd{order}eri3_`, `Gam` spherical on all three indices; `form` goes to
    `build_dneri3_kernel` (`span`, `window`, `bra_slots`)."""
    want = None if classes is None else set(classes)
    n = len(nuclei)
    T = np.zeros((n, 3) * order) if T is None else T
    ran = []
    for cls in eri3_classes(basis, aux):
        c = (cls.la, cls.lb, cls.lP)
        if want is not None and c not in want:
            continue
        grid, block = dneri3_shape(cls.n_cell, lanes)
        kernel = build_dneri3_kernel((order, *c), spherical=spherical,
                                     **form)
        arrs = eri3_arrays(cls, basis, aux, nuclei)
        n_ao, n_aux = basis.n_ao, aux.n_ao
        if spherical:
            arrs = to_spherical(arrs, basis, aux)
            n_ao, n_aux = n_spherical(basis), n_spherical(aux)
        T = Interpreter(kernel, launch=Launch(grid, block, lanes),
                        boys=boys).run(
            n_cell=cls.n_cell, n_bra_rec=cls.n_bra_rec,
            n_aux_rec=cls.n_aux_rec, n_ao=n_ao, n_aux=n_aux,
            n_atom=n, M=np.asarray(Gam, dtype=float), T=T, **arrs)["T"]
        ran.append(c)
    return T, tuple(ran)
