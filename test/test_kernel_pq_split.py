"""The `[p|q]` kernel past the one-batch reach and over several densities
(#796, `mmd.kernel.build_pq_split`, `max_dens`), interpreted.

THE WITNESS is the one-batch kernel itself (`build_pq_kernel`), already
held to `reference.pq` (test/test_kernel.py) and to libcint through the J
chain: the split form computes the same `J_p` from the same recurrence,
each `p` by one chunk of one batch (or summed over the batches that touch
it), so

- SPLIT, ONE BATCH: every chunk count is `==` the one-batch kernel (a `p`
  is contracted by exactly one chunk, in the same order, into a zeroed
  `J`: one add of the same sum);
- SPLIT, SEVERAL BATCHES: within 16 eps of `test_kernel.py`'s scale (the
  batches' partial sums of one `p` add in another order);
- SEVERAL DENSITIES: each density `==` that density's `max_dens = 1`
  launch, the one-batch and the split forms, `n_dens` below and at
  `max_dens`.

Small classes on synthetic records (`test_kernel._inputs`), and the
classes `kernel_gjab.PQ_SPLIT` chose at g where the interpreter is quick
(`slow` above `FAST_L_MAX` by `tiers.by_l`).
"""

from __future__ import annotations

import numpy as np
import pytest
from test_kernel import _inputs, _reference
from tiers import by_l

from felizjueves.ir import AtomicAdd, Decl, Space, walk
from felizjueves.ir.interp import Interpreter, Launch
from felizjueves.mmd.kernel import (
    JSH,
    batch_contraction,
    build_pq_kernel,
    build_pq_kernels,
    build_pq_split,
    builder_plan,
    chunks,
    launch_shape,
    pq_shared_bytes,
)
from felizjueves.reference.boys import boys
from felizjueves.spec import Operator, Spec, Target

EPS = 2.0 ** -52


def _spec(lp: int, lq: int, n_batches: int = 1) -> Spec:
    return Spec(Operator.COULOMB, 0, (lp, 0, lq, 0), Target.J, (), n_batches)


def _launch(kernels, args: dict, lanes: int = 4) -> np.ndarray:
    grid, block = launch_shape(args["n_bra"], lanes)
    J = np.zeros_like(args["J"])
    for k in kernels:
        J = Interpreter(k, launch=Launch(grid, block, lanes),
                        boys=boys).run(**{**args, "J": J})["J"]
    return J


def test_chunks_cut_contiguously_and_refuse_an_empty_piece() -> None:
    assert chunks(tuple(range(7)), 3) == ((0, 1, 2), (3, 4), (5, 6))
    assert chunks(tuple(range(2)), 2) == ((0,), (1,))
    for bad in (0, 3, 1.0):
        with pytest.raises(ValueError, match="n_chunks"):
            chunks(tuple(range(2)), bad)


@pytest.mark.parametrize("case", [
    by_l(c, c[0] + c[1], id=f"p{c[0]}q{c[1]}c{c[2]}")
    for c in [(1, 1, 2), (2, 1, 3), (3, 2, 5), (2, 2, 10), (4, 0, 7)]])
def test_one_batch_chunked_is_the_one_batch_kernel(case) -> None:
    lp, lq, n = case
    spec = _spec(lp, lq)
    args = _inputs(spec, n_bra=3, n_ket=4, seed=796 + lp)
    ks = build_pq_split(spec, n)
    assert len(ks) == n
    assert np.array_equal(_launch(ks, args),
                          _launch((build_pq_kernel(spec),), args))


@pytest.mark.parametrize("case", [
    by_l(c, c[0] + c[1], id=f"p{c[0]}q{c[1]}b{c[2]}c{c[3]}")
    for c in [(2, 2, 3, 2), (3, 1, 3, 3), (3, 3, 6, 2)]])
def test_batched_and_chunked_is_the_reference(case) -> None:
    lp, lq, nb, n = case
    spec = _spec(lp, lq, nb)
    args = _inputs(spec, n_bra=2, n_ket=3, seed=7 + nb)
    ks = build_pq_split(spec, n)
    assert len(ks) == nb * n
    want, scale = _reference(spec, args)
    got = _launch(ks, args)
    assert np.abs(got - want).max() <= 16 * EPS * scale.max()
    batches = _launch(build_pq_kernels(spec), args)
    assert np.abs(got - batches).max() <= 16 * EPS * scale.max()


def test_the_split_form_is_atomic_and_its_shared_footprint_is_its_chunk():
    spec = _spec(4, 2)
    (dag,) = builder_plan(spec).dags
    n_p = len(batch_contraction(spec, dag))
    ks = build_pq_split(spec, 3)
    sizes = [len(c) for c in chunks(batch_contraction(spec, dag), 3)]
    assert sum(sizes) == n_p == 35
    for k, n in zip(ks, sizes, strict=True):
        assert k.name.startswith("pq_L6_p4_q2_c")
        assert pq_shared_bytes(k, 32) == n * 32 * 8
        assert sum(isinstance(s, AtomicAdd) for s in walk(k.body)) == n
    assert pq_shared_bytes(build_pq_kernel(spec), 32) == n_p * 32 * 8
    names = [k.name for k in build_pq_split(_spec(4, 2, 3), 2)]
    assert len(set(names)) == 6 and all("_c" in n for n in names)


# --- several densities ---------------------------------------------------------


def _dens_args(spec: Spec, n_dens: int, seed: int) -> tuple[dict, list[dict]]:
    """One launch's arguments over `n_dens` densities, and each density's
    one-density arguments (same records)."""
    base = _inputs(spec, n_bra=3, n_ket=4, seed=seed)
    rng = np.random.default_rng(seed + 1)
    D = rng.uniform(-1.0, 1.0, (n_dens, *base["D"].shape))
    many = {**base, "n_dens": n_dens, "D": D,
            "J": np.zeros((n_dens, *base["J"].shape))}
    return many, [{**base, "D": D[d].copy()} for d in range(n_dens)]


@pytest.mark.parametrize("case", [
    by_l(c, c[0] + c[1], id=f"p{c[0]}q{c[1]}d{c[2]}of{c[3]}")
    for c in [(0, 0, 3, 3), (1, 2, 2, 4), (2, 2, 4, 4), (3, 1, 1, 8)]])
def test_each_density_is_its_one_density_launch(case) -> None:
    lp, lq, n_dens, max_dens = case
    spec = _spec(lp, lq)
    many, ones = _dens_args(spec, n_dens, seed=lp * 10 + lq)
    got = _launch((build_pq_kernel(spec, max_dens=max_dens),), many)
    one = build_pq_kernel(spec)
    for d in range(n_dens):
        assert np.array_equal(got[d], _launch((one,), ones[d])), d


def test_each_density_of_the_split_form_is_its_split_launch() -> None:
    spec = _spec(2, 2, 3)
    many, ones = _dens_args(spec, 3, seed=11)
    got = _launch(build_pq_split(spec, 2, max_dens=4), many)
    for d in range(3):
        assert np.array_equal(got[d], _launch(build_pq_split(spec, 2),
                                              ones[d])), d


def test_several_densities_accumulate_locally_and_name_themselves() -> None:
    spec = _spec(3, 2)
    k = build_pq_kernel(spec, max_dens=8)
    assert k.name == "pq_L5_p3_q2_d8"
    assert [p.name for p in k.params][:3] == ["n_bra", "n_ket", "n_dens"]
    decls = {s.name: s for s in walk(k.body) if isinstance(s, Decl)}
    assert JSH not in decls and decls["Jl"].space is Space.LOCAL
    assert decls["Jl"].shape[0].value == 8 * 20
    assert pq_shared_bytes(k, 32) == 0
    assert build_pq_kernel(spec, max_dens=1) == build_pq_kernel(spec)
    for bad in (0, 1.5):
        with pytest.raises(ValueError, match="max_dens"):
            build_pq_kernel(spec, max_dens=bad)
    with pytest.raises(ValueError, match="kernel-body lever"):
        build_pq_kernel(Spec(Operator.COULOMB, 0, (1, 0, 1, 0), Target.J,
                             ("fused",)), max_dens=2)


# --- the measured splits (kernel_gjab.PQ_SPLIT), against the reference ---------


def _split_cases():
    from felizjueves.gradient.kernel_gjab import PQ_SPLIT
    out = [((9, 0), (1, 2))]
    out += [(c, v) for c, v in sorted(PQ_SPLIT.items()) if c != (9, 0)
            and c[1] <= 4]
    return [pytest.param(c, v, marks=pytest.mark.slow,
                         id=f"p{c[0]}q{c[1]}b{v[0]}c{v[1]}")
            for c, v in out]


@pytest.mark.parametrize(("cls", "form"), _split_cases())
def test_a_refused_class_split_is_the_reference(cls, form) -> None:
    """The split form of a class the one-batch `[p|q]` cannot serve, on
    `test_kernel.py`'s synthetic records, against `reference.pq` (16 eps of
    its scale) and the one-batch kernel (the interpreter has no shared or
    stack limit): every refused class with `lq <= 4` the interpreter
    finishes quickly; the larger are held by their batches' and chunks'
    rule, the same code (`test_batched_and_chunked_is_the_reference`)."""
    (lp, lq), (nb, nc) = cls, form
    spec = _spec(lp, lq, nb)
    args = _inputs(spec, n_bra=2, n_ket=2, seed=lp + lq)
    want, scale = _reference(spec, args)
    got = _launch(build_pq_split(spec, nc), args)
    assert np.abs(got - want).max() <= 16 * EPS * scale.max()
