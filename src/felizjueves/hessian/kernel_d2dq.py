"""The ket second-derivative densities: `Target.DQ` at `derivative_order =
2`, the J chain's pre-contraction differentiated twice on the ket's
centres (#809).

    build_d2dq_kernel(spec | (lc, ld)) -> Kernel   one per ket pair class
    d2dq_name(spec | (lc, ld))         -> str      d2dq_{lc}{ld}
    d2dq_spec(lc, ld)                  -> Spec     the class's d2 key
    n_q2(lc, ld)                       -> int      D2's last extent
    KET_COMPONENTS                                 the 21 slabs, in order
    launch_shape(n_rec, threads)       -> (grid, block)

What the third derivative's bra-ket-ket term contracts the `[p|q]` kernel
with (`kernel_d3jab`; `hessian.host_d3`, COULOMB). `kernel_hdq`'s rolled
form one order up: per ket primitive-pair record (one thread; `gamma` on
the first shell `c`, `delta` on the second `d`, the record scalar `s`),
the weights at `M = D` (`D_cd + D_dc` off the diagonal), the per-axis
tables at `(lc + 2, ld + 2)`, and per component `n` of `KET_COMPONENTS`
(the 21 sorted pairs of slots `(X, k), (Y, l)`, `X, Y` in `A` = `c`, `B` =
`d`, in `hessian.host_d3.components(2)`'s order):

    D2[n, rec, i] = s SUM_r w_r PROD_d (word_d E^{cd})^r_{t_i}

over `t_i` in `hermite_targets(lc + ld + 2)`, `word_d` the component's
sides on axis `d` (`dX_k dY_l` on one axis when `k == l`); every element
of the record's slab is stored, `0.0` where no row reaches.

ROLLED ONLY: `kernel_hdq`'s rolled pieces (`fill_factors`,
`rolled_terms`), the operated per-axis factors `F{op}[d, t]` for `op` in
`"" A B AA AB BB` (`kernel_h1e.operated_value`), and the 21 densities
accumulated row by row in `block_rows` order: the same sums in the
same order as `hessian.host_d3.ket_second_derivative_records` up to the
association of the per-axis product, so held to it within round-off
(test/test_kernel_d3jab.py; measured bitwise through (dd)). The densities
accumulate IN PLACE in the record's own slab of `D2` (zeroed first, scaled
by `s` last): a local `HD[21 n_q2]` was 14 KB of `sm_86` stack at (dd).

WHAT THE CALLER DOES WITH IT. Slab `n = ((X, k), (Y, l))` is a ket of the
ordered atom-axis pair `((atom_X, k), (atom_Y, l))` and, when the two
slots differ, of `((atom_Y, l), (atom_X, k))` too (the host gathers;
`hessian.host_d3.coulomb_d2kets` is its reference). The `[p|q]` kernel of
`kernel_d3jab.d3jab_pq1_spec`'s class runs once per such pair over its
kets. The kernel never reads an atom.

THE PARAMETER BLOCK is `kernel_hdq`'s, `D2[21, n_rec, n_q2]` its output.

A builder: vendor-neutral IR. It imports neither `ao/` nor
`hessian.host_d3` nor the interpreter nor `reference/`.
"""

from __future__ import annotations

import itertools

from felizjueves.gradient.kernel_g1e import (
    REC,
    launch_shape,
    lowstack_differ,
    lowstack_rows,
    lowstack_weight,
    record_head,
)
from felizjueves.hessian.kernel_h1e import f_array
from felizjueves.hessian.kernel_hdq import fill_factors, rolled_terms
from felizjueves.ir import (
    Assign,
    Call,
    Decl,
    Expr,
    Fn,
    For,
    If,
    Index,
    Intent,
    Kernel,
    Lit,
    Note,
    Param,
    Scalar,
    Stmt,
    Var,
)
from felizjueves.mmd import e_fragment as ef
from felizjueves.plan.targets import hermite_targets
from felizjueves.spec import Operator, Spec, Target

__all__ = [
    "KET_COMPONENTS",
    "OPS2",
    "build_d2dq_kernel",
    "d2dq_name",
    "d2dq_spec",
    "launch_shape",
    "n_q2",
    "slot_ops",
]

Slot = tuple[str, int]

# The six slots of a pair, sorted, and their sorted multisets of two: the
# 21 slabs of D2 (hessian.host_d3.components(2)'s order).
SLOTS: tuple[Slot, ...] = tuple((s, k) for s in "AB" for k in range(3))
KET_COMPONENTS: tuple[tuple[Slot, Slot], ...] = tuple(
    itertools.combinations_with_replacement(SLOTS, 2))

OPS2 = ("", "A", "B", "AA", "AB", "BB")  # every per-axis word of <= 2

_UNREAD = frozenset({"aa", "ab"})


def slot_ops(slots) -> tuple[str, str, str]:
    """The per-axis word of a multiset of slots `(side, axis)`: its sides
    on each axis, sorted."""
    return tuple("".join(sorted(s for s, k in slots if k == d))
                 for d in range(3))  # type: ignore[return-value]


def d2dq_spec(lc: int, ld: int) -> Spec:
    """The ket pair class `(lc, ld)` at derivative order 2, `Target.DQ`."""
    return Spec(Operator.COULOMB, 2, (lc, ld), Target.DQ)


def n_q2(lc: int, ld: int) -> int:
    """`D2`'s last extent: the Hermite functions of order `lc + ld + 2`."""
    return len(hermite_targets(lc + ld + 2))


def _class(cls: Spec | tuple[int, int]) -> tuple[int, int]:
    spec = cls if isinstance(cls, Spec) else d2dq_spec(*cls)
    if spec.target is not Target.DQ or spec.derivative_order != 2:
        raise ValueError(f"{spec.key()} is not a d2 Target.DQ key")
    if spec.levers:
        raise ValueError(f"{spec.key()}: the d3 kernels take no levers")
    lc, ld = spec.am
    return lc, ld


def d2dq_name(cls: Spec | tuple[int, int]) -> str:
    """The name `build_d2dq_kernel(cls)` gives its kernel, unbuilt."""
    lc, ld = _class(cls)
    return f"d2dq_{lc}{ld}"


def _c(fn: Fn, *args: Expr) -> Call:
    return Call(fn, args)


def _iadd(x: Expr, y: Expr) -> Call:
    return _c(Fn.ADD, x, y)


def _mul(x: Expr, y: Expr) -> Call:
    return _c(Fn.MUL, x, y)


def accumulate(comps, a, b, width: int, n_t: int, array: str, *,
               at=None) -> list[Stmt]:
    """`array[n n_t + idx(t)] += wt PROD_d (word_d E)_{t_d}` for the `n`-th
    of `comps`, rolled over the row's reachable `t` (`kernel_hdq`'s
    `first_densities`, any number of slots). `at(n, h)` overrides the
    element read and written (default `array[n n_t + h]`)."""
    out: list[Stmt] = []
    for n, comp in enumerate(comps):
        def acc(t, e: Expr, n=n) -> tuple[Stmt, ...]:
            h = ef.hermite_index(t)
            el = (at(n, h) if at is not None
                  else Index(array, (_iadd(Lit(n * n_t), h),)))
            return (Assign(el, _c(Fn.ADD, el, e)),)
        out.append(rolled_terms(slot_ops(comp), a, b, width, acc))
    return out


def build_d2dq_kernel(cls: Spec | tuple[int, int], *,
                      name: str | None = None) -> Kernel:
    """The ket second-derivative-density kernel of one ket pair class
    (module docstring). `cls` is a d2 `Target.DQ` `Spec` or `(lc, ld)`."""
    lc, ld = _class(cls)
    L = lc + ld
    width = L + 3  # one axis's operated factor, t <= a_d + b_d + 2
    n = n_q2(lc, ld)
    nc = len(KET_COMPONENTS)
    head = [s for s in record_head(lc + 2, ld + 2, interleaved=True)
            if not (isinstance(s, Decl) and s.name in _UNREAD)]

    rec = Var(REC)

    def d2(i: Expr, h: Expr) -> Index:
        return Index("D2", (i, rec, h))

    def elem(a, b) -> tuple[Stmt, ...]:
        return (*lowstack_weight(lc, ld),
                *fill_factors(OPS2, a, b, width, ld + 2, L + 4),
                *accumulate(KET_COMPONENTS, a, b, width, n, "D2",
                            at=lambda c, h: d2(Lit(c), h)))

    def loops(body: tuple[Stmt, ...]) -> For:
        return For("i", Lit(0), Lit(nc), Lit(1), (
            For("n", Lit(0), Lit(n), Lit(1), body),))

    per_rec: tuple[Stmt, ...] = (
        *head,
        Note("ROLLED: per block row, its weight read from M, the operated "
             "per-axis factors F{op}[d, t] and the 21 second-derivative "
             "densities accumulated in place in the record's own slab of "
             "D2 (no thread reads another's), as rolled loops"),
        *lowstack_differ(lc, ld),
        *(Decl(f_array(op), Scalar.F64, (Lit(3 * width),)) for op in OPS2),
        Note("D2[i, rec, n] = 0: every element of the slab stored"),
        loops((Assign(d2(Var("i"), Var("n")), Lit(0.0)),)),
        lowstack_rows(lc, ld, elem),
        Note("D2[i, rec, n] = s HD[i, n]"),
        loops((Assign(d2(Var("i"), Var("n")), _mul(
            Var("sk"), d2(Var("i"), Var("n")))),)),
    )
    body: tuple[Stmt, ...] = (
        Note(f"the ket second-derivative densities, ket class (lc, ld) = "
             f"({lc}, {ld}): the J chain's D_q differentiated twice on the "
             "ket's centres, 21 slabs (felizjueves.hessian, #809)"),
        Note("launch: one thread per ket primitive-pair record"),
        Decl(REC, Scalar.I32, init=_c(Fn.ADD, Call(Fn.THREAD_X), _mul(
            Call(Fn.BLOCK_X), Call(Fn.BLOCK_DIM_X)))),
        If(_c(Fn.LT, rec, Var("n_rec")), per_rec),
    )
    nr, nao = Var("n_rec"), Var("n_ao")

    def f64(nm: str, shape: tuple[Expr, ...]) -> Param:
        return Param(nm, Scalar.F64, array=True, shape=shape)

    def i32(nm: str) -> Param:
        return Param(nm, Scalar.I32, array=True, shape=(nr,))

    params = (
        Param("n_rec", Scalar.I32),
        Param("n_ao", Scalar.I32),
        f64("zeta_ab", (nr,)),
        f64("XPA", (nr, Lit(3))),
        f64("XPB", (nr, Lit(3))),
        f64("s", (nr,)),
        f64("ea_bra", (nr,)),
        f64("eb_ket", (nr,)),
        i32("off_a"),
        i32("off_b"),
        f64("M", (nao, nao)),
        Param("D2", Scalar.F64, array=True, intent=Intent.OUT,
              shape=(Lit(nc), nr, Lit(n))),
    )
    return Kernel(name or d2dq_name((lc, ld)), params, body)
