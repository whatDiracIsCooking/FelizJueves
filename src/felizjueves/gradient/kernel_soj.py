"""The spin-orbit Coulomb matrix on McMurchie-Davidson: `Target.SOJ` (#819),
the J chain's bra back-transform with the curl applied and scattered into
`(m, n)`.

    build_soj_kernel(spec | (la, lb)) -> Kernel   one per bra class
    soj_name(spec | (la, lb))         -> str      soj_{la}{lb}
    soj_spec(la, lb)                  -> Spec     the class's d0 SOJ key
    soj_pq_spec(la, lb, lc, ld)       -> Spec     the [p|q] class it reads
    n_p2(la, lb)                      -> int      Jp's second extent
    launch_shape(n_rec, threads)      -> (grid, block)

WHAT IT WRITES. With `W_k(mn|ls) = ((nabla m x nabla n)_k | ls)`, libcint's
`int2e_p1vxp1` in libcint's sign (no `i`, no `alpha^2/2`;
docs/implementation/spin_orbit.md), and a symmetric density `D`,

    J[k, m, n] = SUM_ls D_ls W_k(mn|ls),     k = x, y, z outermost,

antisymmetric in `(m, n)`. `gradient.host_so.so_j` is its host reference.

THE ROUTE: one centre derivative and one raise. `nabla` acts on electron
1's coordinate, so `d_r m = -d_A m` and `d_r n = -d_B n`, and by
translation `d_B (mn) = -d_r (mn) - d_A (mn)` on the pair distribution:

    (d_i m)(d_j n) = d_A,i d_B,j (mn) = -d_A,i d_r,j (mn) - d_A,i d_A,j (mn)

The last term is symmetric in `(i, j)` and the cross product removes it.
With `mn = SUM_t E^{ab}_t Lambda_t` and `d_r,j Lambda_t = -Lambda_{t+1_j}`
(`Lambda_t = d_P^t Lambda_0`), and `J_t = SUM_ls (Lambda_t|ls) D_ls` the
J chain's pre-contracted ket vector,

    W_k(ab|D) = s eps_kij SUM_t (dA_i E^{ab})_t Jp[row, t + 1_j]

with `dA_i E^{ab}_t = 2 alpha E^{a+1_i,b}_t - a_i E^{a-1_i,b}_t`, the
Cartesian rule of `gjab` / `jx`. So per bra record (one thread) and block
row `(a, b)` the six sums

    S_ij = 2 alpha SUM_t E^{a+1_i,b}_t Jp[t + 1_j]
           - a_i SUM_t E^{a-1_i,b}_t Jp[t + 1_j],      i != j

each rolled over the per-axis tables one index up on the bra
(`e_fragment.rolled_e_sum`, `up=j` the Hermite shift), and

    w_k  = s (S_ij - S_ji),   (i, j, k) cyclic
    J[k, oa + a, ob + b] += w_k
    J[k, ob + b, oa + a] += s (S_ji - S_ij)     the mirror, -w_k exactly

`Jp` reaches Hermite order `L + 2` (`|t| <= L + 1`, raised once more):
`soj_pq_spec` is the d0 `[p|q]` with the bra raised by two, one order above
`jx_pq_spec`'s. A DIAGONAL SHELL PAIR (`off_a == off_b`, so `la == lb`)
writes the direct term alone, every `(a, b)`: its records are every
ORDERED primitive pair, so the mirror of `(a, b)` at `(p, q)` is the
direct term of `(b, a)` at `(q, p)` -- `kernel_jx`'s rule, and `jab`'s
offset test.

ONE FORM, ROLLED (`jx`'s): the record head and per-axis tables at `(la +
1, lb + 1)` (`kernel_g1e.record_head`, no atoms; the `B` exponent is not
read, so `eb2` is dropped from the head and `eb_ket` is no parameter),
then per block row the six sums and six `AtomicAdd`s.

THE PARAMETER BLOCK, `kernel_jx`'s without `eb_ket`:

    params  n_rec n_ao n_rows (I32)
            zeta_ab[n_rec]  XPA[n_rec, 3]  XPB[n_rec, 3]  s  ea_bra
            off_a  off_b  row  [n_rec]  (I32)
            Jp[n_rows, n_p2]      J_p at order L + 2 (soj_pq_spec's buffer)
            J[3, n_ao, n_ao]      (OUT, read and AtomicAdd-ed)

`J` is ZEROED BY THE CALLER; every record only adds.

ROUND-OFF, NOT BITWISE, against `gradient.host_so.so_j`, which builds each
quartet from shifted-`l` Cartesian classes of the host ERI; the bound is
in test/test_kernel_soj.py.

A builder: vendor-neutral IR. It imports neither `ao/` nor the host
references nor the interpreter nor `reference/`.
"""

from __future__ import annotations

from felizjueves.gradient.kernel_g1e import (
    REC,
    launch_shape,
    lowstack_rows,
    record_head,
)
from felizjueves.ir import (
    Assign,
    AtomicAdd,
    Call,
    Decl,
    Expr,
    Fn,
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
    "ATOMIC_REASON",
    "ZEROED_J",
    "build_soj_kernel",
    "launch_shape",
    "n_p2",
    "soj_name",
    "soj_pq_spec",
    "soj_spec",
]

ATOMIC_REASON = (
    "AtomicAdd: several primitive records of one bra shell pair add into the "
    "same J elements, and the mirror (n, m) too (kernel_jab's reason)")

ZEROED_J = (
    "PRECONDITION: J is zeroed by the caller before the first SOJ launch of "
    "a build; this kernel only adds")

_DIAGONAL = (
    "diagonal bra shell pair (off_a == off_b): the direct term alone, every "
    "(a, b) -- the mirror of (a, b) at primitives (p, q) is the direct term "
    "of (b, a) at (q, p), a record of its own")

# (i, j) per output axis k: eps_kij = +1
_CYCLIC = ((1, 2), (2, 0), (0, 1))


def soj_spec(la: int, lb: int) -> Spec:
    """The bra pair class `(la, lb)`, `Target.SOJ` at order 0."""
    return Spec(Operator.COULOMB, 0, (la, lb), Target.SOJ)


def soj_pq_spec(la: int, lb: int, lc: int, ld: int) -> Spec:
    """The d0 `[p|q]` class whose `J_p` bra class `(la, lb)` reads against
    ket class `(lc, ld)`: the bra raised by two (module docstring)."""
    return Spec(Operator.COULOMB, 0, (la + 2, lb, lc, ld), Target.J)


def n_p2(la: int, lb: int) -> int:
    """The second extent of `Jp`: the Hermite functions of order `L + 2`."""
    return len(hermite_targets(la + lb + 2))


def _class(cls: Spec | tuple[int, int]) -> tuple[int, int]:
    spec = cls if isinstance(cls, Spec) else soj_spec(*cls)
    if spec.target is not Target.SOJ:
        raise ValueError(f"{spec.key()} is not a Target.SOJ key")
    if spec.levers:
        raise ValueError(f"{spec.key()}: the SOJ kernel takes no levers")
    la, lb = spec.am
    return la, lb


def soj_name(cls: Spec | tuple[int, int]) -> str:
    """The name `build_soj_kernel(cls)` gives its kernel, unbuilt."""
    la, lb = _class(cls)
    return f"soj_{la}{lb}"


def _c(fn: Fn, *args: Expr) -> Call:
    return Call(fn, args)


def _sums(la: int, lb: int, a: tuple[Expr, Expr, Expr],
          b: tuple[Expr, Expr, Expr]) -> list[Stmt]:
    """`S{i}{j}` for every `i != j` (module docstring)."""
    def read(h: Expr) -> Expr:
        return Index("Jp", (Var("jr"), h))

    out: list[Stmt] = []
    for i in range(3):
        up = tuple(_c(Fn.ADD, a[d], Lit(1)) if d == i else a[d]
                   for d in range(3))
        lo = tuple(_c(Fn.SUB, a[d], Lit(1)) if d == i else a[d]
                   for d in range(3))
        for j in range(3):
            if j == i:
                continue
            s, hi, dn = f"S{i}{j}", f"h{i}{j}", f"l{i}{j}"
            out += [
                *ef.rolled_e_sum(la + 1, lb + 1, up, b, read, hi,
                                 tag=f"p{i}{j}", up=j),
                Decl(dn, Scalar.F64, init=Lit(0.0)),
                If(_c(Fn.LT, Lit(0), a[i]), (
                    *ef.rolled_e_sum(la + 1, lb + 1, lo, b, read,
                                     f"m{i}{j}", tag=f"q{i}{j}", up=j),
                    Assign(Var(dn), _c(Fn.MUL, a[i], Var(f"m{i}{j}"))),
                )),
                Decl(s, Scalar.F64, init=_c(
                    Fn.SUB, _c(Fn.MUL, Var("ea2"), Var(hi)), Var(dn))),
            ]
    return out


def _rows(la: int, lb: int) -> list[Stmt]:
    """Per block row `(a, b)`: the six sums, the curl and the scatter."""
    def at(k: int, row: Expr, col: Expr) -> Index:
        return Index("J", (Lit(k), row, col))

    m = _c(Fn.ADD, Var("oa"), Var("ra"))
    n = _c(Fn.ADD, Var("ob"), Var("rb"))

    def elem(a: tuple[Expr, Expr, Expr], b: tuple[Expr, Expr, Expr]
             ) -> tuple[Stmt, ...]:
        curl = []
        for k, (i, j) in enumerate(_CYCLIC):
            curl += [
                Decl(f"w{k}", Scalar.F64, init=_c(Fn.MUL, Var("sk"), _c(
                    Fn.SUB, Var(f"S{i}{j}"), Var(f"S{j}{i}")))),
                Decl(f"v{k}", Scalar.F64, init=_c(Fn.MUL, Var("sk"), _c(
                    Fn.SUB, Var(f"S{j}{i}"), Var(f"S{i}{j}")))),
            ]
        direct = tuple(AtomicAdd(at(k, m, n), Var(f"w{k}")) for k in range(3))
        mirror = tuple(AtomicAdd(at(k, n, m), Var(f"v{k}")) for k in range(3))
        return (
            Decl("rb", Scalar.I32, init=ef.cartesian_index("b")),
            *_sums(la, lb, a, b),
            *curl,
            Note(ATOMIC_REASON),
            *direct,
            *((If(Var("offd"), mirror),) if la == lb else mirror),
        )

    out: list[Stmt] = []
    if la == lb:
        out += [
            Note(_DIAGONAL),
            Decl("offd", Scalar.I32, init=_c(
                Fn.ADD, _c(Fn.LT, Var("oa"), Var("ob")),
                _c(Fn.LT, Var("ob"), Var("oa")))),
        ]
    out += [
        Note("per block row (a, b): S_ij = SUM_t (dA_i E^{ab})_t Jp[row, t "
             "+ 1_j] (the Cartesian rule, 2 alpha E^{a+1_i,b} - a_i "
             "E^{a-1_i,b}), each rolled over the per-axis tables "
             "(e_fragment.rolled_e_sum, up = j); Hermite order "
             f"{la + lb + 2}; w_k = s (S_ij - S_ji), (i, j, k) cyclic; "
             "J[k, m, n] += w_k, J[k, n, m] -= w_k"),
        lowstack_rows(la, lb, elem),
    ]
    return out


def build_soj_kernel(cls: Spec | tuple[int, int], *,
                     name: str | None = None) -> Kernel:
    """The spin-orbit Coulomb matrix, one bra pair class.

    `cls` is a `Target.SOJ` `Spec` (order 0) or `(la, lb)`. See the module
    docstring.
    """
    la, lb = _class(cls)
    head = [s for s in record_head(la + 1, lb + 1, interleaved=True,
                                   atoms=False)
            if not (isinstance(s, Decl) and s.name == "eb2")]
    head.append(Decl("jr", Scalar.I32, init=Index("row", (Var(REC),))))
    per_rec = (*head, *_rows(la, lb))
    body: tuple[Stmt, ...] = (
        Note(f"spin-orbit Coulomb matrix, bra class (la, lb) = ({la}, {lb}): "
             "J[k, m, n] += s eps_kij SUM_t (dA_i E^mn)_t J_{t + 1_j}, and "
             "its mirror J[k, n, m] (felizjueves.gradient.kernel_soj)"),
        Note(ZEROED_J),
        Note("launch: one thread per bra primitive-pair record"),
        Decl(REC, Scalar.I32, init=_c(Fn.ADD, Call(Fn.THREAD_X), _c(
            Fn.MUL, Call(Fn.BLOCK_X), Call(Fn.BLOCK_DIM_X)))),
        If(_c(Fn.LT, Var(REC), Var("n_rec")), per_rec),
    )
    nr, nao, nrows = Var("n_rec"), Var("n_ao"), Var("n_rows")

    def f64(nm: str, shape: tuple[Expr, ...]) -> Param:
        return Param(nm, Scalar.F64, array=True, shape=shape)

    def i32(nm: str) -> Param:
        return Param(nm, Scalar.I32, array=True, shape=(nr,))

    params = (
        Param("n_rec", Scalar.I32),
        Param("n_ao", Scalar.I32),
        Param("n_rows", Scalar.I32),
        f64("zeta_ab", (nr,)),
        f64("XPA", (nr, Lit(3))),
        f64("XPB", (nr, Lit(3))),
        f64("s", (nr,)),
        f64("ea_bra", (nr,)),
        i32("off_a"),
        i32("off_b"),
        i32("row"),
        f64("Jp", (nrows, Lit(n_p2(la, lb)))),
        Param("J", Scalar.F64, array=True, intent=Intent.OUT,
              shape=(Lit(3), nao, nao)),
    )
    return Kernel(name or soj_name((la, lb)), params, body)
