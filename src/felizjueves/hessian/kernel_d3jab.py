"""The Coulomb energy's third nuclear derivative: `Target.JAB` at
`derivative_order = 3`, the J chain's bra back-transform differentiated
three times (#809).

    build_d3jab_kernel(spec | (la, lb)) -> Kernel   one per bra pair class
    d3jab_name(spec | (la, lb))         -> str      d3jab_{la}{lb}
    d3jab_spec(la, lb)                  -> Spec     the class's d3 key
    d3jab_pq3_spec(la, lb, lc, ld)      -> Spec     the [p|q] class of Jp3
    d3jab_pq2_spec(la, lb, lc, ld)      -> Spec     the [p|q] class of Jk1
    d3jab_pq1_spec(la, lb, lc, ld)      -> Spec     the [p|q] class of Jk2
    n_p(la, lb, n)                      -> int      Hermite extent at L + n
    BRA_COMPONENTS[n]                               the n-slot components
    launch_shape(n_rec, threads)        -> (grid, block)

THE CHAIN (`hessian.host_d3`, COULOMB; `kernel_hjab`'s, one order up):

    T[x, y, z] = BBB(x, y, z) + BBK(x, y; z) + BBK(x, z; y) + BKK(x; y, z)

with `x` on the bra's centres. Three `J`s, each the ordinary d0 `[p|q]`
kernel, nothing in it new:

- `Jp3[row, t]`, the bra record's `J_p` three Hermite orders up, `|t| <=
  la + lb + 3`: class `d3jab_pq3_spec = (la + 3, lb | lc, ld)` over the J
  chain's kets (`DQ` at d0, unchanged);
- `Jk1[C, l, row, t]`, two orders up: class `d3jab_pq2_spec = (la + 2, lb |
  lc + 1, ld)` run once per atom `C` and axis `l` over the kets touching
  `C`, each carrying its first-derivative density of `C` (`kernel_hdq`'s
  `D1`, gathered by the host as for the Hessian's `Jp1`);
- `Jk2[C, l, D, m, row, t]`, one order up: class `d3jab_pq1_spec = (la +
  1, lb | lc + 2, ld)` run once per ordered atom-axis pair over the
  second-derivative kets of that pair (`kernel_d2dq`'s `D2`, gathered by
  the host: `hessian.host_d3.coulomb_d2kets` is its reference). A pair
  with no ket reads zeros, which the caller stores.

Per bra record (one thread), with the weights at `M = D`, the per-axis
tables at `(la + 3, lb + 3)`, and per block row `(a, b)` (`kernel_g1e.
lowstack_rows`, weight `wt` from `M`) the operated per-axis factors
`F{op}[d, t]` for every sorted word `op` of at most three sides
(`kernel_h1e.operated_value`):

    h3[c] += wt SUM_t PROD_d F{word_d(c)}[d, t_d] Jp3[row, t]   56 c's
    H1[c, t] += wt PROD_d F{word_d(c)}[d, t_d]                    6 c's

(`c` a sorted multiset of slots `(side, axis)`, `BRA_COMPONENTS`), then

    T[s1, s2, s3] += s h3[c]          every distinct ordering of c's slots
    for C, l, D, m, k (run time):
      T[(X, k), (C, l), (D, m)] += s SUM_t H1[(X, k), t] Jk2[C, l, D, m, row, t]
    per 2-slot c (21 passes over the rows, each filling only the words
    the component needs):
      H2[t] = SUM_rows wt PROD_d F{word_d(c)}[d, t_d]
      for C, l (run time):
        v = s SUM_t H2[t] Jk1[C, l, row, t]
        T[s1, s2, (C, l)] += v,  T[s1, (C, l), s2] += v  both orderings

One pass a component keeps a single `H2[n_p2]` live instead of `21 n_p2`
doubles (that local alone was 14 KB of `sm_86` stack at (dd)).

the slots' atoms `atom_a` (side `A`) and `atom_b` (side `B`). The result
is the whole skeleton `d3 E_J` -- no half, no factor 2.

ROLLED ONLY (the d2 kernels' #690 form, one order up): no named density,
the components' sums rolled per row. Round-off, not bitwise, against
`hessian.host_d3.coulomb_cubic`; the bound is in test/test_kernel_d3jab.py.

THE PARAMETER BLOCK, `kernel_hjab`'s with the three `J`s and `T`:

    params  n_rec n_ao n_atom n_rows (I32)
            zeta_ab[n_rec]  XPA[n_rec, 3]  XPB[n_rec, 3]  s  ea_bra  eb_ket
            off_a  off_b  row  atom_a  atom_b  [n_rec]  (I32)
            Jp3[n_rows, n_p3]
            Jk1[n_atom, 3, n_rows, n_p2]
            Jk2[n_atom, 3, n_atom, 3, n_rows, n_p1]
            M[n_ao, n_ao]
            T[n_atom, 3, n_atom, 3, n_atom, 3]   (OUT, read and AtomicAdd-ed)

`T` is ZEROED BY THE CALLER; every record only adds.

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
from felizjueves.hessian.kernel_d2dq import SLOTS, accumulate, slot_ops
from felizjueves.hessian.kernel_h1e import f_array
from felizjueves.hessian.kernel_hdq import fill_factors, rolled_terms, zeroed
from felizjueves.ir import (
    Assign,
    AtomicAdd,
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
    "BRA_COMPONENTS",
    "OPS3",
    "ZEROED_T",
    "build_d3jab_kernel",
    "d3jab_name",
    "d3jab_pq1_spec",
    "d3jab_pq2_spec",
    "d3jab_pq3_spec",
    "d3jab_spec",
    "launch_shape",
    "n_p",
]

# The sorted multisets of 1, 2, 3 slots (hessian.host_d3.components(n)).
BRA_COMPONENTS = {n: tuple(itertools.combinations_with_replacement(SLOTS, n))
                  for n in (1, 2, 3)}

# Every sorted word of at most three sides: the per-axis operators.
OPS3 = tuple("".join(w) for n in range(4)
             for w in itertools.combinations_with_replacement("AB", n))

ZEROED_T = (
    "PRECONDITION: T is zeroed by the caller before the first d3 launch of "
    "a build; this kernel only adds")

_ATOMIC = (
    "AtomicAdd: every record of every pair on an atom adds into that atom's "
    "slots of T")


def orderings(comp) -> list[tuple]:
    """The distinct orderings of a component's slots, sorted."""
    return sorted(set(itertools.permutations(comp)))


def d3jab_spec(la: int, lb: int) -> Spec:
    """The bra pair class `(la, lb)` at derivative order 3, `Target.JAB`."""
    return Spec(Operator.COULOMB, 3, (la, lb), Target.JAB)


def d3jab_pq3_spec(la: int, lb: int, lc: int, ld: int) -> Spec:
    """The d0 `[p|q]` class of the bra-bra-bra term: the bra up by three."""
    return Spec(Operator.COULOMB, 0, (la + 3, lb, lc, ld), Target.J)


def d3jab_pq2_spec(la: int, lb: int, lc: int, ld: int) -> Spec:
    """The d0 `[p|q]` class of the bra-bra-ket term: the bra up by two, the
    ket by one, over `kernel_hdq`'s densities."""
    return Spec(Operator.COULOMB, 0, (la + 2, lb, lc + 1, ld), Target.J)


def d3jab_pq1_spec(la: int, lb: int, lc: int, ld: int) -> Spec:
    """The d0 `[p|q]` class of the bra-ket-ket term: the bra up by one, the
    ket by two, over `kernel_d2dq`'s densities."""
    return Spec(Operator.COULOMB, 0, (la + 1, lb, lc + 2, ld), Target.J)


def n_p(la: int, lb: int, n: int) -> int:
    """The Hermite functions of order `la + lb + n`."""
    return len(hermite_targets(la + lb + n))


def _class(cls: Spec | tuple[int, int]) -> tuple[int, int]:
    spec = cls if isinstance(cls, Spec) else d3jab_spec(*cls)
    if spec.target is not Target.JAB or spec.derivative_order != 3:
        raise ValueError(f"{spec.key()} is not a d3 Target.JAB key")
    if spec.levers:
        raise ValueError(f"{spec.key()}: the d3 kernels take no levers")
    la, lb = spec.am
    return la, lb


def d3jab_name(cls: Spec | tuple[int, int]) -> str:
    """The name `build_d3jab_kernel(cls)` gives its kernel, unbuilt."""
    la, lb = _class(cls)
    return f"d3jab_{la}{lb}"


def _c(fn: Fn, *args: Expr) -> Call:
    return Call(fn, args)


def _iadd(x: Expr, y: Expr) -> Call:
    return _c(Fn.ADD, x, y)


def _mul(x: Expr, y: Expr) -> Call:
    return _c(Fn.MUL, x, y)


def _tag(comp) -> str:
    return "".join(f"{s}{k}" for s, k in comp)


def build_d3jab_kernel(cls: Spec | tuple[int, int], *,
                       name: str | None = None) -> Kernel:
    """The Coulomb energy's third-derivative kernel of one bra pair class.
    `cls` is a d3 `Target.JAB` `Spec` or `(la, lb)` (module docstring)."""
    la, lb = _class(cls)
    L = la + lb
    width = L + 4  # one axis's operated factor, t <= a_d + b_d + 3
    n3, n2, n1 = n_p(la, lb, 3), n_p(la, lb, 2), n_p(la, lb, 1)
    c3, c2, c1 = BRA_COMPONENTS[3], BRA_COMPONENTS[2], BRA_COMPONENTS[1]
    jr = Var("jr")
    atom = {"A": Var("aa"), "B": Var("ab")}

    def elem(a, b) -> tuple[Stmt, ...]:
        out: list[Stmt] = [
            *lowstack_weight(la, lb),
            *fill_factors(OPS3, a, b, width, lb + 3, L + 6),
            Note("h3[c] += wt SUM_t PROD_d F{word_d}[d, t_d] Jp3[row, t]"),
        ]
        for comp in c3:
            acc = Var(f"h3_{_tag(comp)}")

            def body(t, e, acc=acc) -> tuple[Stmt, ...]:
                return (Assign(acc, _c(Fn.ADD, acc, _mul(e, Index(
                    "Jp3", (jr, ef.hermite_index(t)))))),)
            out.append(rolled_terms(slot_ops(comp), a, b, width, body))
        out.append(Note("H1[c, t] += wt PROD_d (word_d E)_{t_d}, the six "
                        "first-derivative densities"))
        out += accumulate(c1, a, b, width, n1, "H1")
        return tuple(out)

    def t_at(*ix: Expr) -> Index:
        return Index("T", ix)

    bbb: list[Stmt] = [Note(_ATOMIC)]
    for comp in c3:
        v = _mul(Var("sk"), Var(f"h3_{_tag(comp)}"))
        for perm in orderings(comp):
            ix: list[Expr] = []
            for s, k in perm:
                ix += [atom[s], Lit(k)]
            bbb.append(AtomicAdd(t_at(*ix), v))

    c, ll = Var("c"), Var("l")
    bbk: list[Stmt] = []
    for comp in c2:
        ops = tuple(sorted(set(slot_ops(comp))))

        def elem2(a, b, comp=comp, ops=ops) -> tuple[Stmt, ...]:
            return (*lowstack_weight(la, lb),
                    *fill_factors(ops, a, b, width, lb + 3, L + 6),
                    *accumulate((comp,), a, b, width, n2, "H2"))
        body: list[Stmt] = [
            Decl("v2", Scalar.F64, init=Lit(0.0)),
            For("n", Lit(0), Lit(n2), Lit(1), (
                Assign(Var("v2"), _c(Fn.ADD, Var("v2"), _mul(
                    Index("H2", (Var("n"),)),
                    Index("Jk1", (c, ll, jr, Var("n")))))),)),
        ]
        v = _mul(Var("sk"), Var("v2"))
        for (s1, k1), (s2, k2) in orderings(comp):
            body += [
                AtomicAdd(t_at(atom[s1], Lit(k1), atom[s2], Lit(k2), c, ll),
                          v),
                AtomicAdd(t_at(atom[s1], Lit(k1), c, ll, atom[s2], Lit(k2)),
                          v),
            ]
        bbk += [
            Note(f"component {_tag(comp)}: H2[t] = SUM_rows wt PROD_d "
                 "(word_d E)_{t_d}, then every (C, l)"),
            For("z_i", Lit(0), Lit(n2), Lit(1),
                (Assign(Index("H2", (Var("z_i"),)), Lit(0.0)),)),
            lowstack_rows(la, lb, elem2),
            For("c", Lit(0), Var("n_atom"), Lit(1), (
                For("l", Lit(0), Lit(3), Lit(1), tuple(body)),)),
        ]

    dd, mm, kk = Var("dt"), Var("m"), Var("k")

    def h1(side: int) -> Index:
        return Index("H1", (_iadd(_mul(_iadd(kk, Lit(3 * side)), Lit(n1)),
                                  Var("n")),))

    jk2 = Index("Jk2", (c, ll, dd, mm, jr, Var("n")))
    per_k: tuple[Stmt, ...] = (
        Decl("sA", Scalar.F64, init=Lit(0.0)),
        Decl("sB", Scalar.F64, init=Lit(0.0)),
        For("n", Lit(0), Lit(n1), Lit(1), (
            Assign(Var("sA"), _c(Fn.ADD, Var("sA"), _mul(h1(0), jk2))),
            Assign(Var("sB"), _c(Fn.ADD, Var("sB"), _mul(h1(1), jk2))),
        )),
        AtomicAdd(t_at(atom["A"], kk, c, ll, dd, mm),
                  _mul(Var("sk"), Var("sA"))),
        AtomicAdd(t_at(atom["B"], kk, c, ll, dd, mm),
                  _mul(Var("sk"), Var("sB"))),
    )

    head = record_head(la + 3, lb + 3, interleaved=True)
    head.append(Decl("jr", Scalar.I32, init=Index("row", (Var(REC),))))
    per_rec: tuple[Stmt, ...] = (
        *head,
        Note("ROLLED: no named density; per block row, its weight read from "
             "M, the operated per-axis factors F{op}[d, t] (op every word of "
             "<= 3 sides), the 56 bra-bra-bra sums against Jp3 and the six "
             "first-derivative densities into a local H1; then one pass per "
             "second-derivative density into a local H2"),
        *lowstack_differ(la, lb),
        *(Decl(f_array(op), Scalar.F64, (Lit(3 * width),)) for op in OPS3),
        Decl("H2", Scalar.F64, (Lit(n2),)),
        *zeroed("H1", len(c1) * n1),
        *(Decl(f"h3_{_tag(comp)}", Scalar.F64, init=Lit(0.0))
          for comp in c3),
        Note(f"per block row (a, b), weight wt from M; J3_t = Jp3[row, t] at "
             f"Hermite order {L + 3}"),
        lowstack_rows(la, lb, elem),
        Note("the bra-bra-bra term: s h3[c] into every distinct ordering of "
             "c's slots"),
        *bbb,
        Note(f"the bra-bra-ket term: J1^(C,l)_t = Jk1[C, l, row, t] at "
             f"Hermite order {L + 2}, per bra component of two slots a pass "
             "over the rows into H2, then every atom C and axis l serially, "
             "into T[s1, s2, (C, l)] and T[s1, (C, l), s2]"),
        *bbk,
        Note(f"the bra-ket-ket term: J2^(C,l,D,m)_t = Jk2[C, l, D, m, row, "
             f"t] at Hermite order {L + 1}, every ordered atom-axis pair "
             "serially, into T[(X, k), (C, l), (D, m)]"),
        For("c", Lit(0), Var("n_atom"), Lit(1), (
            For("l", Lit(0), Lit(3), Lit(1), (
                For("dt", Lit(0), Var("n_atom"), Lit(1), (
                    For("m", Lit(0), Lit(3), Lit(1), (
                        For("k", Lit(0), Lit(3), Lit(1), per_k),)),)),)),)),
    )
    body: tuple[Stmt, ...] = (
        Note(f"third derivative of E_J, bra class (la, lb) = ({la}, {lb}), "
             "ROLLED: T[X, k, Y, l, Z, m] += d3 E_J / dR_{X,k} dR_{Y,l} "
             "dR_{Z,m} (felizjueves.hessian, #809)"),
        Note(ZEROED_T),
        Note("launch: one thread per bra primitive-pair record"),
        Decl(REC, Scalar.I32, init=_c(Fn.ADD, Call(Fn.THREAD_X), _mul(
            Call(Fn.BLOCK_X), Call(Fn.BLOCK_DIM_X)))),
        If(_c(Fn.LT, Var(REC), Var("n_rec")), per_rec),
    )
    nr, nao, nat, nrows = (Var("n_rec"), Var("n_ao"), Var("n_atom"),
                           Var("n_rows"))

    def f64(nm: str, shape: tuple[Expr, ...]) -> Param:
        return Param(nm, Scalar.F64, array=True, shape=shape)

    def i32(nm: str) -> Param:
        return Param(nm, Scalar.I32, array=True, shape=(nr,))

    params = (
        Param("n_rec", Scalar.I32),
        Param("n_ao", Scalar.I32),
        Param("n_atom", Scalar.I32),
        Param("n_rows", Scalar.I32),
        f64("zeta_ab", (nr,)),
        f64("XPA", (nr, Lit(3))),
        f64("XPB", (nr, Lit(3))),
        f64("s", (nr,)),
        f64("ea_bra", (nr,)),
        f64("eb_ket", (nr,)),
        i32("off_a"),
        i32("off_b"),
        i32("row"),
        i32("atom_a"),
        i32("atom_b"),
        f64("Jp3", (nrows, Lit(n3))),
        f64("Jk1", (nat, Lit(3), nrows, Lit(n2))),
        f64("Jk2", (nat, Lit(3), nat, Lit(3), nrows, Lit(n1))),
        f64("M", (nao, nao)),
        Param("T", Scalar.F64, array=True, intent=Intent.OUT,
              shape=(nat, Lit(3), nat, Lit(3), nat, Lit(3))),
    )
    return Kernel(name or d3jab_name((la, lb)), params, body)
