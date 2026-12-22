"""The scatter kernel at first derivative (#811, FreeBreakfast#3203's
FelizJueves half): one pass's spherical quartet blocks differentiated by
their four centres, uncontracted, into a row and column window.

    build_xsxeri_kernel(spec | (la, lb, lc, ld), *, row_pair=False)
                                                 -> Kernel  one per class
    xsxeri_name(am, *, row_pair=False)           -> `xsxeri_{la}{lb}{lc}{ld}`,
                                                    `rxsxeri_...` row pair
    xsxeri_spec(la, lb, lc, ld)                  -> Spec    the d1 key
    task_threads(am)                             -> int     threads per task
    launch_shape(n_task, am, threads=32)         -> (grid, (threads, 1))
    PARAMS, N_SLOT, N_ROW_PAIR_SLOT              the contract

THE CONVENTIONAL MODE'S NUCLEAR GRADIENT (FreeBreakfast's
`experimental/full_eri_gradient`, LAYOUT A). `kernel_eri.build_scatter_kernel`
(`sxeri_`, #772) adds `scale` times one pass's term into the packed
spherical slab; this is its derivative, kept UNCONTRACTED: for a target
element `((m n), (l s))` -- `M[r, c]`, `r = pidx(m, n)`, `c = pidx(l, s)`,
`M` the pass's term over the WHOLE square -- its four derivatives

    T^X[r, c, k] = scale d M[r, c] / dR_k(centre of the function at X),

`X` = m, n (the row pair's functions) and l, s (the column pair's), each
the derivative of that one factor of the integral (at `m == n` the two
factors are two derivatives; their sum is the function's). No
translational invariance is used: every centre is derived, so `SUM_X T^X =
0` per atom is a check (test/test_kernel_xsxeri.py), not a rule. `pidx(m,
n) = m (m + 1) / 2 + n`, `m >= n`.

THE WINDOW. The output is rows `[row0, row0 + n_row)` and columns `[col0,
col0 + n_col)` of the square: TWELVE RECTANGLES back to back, slot-major
(m, n, l, s) then direction (x, y, z),

    out[3 X + k, r - row0, c - col0] = T^X[r, c, k]

(flat `((3 X + k) n_row + r - row0) n_col + c - col0`, int32: the caller's
check). A place outside the window is skipped; the caller zeroes `out`,
every write an `AtomicAdd`. Two kinds of window, and the rule serves both
(and any other):

  - BELOW THE DIAGONAL (every row past every column): all four slots of
    every place in it;
  - A DIAGONAL WINDOW (`row0 == col0`, `n_row == n_col`): the m and n
    slots hold `M^m` and `M^n` WHOLE -- both halves of the square -- and
    the l and s slots are LEFT (never written: `T^l[r, c] = T^m[c, r]`, so
    they carry nothing the m and n slots do not).

THE STAGING is the pass's, unchanged (`packed.scatter_classes`: one task
per target block, its roles `task_role = (pos_m, pos_n, pos_l, pos_s,
diag)`), and each element of a task's WHOLE block, under `sxeri_`'s
ownership guard (`m >= n`, `l >= s`, `diag => pidx(m, n) >= pidx(l, s)`,
`packed.scatter_target`), owns its target -- both places of it in the
square:

  - ITS PLACE `(hi, lo) = (max, min)(pr, pc)`, `pr = pidx(m, n)`, `pc =
    pidx(l, s)`: the centre at block position `pos` goes to the slot whose
    role is `pos`, read in the place's orientation -- as named when `pr >=
    pc`, with the row and column pairs swapped (m <-> l, n <-> s) when the
    target falls above the diagonal and is written at its transpose, as
    `sxeri_` writes it;
  - ITS TRANSPOSE `(lo, hi)`, when `hi != lo`: the same values, the slots
    swapped again. The term is symmetric under the target's transpose, so
    the transpose's derivatives are the place's, relabelled.

A DIAGONAL TASK (`diag`: the target row block is its column block) owns
only its elements with `pr >= pc`, and the transposes are its other half:
so on a diagonal window both halves of its square land in the m and n
slots and its l and s slots are left, as FreeBreakfast#3203 asks. A
below-diagonal window never holds a transpose `(lo, hi)`, `lo < hi`, so
there the rule is the place alone, every slot. Every place of the square
is written by one element of one task in each slot: one owner, as
`sxeri_`'s.

THE THREAD MAPPING is `sxeri_`'s low-stack form at every class (one thread
per (task, SPHERICAL bra row `(mu, nu)`), `(2 la + 1)(2 lb + 1)` a task,
the task the fast index; `kernel_eri`, THE LOW-STACK FORM): no
accumulator block, every record pair's terms added in place. Per bra
record the bra's compact per-axis tables at `(la + 1, lb + 1)`; per ket
record the ket's at `(lc + 1, ld + 1)`, odd `t` negated (`(-1)^|q|`,
`kernel_gk._ket_signs`); per record pair, `w = scale s_ab s_cd` and

    R[r]        [r]^(0), |r| <= L + 1, by the plan of the d0 class with the
                bra raised (`kernel_ggather.gather_pq_spec`): one tower
                serves a raised bra and a raised ket alike

and then, per row, THE BRA'S SIX (side `A` or `B`, axis `k`; a run-time
loop, the side and axis as I32 selectors):

    Ed[p]   SUM_ab c[mu][a] c[nu][b] (2 e E^{a', b'}_p - n E^{a'', b''}_p),
            |p| <= la + lb + 1 -- the Cartesian rule (`gradient`), `'` the
            raised and `''` the lowered side, `e` its exponent, `n` its
            component
    G[q]    SUM_p Ed[p] R[p + q], |q| <= lc + ld
    Vk[cd]  SUM_q (-1)^|q| E^{cd}_q G[q], per Cartesian ket column

and THE KET'S SIX, over the row's plain expansion once:

    Emn[p]  SUM_ab c[mu][a] c[nu][b] E^{ab}_p, |p| <= la + lb
    G0[q]   SUM_p Emn[p] R[p + q], |q| <= lc + ld + 1
    Vk[cd]  the rule on the ket's tables over G0, per Cartesian column

each `Vk` carried to solid harmonics on the ket (`Tl[d] = SUM_c c[lam][c]
Vk[c nd + d]`, then `SUM_d c[sig][d] Tl[d]`; `kernel_eri`'s, the identity
at s and p) and written, times `w`, at the element's places. THE STACK:
`R`, the six tables, `Emn`, `Ed`, `G0`, `G`, `Vk`, `Tl` and the Boys `F_m`
-- 1,842 doubles at (ff|ff) (560 + 6 x 125 + 84 + 120 + 120 + 84 + 100 + 10
+ 14), no accumulator.

    params  n_task n_brec n_krec n_bpair n_kpair n_ao row0 n_row n_col
            col0 (I32)  scale (F64)
            zeta_ab P XPA XPB s_ab ea_ab eb_ab [n_brec]    bra records
            zeta_cd Q XQC XQD s_cd ec_cd ed_cd [n_krec]    ket records
            brec0 brec1 off_a off_b [n_bpair]  krec0 krec1 off_c off_d
            [n_kpair]  task_bra task_ket [n_task]  task_role [n_task, 5]
            pidx[n_ao, n_ao]  (I32)
            out[12, n_row, n_col]  (OUT, AtomicAdd-ed; the caller zeroes it)

`sxeri_`'s parameters with `col0`, the four exponents of each record pair
(`alpha`, `beta` per bra record, `gamma`, `delta` per ket record;
`host_xsxeri.xsxeri_arrays` stages them) and the twelve rectangles for the
slab. `n_ao` and the offsets count spherical functions, as the pass's.
THROUGH f (`L_MAX = 3` a shell).

THE ROW-PAIR FORM (`row_pair=True`, `rxsxeri_{la}{lb}{lc}{ld}`,
FreeBreakfast#3206: that prototype's LAYOUT B). The same tasks' blocks,
the same thread mapping and frame, into a window of the WHOLE `n_pp x n_pp`
square with no triangle rule: each element owned under the pair guard
alone (`m >= n`, `l >= s`; `diag` is not read, and a pair with itself
needs no other case) adds its derivatives by the centres of the two
functions its roles name as the target's m and n -- the ROW PAIR's --
three directions each, 6 values, at its place AS NAMED, `(pidx(m, n),
pidx(l, s))`, never at a transpose:

    out[3 X + k, r - row0, c - col0] = T^X[r, c, k],  X = m, n

the two rectangles `M^m`, `M^n` back to back, `out[6, n_row, n_col]`. A
place above the diagonal is written by a task whose roles name its row
pair first (the mirror of the one below, its m, n and l, s roles
swapped); the kernel does not know which it is. A derivative whose block
position is neither the m nor the n role is skipped per row, and so the
ket's plain expansion when neither role is on the ket: the l and s
centres are never evaluated. One `AtomicAdd` a write, as above.

A builder: vendor-neutral IR. It imports neither `ao/` nor the host nor
the interpreter nor `reference/`.
"""

from __future__ import annotations

from felizjueves.eri.k_exchange.levers.seams import bindings
from felizjueves.gradient.kernel_ggather import (
    _ByHarmonic,
    _decode,
    _term,
    gather_pq_spec,
)
from felizjueves.gradient.kernel_gk import (
    KET_TABLES,
    _ket_signs,
    _offset_expr,
    _table_sum,
    compact_extent,
    tables_fragment,
)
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
    Inline,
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
from felizjueves.mmd.kernel import builder_plan
from felizjueves.mmd.recurrence import (
    PQ_PARAMS,
    THETA,
    fundamental_prelude,
    recurrence_body,
    store_targets,
)
from felizjueves.plan.schedule import schedule
from felizjueves.plan.targets import hermite_targets
from felizjueves.spec import Operator, Spec, Target

__all__ = [
    "L_MAX",
    "N_ROW_PAIR_SLOT",
    "N_SLOT",
    "OUT",
    "PARAMS",
    "build_xsxeri_kernel",
    "launch_shape",
    "task_threads",
    "xsxeri_name",
    "xsxeri_spec",
]

Am = tuple[int, int, int, int]

L_MAX = 3  # through f, a shell
N_SLOT = 12  # four slots (m, n, l, s), three directions each
N_ROW_PAIR_SLOT = 6  # the row-pair form's: two slots (m, n), three each
OUT = "out"
ROLE = "task_role"
_ROLES = "mnls"
INT32_MAX = 2 ** 31 - 1

PARAMS = ("n_task", "n_brec", "n_krec", "n_bpair", "n_kpair", "n_ao",
          "row0", "n_row", "n_col", "col0", "scale",
          "zeta_ab", "P", "XPA", "XPB", "s_ab", "ea_ab", "eb_ab",
          "zeta_cd", "Q", "XQC", "XQD", "s_cd", "ec_cd", "ed_cd",
          "brec0", "brec1", "off_a", "off_b",
          "krec0", "krec1", "off_c", "off_d",
          "task_bra", "task_ket", ROLE, "pidx", OUT)

R_ARRAY, EMN, ED, G_ARRAY, G0_ARRAY = "R", "Emn", "Ed", "Gq", "G0"
VK, TL = "Vk", "Tl"


def xsxeri_spec(la: int, lb: int, lc: int, ld: int) -> Spec:
    """The quartet class `(la lb|lc ld)` at derivative order 1,
    `Target.ERI` (the gather's key: one class, two kernels)."""
    return Spec(Operator.COULOMB, 1, (la, lb, lc, ld), Target.ERI)


def _class(cls: Spec | Am) -> Am:
    spec = cls if isinstance(cls, Spec) else xsxeri_spec(*cls)
    if spec.target is not Target.ERI or spec.derivative_order != 1:
        raise ValueError(f"{spec.key()} is not a d1 Target.ERI key")
    if spec.levers:
        raise ValueError(f"{spec.key()}: the d1 scatter takes no levers")
    if spec.n_batches != 1:
        raise ValueError(f"{spec.key()}: the d1 scatter is built at one "
                         "batch")
    am = spec.am
    if max(am) > L_MAX:
        raise ValueError(f"{am}: the d1 scatter is built through f "
                         f"(l <= {L_MAX} a shell)")
    la, lb, lc, ld = am
    if la > lb or lc > ld:
        raise ValueError(f"{am}: a staged class has la <= lb and lc <= ld")
    return la, lb, lc, ld


def xsxeri_name(cls: Spec | Am, *, row_pair: bool = False) -> str:
    """The name `build_xsxeri_kernel(cls, row_pair=...)` gives its kernel,
    unbuilt."""
    return ("rxsxeri_" if row_pair else "xsxeri_") + "".join(
        map(str, _class(cls)))


def task_threads(cls: Spec | Am) -> int:
    """Threads per task: one per spherical bra row, `(2 la + 1)(2 lb + 1)`."""
    la, lb, _, _ = _class(cls)
    return (2 * la + 1) * (2 * lb + 1)


def launch_shape(n_task: int, cls: Spec | Am, threads: int = 32
                 ) -> tuple[int, tuple[int, int]]:
    """`(grid, (threads, 1))` covering `n_task task_threads(cls)` threads."""
    if type(n_task) is not int or n_task < 1:
        raise ValueError(f"n_task = {n_task!r} is not a positive int")
    if type(threads) is not int or threads < 1:
        raise ValueError(f"threads = {threads!r} is not a positive int")
    n = n_task * task_threads(cls)
    if n > INT32_MAX:
        raise ValueError(f"{n} threads pass int32 (the kernel's index)")
    return -(-n // threads), (threads, 1)


# --- I32 / F64 arithmetic ---------------------------------------------------


def _c(fn: Fn, *args: Expr) -> Call:
    return Call(fn, args)


def _add(x: Expr, y: Expr) -> Call:
    return _c(Fn.ADD, x, y)


def _sub(x: Expr, y: Expr) -> Call:
    return _c(Fn.SUB, x, y)


def _mul(x: Expr, y: Expr) -> Call:
    return _c(Fn.MUL, x, y)


def _lt(x: Expr, y: Expr) -> Call:
    return _c(Fn.LT, x, y)


def _le(x: Expr, y: Expr) -> Call:
    """I32 `x <= y`, for I32 `x`, `y`."""
    return _lt(x, _add(y, Lit(1)))


def _eq(x: Expr, y: Expr) -> Call:
    return _mul(_le(x, y), _le(y, x))


def _is(v: Expr, j: int) -> Expr:
    """I32 `v == j` for `v` in 0..3, by `LT` alone (`kernel_eri._is`)."""
    if j == 0:
        return _lt(v, Lit(1))
    if j == 3:
        return _lt(Lit(2), v)
    return _mul(_lt(Lit(j - 1), v), _lt(v, Lit(j + 1)))


def _swap(slot: Expr) -> Expr:
    """The slot across the transpose, `slot ^ 2` (m <-> l, n <-> s)."""
    return _sub(_add(slot, Lit(2)), _mul(Lit(4), _c(Fn.DIV, slot, Lit(2))))


def _moved(v, m, sign: int):
    """`v` with the selector vector `m` added (`sign = 1`) or taken."""
    op = _add if sign > 0 else _sub
    return tuple(op(v[d], m[d]) for d in range(3))


def _rule(arrays, l2: int, x, y, read, dst: str, tag: str
          ) -> tuple[Stmt, ...]:
    """`dst = e2 SUM E^{x'y'} X - n SUM E^{x''y''} X` over compact tables
    `arrays`, the Cartesian rule on the RUN-TIME side and axis of the
    enclosing derivative loop: `mx{d}`, `my{d}` (I32 selectors, nonzero on
    the moved index's axis `k`), `nk` (that index's component) and `e2` (2
    times its exponent) in scope (`_selectors`)."""
    mx = tuple(Var(f"mx{d}") for d in range(3))
    my = tuple(Var(f"my{d}") for d in range(3))
    return (
        *_table_sum(arrays, l2, _moved(x, mx, 1), _moved(y, my, 1), read,
                    f"{tag}h", f"{tag}u"),
        Decl(dst, Scalar.F64, init=_mul(Var("e2"), Var(f"{tag}h"))),
        If(_lt(Lit(0), Var("nk")), (
            *_table_sum(arrays, l2, _moved(x, mx, -1), _moved(y, my, -1),
                        read, f"{tag}m", f"{tag}d"),
            Assign(Var(dst), _sub(Var(dst), _mul(Var("nk"),
                                                 Var(f"{tag}m")))),
        )),
    )


def _selectors(e_first: Expr, e_second: Expr) -> tuple[Stmt, ...]:
    """In a derivative loop over `dd` in 0..6 (side `sd = dd / 3`, axis
    `kk = dd % 3`): the I32 selectors `mx{d}` (side 0: the row's first
    index) and `my{d}` (side 1), nonzero on axis `kk`, and `e2`, twice the
    side's exponent (`_nk` declares the moved component per row)."""
    out: list[Stmt] = [
        Decl("sd", Scalar.I32, init=_c(Fn.DIV, Var("dd"), Lit(3))),
        Decl("kk", Scalar.I32, init=_sub(Var("dd"), _mul(Var("sd"),
                                                         Lit(3)))),
    ]
    for d in range(3):
        out += [
            Decl(f"ek{d}", Scalar.I32, init=_is(Var("kk"), d)),
            Decl(f"mx{d}", Scalar.I32, init=_mul(_sub(Lit(1), Var("sd")),
                                                 Var(f"ek{d}"))),
            Decl(f"my{d}", Scalar.I32, init=_mul(Var("sd"), Var(f"ek{d}"))),
        ]
    out += [
        Decl("e2", Scalar.F64, init=e_first),
        If(Var("sd"), (Assign(Var("e2"), e_second),)),
    ]
    return tuple(out)


def _nk(x, y) -> Decl:
    """`nk`, the moved index's component on the moved axis."""
    terms = [_add(_mul(Var(f"mx{d}"), x[d]), _mul(Var(f"my{d}"), y[d]))
             for d in range(3)]
    return Decl("nk", Scalar.I32, init=_add(_add(terms[0], terms[1]),
                                            terms[2]))


def build_xsxeri_kernel(cls: Spec | Am, *, name: str | None = None,
                        row_pair: bool = False) -> Kernel:
    """The d1 scatter of one full-ERI class (module docstring); with
    `row_pair`, its row-pair form (THE ROW-PAIR FORM)."""
    la, lb, lc, ld = am = _class(cls)
    lp, lq = la + lb, lc + ld
    L1 = lp + lq + 1
    kname = name or xsxeri_name(am, row_pair=row_pair)
    hc = _ByHarmonic(kname)
    nsa, nsb, nsc, nsd = (2 * x + 1 for x in am)
    nc, nd = (len(ef.cartesians(x)) for x in (lc, ld))
    task = Var("task")
    ib, ik = Var("ib"), Var("ik")

    # --- the plan: [r]^(0), |r| <= L + 1, stored into R ---------------------
    (dag,) = builder_plan(gather_pq_spec(*am)).dags
    order = tuple(schedule(dag))
    targets = frozenset(hermite_targets(L1))
    held = {r for (r, m) in order if m == 0}
    assert targets <= held, "the recurrence never forms every [r]^(0)"
    prelude, fundamental = fundamental_prelude(
        [m for (r, m) in order if not any(r)])
    rec = store_targets((*prelude, *recurrence_body(dag, list(order),
                                                    fundamental)),
                        targets, L1, R_ARRAY)

    # --- the task: pairs, roles, the slot of each block position -------------
    def sel(r: str, j: int) -> Var:
        return Var(f"s{r}{j}")

    head: list[Stmt] = [
        Decl("tb", Scalar.I32, init=Index("task_bra", (task,))),
        Decl("tk", Scalar.I32, init=Index("task_ket", (task,))),
        *(Decl(v, Scalar.I32, init=Index(p, (Var("tb"),)))
          for v, p in (("b0", "brec0"), ("b1", "brec1"), ("oa", "off_a"),
                       ("ob", "off_b"))),
        *(Decl(v, Scalar.I32, init=Index(p, (Var("tk"),)))
          for v, p in (("k0", "krec0"), ("k1", "krec1"), ("oc", "off_c"),
                       ("od", "off_d"))),
        Note("the task's roles, as sxeri_ reads them: the block position "
             "(0..3 = a, b, c, d) of the target's m, n, l, s as selectors "
             "s{role}{position}, and diag"),
    ]
    for k, r in enumerate(_ROLES):
        head.append(Decl(f"p{r}", Scalar.I32, init=Index(ROLE, (task,
                                                                Lit(k)))))
        head.extend(Decl(sel(r, j).name, Scalar.I32,
                         init=_is(Var(f"p{r}"), j)) for j in range(4))
    if not row_pair:
        head.append(Decl("diag", Scalar.I32, init=Index(ROLE, (task,
                                                                Lit(4)))))
    head.append(Note("q{j}: the slot (0..3 = m, n, l, s) whose role is "
                     "block position j, as named (pidx(m, n) >= pidx(l, s))"))
    for j in range(4):
        q: Expr = _mul(Lit(1), sel("n", j))
        q = _add(_add(q, _mul(Lit(2), sel("l", j))), _mul(Lit(3),
                                                           sel("s", j)))
        head.append(Decl(f"q{j}", Scalar.I32, init=q))
    if not row_pair:
        head += [
            Note("dwin: a DIAGONAL WINDOW (row0 == col0, n_row == n_col), "
                 "whose l and s slots are left"),
            Decl("dwin", Scalar.I32, init=_mul(
                _eq(Var("row0"), Var("col0")),
                _eq(Var("n_row"), Var("n_col")))),
        ]
    head += [
        Decl("mu", Scalar.I32, init=_c(Fn.DIV, Var("chunk"), Lit(nsb))),
        Decl("nu", Scalar.I32, init=_sub(Var("chunk"), _mul(Var("mu"),
                                                            Lit(nsb)))),
        Note(f"the thread's frame: R[n_t({L1})], the bra's compact tables "
             f"({la + 1}, {lb + 1}), the ket's ({lc + 1}, {ld + 1}), Emn, "
             "Ed, G0, Gq, Vk, Tl"),
        Decl(R_ARRAY, Scalar.F64, (Lit(len(targets)),)),
        *(Decl(a, Scalar.F64, (Lit(compact_extent(la + 1, lb + 1)),))
          for a in ef.AXIS_ARRAYS),
        *(Decl(a, Scalar.F64, (Lit(compact_extent(lc + 1, ld + 1)),))
          for a in KET_TABLES),
        Decl(EMN, Scalar.F64, (Lit(len(hermite_targets(lp))),)),
        Decl(ED, Scalar.F64, (Lit(len(hermite_targets(lp + 1))),)),
        Decl(G0_ARRAY, Scalar.F64, (Lit(len(hermite_targets(lq + 1))),)),
        Decl(G_ARRAY, Scalar.F64, (Lit(len(hermite_targets(lq))),)),
        Decl(VK, Scalar.F64, (Lit(nc * nd),)),
        Decl(TL, Scalar.F64, (Lit(nd),)),
    ]

    # --- the element's places: the write ----------------------------------
    fa = _add(Var("oa"), Var("mu"))
    fb = _add(Var("ob"), Var("nu"))

    def write(lam: Expr, sig: Expr, centre: Expr, value: Expr
              ) -> tuple[Stmt, ...]:
        """`value` (the derivative by the function at block position
        `centre`, an I32 expression) of element `(mu, nu, lam, sig)` into
        its slot at its place and at its transpose, each in the window,
        when the task owns the element (module docstring, THE STAGING)."""
        fc, fd = _add(Var("oc"), lam), _add(Var("od"), sig)
        fns = tuple(_add(_add(_mul(sel(r, 0), fa), _mul(sel(r, 1), fb)),
                         _add(_mul(sel(r, 2), fc), _mul(sel(r, 3), fd)))
                    for r in _ROLES)
        slot: Expr = Var("q0")
        for j in range(1, 4):
            slot = _add(slot, _mul(_is(centre, j), _sub(Var(f"q{j}"),
                                                        Var("q0"))))
        hi, lo = Var("hi"), Var("lo")
        r0, c0 = Var("row0"), Var("col0")

        def inside(r: Expr, c: Expr) -> Expr:
            return _mul(_mul(_le(r0, r), _lt(r, _add(r0, Var("n_row")))),
                        _mul(_le(c0, c), _lt(c, _add(c0, Var("n_col")))))

        def kept(s: Expr) -> Expr:  # a diagonal window leaves l and s
            return _sub(Lit(1), _mul(Var("dwin"), _lt(Lit(1), s)))

        def at(s: Expr, r: Expr, c: Expr) -> Index:
            return Index(OUT, (_add(_mul(s, Lit(3)), Var("kk")),
                               _sub(r, r0), _sub(c, c0)))

        pair_guard = _mul(_le(Var("fn"), Var("fm")), _le(Var("fs"),
                                                          Var("fl")))
        places = (
            *(Decl(f"f{r}", Scalar.I32, init=f) for r, f in zip(
                _ROLES, fns, strict=True)),
            Decl("pr", Scalar.I32, init=Index("pidx", (Var("fm"),
                                                        Var("fn")))),
            Decl("pc", Scalar.I32, init=Index("pidx", (Var("fl"),
                                                        Var("fs")))),
        )
        if row_pair:
            pr, pc = Var("pr"), Var("pc")
            return (
                *places,
                Decl("sl", Scalar.I32, init=slot),
                Note("the row-pair form: the place as named, the m and n "
                     "slots alone"),
                If(_mul(_mul(pair_guard, inside(pr, pc)), _lt(Var("sl"),
                                                             Lit(2))), (
                    AtomicAdd(at(Var("sl"), pr, pc), value),)),
            )
        owns = _mul(pair_guard, _add(_lt(Var("diag"), Lit(1)),
                                     _le(Var("pc"), Var("pr"))))
        return (
            *places,
            Decl("fl_", Scalar.I32, init=_lt(Var("pr"), Var("pc"))),
            Decl("gp", Scalar.I32, init=_mul(Var("fl_"), _sub(Var("pc"),
                                                               Var("pr")))),
            Decl(hi.name, Scalar.I32, init=_add(Var("pr"), Var("gp"))),
            Decl(lo.name, Scalar.I32, init=_sub(Var("pc"), Var("gp"))),
            Decl("sl", Scalar.I32, init=slot),
            Note("the slot at the place (hi, lo): as named, or across the "
                 "transpose when the target is written there"),
            Decl("sp", Scalar.I32, init=_add(Var("sl"), _mul(Var("fl_"), _sub(
                _swap(Var("sl")), Var("sl"))))),
            Decl("st", Scalar.I32, init=_swap(Var("sp"))),
            Decl("own", Scalar.I32, init=owns),
            If(_mul(_mul(Var("own"), inside(hi, lo)), kept(Var("sp"))), (
                AtomicAdd(at(Var("sp"), hi, lo), value),)),
            If(_mul(_mul(_mul(Var("own"), _lt(lo, hi)), inside(lo, hi)),
                    kept(Var("st"))), (
                AtomicAdd(at(Var("st"), lo, hi), value),)),
        )

    def to_spherical(centre: Expr) -> tuple[Stmt, ...]:
        """`Vk`'s Cartesian ket block onto solid harmonics, each element
        written: `Tl[d] = SUM_c c[lam][c] Vk[c nd + d]`, then `w SUM_d
        c[sig][d] Tl[d]`."""
        lam, sig, td = Var("lam"), Var("sig"), Var("td")

        def over_c(ci: Expr, cc: Expr | None) -> tuple[Stmt, ...]:
            return (Assign(Var("tl"), _add(Var("tl"), _term(cc, Index(
                VK, (_add(_mul(ci, Lit(nd)), td),))))),)

        def over_d(di: Expr, cd: Expr | None) -> tuple[Stmt, ...]:
            return (Assign(Var("sv"), _add(Var("sv"), _term(cd, Index(
                TL, (di,))))),)

        return (
            For(lam.name, Lit(0), Lit(nsc), Lit(1), (
                For(td.name, Lit(0), Lit(nd), Lit(1), (
                    Decl("tl", Scalar.F64, init=Lit(0.0)),
                    *hc.over_terms(lc, lam, "hl", over_c),
                    Assign(Index(TL, (td,)), Var("tl")))),
                For(sig.name, Lit(0), Lit(nsd), Lit(1), (
                    Decl("sv", Scalar.F64, init=Lit(0.0)),
                    *hc.over_terms(ld, sig, "hs", over_d),
                    *write(lam, sig, centre, _mul(Var("w"), Var("sv"))),
                )),
            )),
        )

    # --- the bra's expansions -------------------------------------------------
    def compact_at(arrays, l2: int, a, b, t, d: int) -> Index:
        return Index(arrays[d], (_add(_offset_expr(a[d], b[d], l2), t[d]),))

    def product(arrays, l2: int, a, b, t) -> Expr:
        return _mul(_mul(compact_at(arrays, l2, a, b, t, 0),
                         compact_at(arrays, l2, a, b, t, 1)),
                    compact_at(arrays, l2, a, b, t, 2))

    def reach(a, b, body) -> For:
        """`t` over the row `(a, b)`'s reach, x outer."""
        return For("et_x", Lit(0), _add(_add(a[0], b[0]), Lit(1)), Lit(1), (
            For("et_y", Lit(0), _add(_add(a[1], b[1]), Lit(1)), Lit(1), (
                For("et_z", Lit(0), _add(_add(a[2], b[2]), Lit(1)), Lit(1),
                    body),)),))

    t_e = (Var("et_x"), Var("et_y"), Var("et_z"))

    def over_row(tag: str, body) -> tuple[Stmt, ...]:
        """`body(a, b, coef)` per Cartesian term of the spherical row."""
        def over_a(ia: Expr, ca: Expr | None) -> tuple[Stmt, ...]:
            dec_a, a = _decode(la, ia, f"{tag}a")

            def over_b(jb: Expr, cb: Expr | None) -> tuple[Stmt, ...]:
                dec_b, b = _decode(lb, jb, f"{tag}b")
                coef = _term(ca, Lit(1.0) if cb is None else cb)
                return (*dec_b, Decl(f"{tag}c", Scalar.F64, init=coef),
                        *body(a, b, Var(f"{tag}c")))
            return (*dec_a, *hc.over_terms(lb, Var("nu"), f"{tag}hb",
                                           over_b))
        return hc.over_terms(la, Var("mu"), f"{tag}ha", over_a)

    def emn() -> tuple[Stmt, ...]:
        """`Emn[p] = SUM_ab c[mu][a] c[nu][b] E^{ab}_p`."""
        def term(a, b, coef):
            at = Index(EMN, (ef.hermite_index(t_e),))
            return (reach(a, b, (Assign(at, _add(at, _mul(coef, product(
                ef.AXIS_ARRAYS, lb + 1, a, b, t_e)))),)),)
        return (
            For("ez0", Lit(0), Lit(len(hermite_targets(lp))), Lit(1), (
                Assign(Index(EMN, (Var("ez0"),)), Lit(0.0)),)),
            *over_row("e", term),
        )

    def ed() -> tuple[Stmt, ...]:
        """`Ed[p] = SUM_ab c c (e2 E^{a'b'}_p - nk E^{a''b''}_p)`."""
        mx = tuple(Var(f"mx{d}") for d in range(3))
        my = tuple(Var(f"my{d}") for d in range(3))

        def term(a, b, coef):
            at = Index(ED, (ef.hermite_index(t_e),))
            ua, ub = _moved(a, mx, 1), _moved(b, my, 1)
            wa, wb = _moved(a, mx, -1), _moved(b, my, -1)
            return (
                _nk(a, b),
                Decl("ce2", Scalar.F64, init=_mul(coef, Var("e2"))),
                reach(ua, ub, (Assign(at, _add(at, _mul(Var("ce2"), product(
                    ef.AXIS_ARRAYS, lb + 1, ua, ub, t_e)))),)),
                If(_lt(Lit(0), Var("nk")), (
                    Decl("cn", Scalar.F64, init=_mul(coef, Var("nk"))),
                    reach(wa, wb, (Assign(at, _sub(at, _mul(Var("cn"), product(
                        ef.AXIS_ARRAYS, lb + 1, wa, wb, t_e)))),)),
                )),
            )
        return (
            For("dz0", Lit(0), Lit(len(hermite_targets(lp + 1))), Lit(1), (
                Assign(Index(ED, (Var("dz0"),)), Lit(0.0)),)),
            *over_row("d", term),
        )

    def fold(src: str, lsrc: int, dst: str, ldst: int, tag: str) -> For:
        """`dst[q] = SUM_p src[p] R[p + q]`, `|p| <= lsrc`, `|q| <= ldst`."""
        def per_q(q):
            def per_p(p):
                pq = tuple(_add(p[x], q[x]) for x in range(3))
                return (Assign(Var("gs"), _add(Var("gs"), _mul(
                    Index(src, (ef.hermite_index(p),)),
                    Index(R_ARRAY, (ef.hermite_index(pq),))))),)
            return (Decl("gs", Scalar.F64, init=Lit(0.0)),
                    ef.hermite_loops(lsrc, per_p, tag=f"{tag}p"),
                    Assign(Index(dst, (ef.hermite_index(q),)), Var("gs")))
        return ef.hermite_loops(ldst, per_q, tag=f"{tag}q")

    def columns(per_cell) -> For:
        """`Vk[c nd + d] = per_cell(c, d)` over every Cartesian column."""
        def row_c(c):
            def row_d(d):
                return (*per_cell(c, d),
                        Assign(Index(VK, (_add(_mul(ef.cartesian_index("c"),
                                                    Lit(nd)),
                                               ef.cartesian_index("d")),)),
                               Var("v")))
            return (ef.cartesian_loops(ld, ("dx", "dy", "dz"), row_d,
                                       tag="d"),)
        return ef.cartesian_loops(lc, ("cx", "cy", "cz"), row_c, tag="c")

    def plain_cell(c, d):
        return _table_sum(KET_TABLES, ld + 1, c, d,
                          lambda t: Index(G_ARRAY, (ef.hermite_index(t),)),
                          "v", "pv")

    def rule_cell(c, d):
        return (_nk(c, d),
                *_rule(KET_TABLES, ld + 1, c, d,
                       lambda t: Index(G0_ARRAY, (ef.hermite_index(t),)),
                       "v", "rv"))

    def wanted(first: int, body: tuple[Stmt, ...]) -> tuple[Stmt, ...]:
        """`body`, in the row-pair form only when the slot of block
        position `first + sd` is m or n."""
        if not row_pair:
            return body
        q0, q1 = Var(f"q{first}"), Var(f"q{first + 1}")
        slot = _add(q0, _mul(Var("sd"), _sub(q1, q0)))
        return (Note("the row-pair form: the m and n centres alone"),
                If(_lt(slot, Lit(2)), body))

    bra_side = For("dd", Lit(0), Lit(6), Lit(1), (
        *_selectors(Var("ea2"), Var("eb2")),
        *wanted(0, (
            Note(f"Ed[p], |p| <= {lp + 1}: the spherical row's derivative "
                 "by the bra centre (sd: A, B) on axis kk"),
            *ed(),
            Note(f"Gq[q] = SUM_p Ed[p] R[p + q], |q| <= {lq}"),
            fold(ED, lp + 1, G_ARRAY, lq, "g"),
            Note("Vk[cd] = SUM_q (-1)^|q| E^cd_q Gq[q], per Cartesian "
                 "column"),
            columns(plain_cell),
            *to_spherical(Var("sd")),
        )),
    ))
    ket_side = For("dd", Lit(0), Lit(6), Lit(1), (
        *_selectors(Var("ec2"), Var("ed2")),
        *wanted(2, (
            Note("Vk[cd]: the rule on the ket's tables over G0, by the ket "
                 "centre (sd: C, D) on axis kk, per Cartesian column"),
            columns(rule_cell),
            *to_spherical(_add(Var("sd"), Lit(2))),
        )),
    ))
    ket_six: tuple[Stmt, ...] = (
        Note("THE KET'S SIX: the plain row Emn once, G0, then per derivative "
             "the rule on the ket's columns"),
        *emn(),
        Note(f"G0[q] = SUM_p Emn[p] R[p + q], |q| <= {lq + 1}"),
        fold(EMN, lp, G0_ARRAY, lq + 1, "z"),
        ket_side,
    )
    if row_pair:
        ket_six = (
            Note("the row-pair form: the ket's six only when the m or n "
                 "role is on the ket"),
            If(_add(_lt(Var("q2"), Lit(2)), _lt(Var("q3"), Lit(2))),
               ket_six),
        )

    frag_cd = tables_fragment(lc + 1, ld + 1, KET_TABLES)
    ket_body: tuple[Stmt, ...] = (
        Decl("et", Scalar.F64, init=Index("zeta_cd", (ik,))),
        *(Decl(n, Scalar.F64, init=_sub(Var(f"P{d}"), Index("Q", (ik,
                                                                   Lit(d)))))
          for d, n in enumerate(PQ_PARAMS)),
        Decl(THETA, Scalar.F64, init=_c(Fn.SQRT, _c(
            Fn.DIV, _mul(Var("ze"), Var("et")), _add(Var("ze"), Var("et"))))),
        Note(f"[r]^(0) by the plan of the d0 class ({la + 1},{lb}|{lc},{ld})"
             f" at L + 1 = {L1}, each stored into R as it forms"),
        *rec,
        Note(f"the ket's per-axis E, ({lc + 1}, {ld + 1}), compact, its odd-t "
             "entries negated: (-1)^|q|"),
        Inline(frag_cd, _binds(frag_cd, Var("et"), "XQC", "XQD", ik,
                               KET_TABLES)),
        _ket_signs(lc + 1, ld + 1),
        Decl("w", Scalar.F64, init=_mul(Var("sb"), Index("s_cd", (ik,)))),
        Decl("ec2", Scalar.F64, init=_mul(Lit(2.0), Index("ec_cd", (ik,)))),
        Decl("ed2", Scalar.F64, init=_mul(Lit(2.0), Index("ed_cd", (ik,)))),
        Note("THE BRA'S SIX: per derivative, the spherical row's Ed, its fold "
             "with R, the ket's plain columns"),
        bra_side,
        *ket_six,
    )
    frag_ab = tables_fragment(la + 1, lb + 1, ef.AXIS_ARRAYS)
    bra_body: tuple[Stmt, ...] = (
        Decl("ze", Scalar.F64, init=Index("zeta_ab", (ib,))),
        *(Decl(f"P{d}", Scalar.F64, init=Index("P", (ib, Lit(d))))
          for d in range(3)),
        Decl("sb", Scalar.F64, init=_mul(Var("scale"), Index("s_ab", (ib,)))),
        Decl("ea2", Scalar.F64, init=_mul(Lit(2.0), Index("ea_ab", (ib,)))),
        Decl("eb2", Scalar.F64, init=_mul(Lit(2.0), Index("eb_ab", (ib,)))),
        Note(f"the bra's per-axis E, ({la + 1}, {lb + 1}), compact, once per "
             "bra record"),
        Inline(frag_ab, _binds(frag_ab, Var("ze"), "XPA", "XPB", ib,
                               ef.AXIS_ARRAYS)),
        Note("the ket records of the task's ket shell pair"),
        For(ik.name, Var("k0"), Var("k1"), Lit(1), ket_body),
    )
    per_item: tuple[Stmt, ...] = (
        *head,
        Note("the bra records of the task's bra shell pair, serially"),
        For(ib.name, Var("b0"), Var("b1"), Lit(1), bra_body),
    )
    item = Var("item")
    what = ("by the centres of its row pair, uncontracted, the 6 values "
            "of each owned element AtomicAdd-ed at its place as named in "
            "the window of the whole square (the row-pair form)"
            if row_pair else
            "by its four centres, uncontracted, the 12 values of each owned "
            "element AtomicAdd-ed at its place and its transpose in the "
            "window")
    body: tuple[Stmt, ...] = (
        Note(f"d1 SCATTER of the full-ERI class ({la},{lb}|{lc},{ld}): each "
             f"task's whole spherical block differentiated {what} "
             "(felizjueves.gradient.kernel_xsxeri)"),
        Note("PRECONDITION: out is zeroed by the caller; this kernel only "
             "adds"),
        Note(f"launch: one thread per (task, spherical bra row), "
             f"{nsa * nsb} a task, the task the fast index"),
        Decl("item", Scalar.I32, init=_add(Call(Fn.THREAD_X), _mul(
            Call(Fn.BLOCK_X), Call(Fn.BLOCK_DIM_X)))),
        Decl("chunk", Scalar.I32, init=_c(Fn.DIV, item, Var("n_task"))),
        Decl(task.name, Scalar.I32, init=_sub(item, _mul(Var("chunk"),
                                                         Var("n_task")))),
        If(_lt(Var("chunk"), Lit(nsa * nsb)), per_item),
    )
    return Kernel(kname, _params(N_ROW_PAIR_SLOT if row_pair else N_SLOT),
                  body, hc.consts())


def _binds(frag, zeta: Expr, pa: str, pb: str, at: Expr,
           arrays: tuple[str, str, str]) -> dict[str, Expr]:
    out = {k: v for k, v in bindings(frag, zeta, pa, pb, at).items()
           if k in frag.binds}
    for arr in arrays:
        out[arr] = Var(arr)
    return out


def _params(n_slot: int) -> tuple[Param, ...]:
    ntask, nbr, nkr = Var("n_task"), Var("n_brec"), Var("n_krec")
    nbp, nkp, nao = Var("n_bpair"), Var("n_kpair"), Var("n_ao")

    def f64(n: str, *shape: Expr) -> Param:
        return Param(n, Scalar.F64, array=True, shape=shape)

    def i32(n: str, *shape: Expr) -> Param:
        return Param(n, Scalar.I32, array=True, shape=shape)

    out = (
        *(Param(n, Scalar.I32) for n in PARAMS[:10]),
        Param("scale", Scalar.F64),
        f64("zeta_ab", nbr), f64("P", nbr, Lit(3)), f64("XPA", nbr, Lit(3)),
        f64("XPB", nbr, Lit(3)), f64("s_ab", nbr), f64("ea_ab", nbr),
        f64("eb_ab", nbr),
        f64("zeta_cd", nkr), f64("Q", nkr, Lit(3)), f64("XQC", nkr, Lit(3)),
        f64("XQD", nkr, Lit(3)), f64("s_cd", nkr), f64("ec_cd", nkr),
        f64("ed_cd", nkr),
        *(i32(n, nbp) for n in ("brec0", "brec1", "off_a", "off_b")),
        *(i32(n, nkp) for n in ("krec0", "krec1", "off_c", "off_d")),
        i32("task_bra", ntask), i32("task_ket", ntask),
        i32(ROLE, ntask, Lit(5)), i32("pidx", nao, nao),
        Param(OUT, Scalar.F64, array=True, intent=Intent.OUT,
              shape=(Lit(n_slot), Var("n_row"), Var("n_col"))),
    )
    assert tuple(p.name for p in out) == PARAMS
    return out
