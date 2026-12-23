"""The one-electron nuclear gradients by the Rys route: `S`, `T` and `V` at
`derivative_order = 1` on `Engine.RYS`, built as `Kernel`s.

    build_rys_grad_kernel(spec | (target, la, lb)) -> Kernel   one per class
    rys_grad_name(spec | (target, la, lb))         -> str      its name
    rys_grad_spec(target, la, lb)                  -> Spec     the d1 key

The contractions `kernel_g1e`'s `gs_` / `gt_` / `gv_` write
(`felizjueves.gradient`'s package docstring; `gradient.host.
overlap_gradient`, `kinetic_gradient` and `potential_gradient` are the
references),

    G[X, k] += SUM_mn M_mn dO_mn / dR_{X,k},   O = S, T or V

`V`'s Hellmann-Feynman row of every nucleus included, on the third engine:
`rgs_{la}{lb}`, `rgt_{la}{lb}` and `rgv_{la}{lb}`, shells through f
(`L_MAX = 3`), Cartesian. Each is a DROP-IN for the HGP gradient unit of
its class (`gradient.kernel_hgs`'s `hgs_`, `kernel_hgt`'s `hgt_`,
`kernel_ghv`'s `ghv_`): the same parameters, staging
(`gradient.host.pair_records`), launch (`launch_shape`, one thread per
contracted shell pair) and `G`, the same atomic adds.

THE DERIVATIVE IS THE HGP KERNELS'. On a primitive Cartesian Gaussian,
`d/dA_k |a) = 2 alpha |a + 1_k) - a_k |a - 1_k)` (and `B`'s twin), the
exponent folded into the boundary before the contraction, so each HGP
gradient kernel reads a few WEIGHTED CONTRACTED TABLES of the boundary
`(e|0)` (`hgs_`: unweighted, `2 alpha`, `2 beta`; `hgt_`: six weighted
`(2 alpha)^p beta^n`, its boundary to `la + lb + 3`; `ghv_`: three per
nucleus, `-Z_C` folded in, `C`'s row `-(dA + dB)` by translational
invariance), runs one HRR per table on contracted values and combines.
Those modules expose that skeleton as `assemble(la, lb, record=...)`; their
own `record` is the per-primitive-pair HGP VRR. This module passes the Rys
factorisation in its place, `one_electron.kernel_rys`'s, so the Rys and HGP
units of one class differ in the per-record body and the notes, nowhere
else (the IR outside the record loop is tested equal).

THE ROUTE per primitive pair, `PA = P - A` (`kernel_rys`'s docstring):

    S, T     the nodeless 1D overlap recurrence per axis,
             I_d(0) = 1, I_d(i + 1) = PA_d I_d(i) + i/(2 zeta) I_d(i - 1),
             (e|0) = u I_x(e_x) I_y(e_y) I_z(e_z), u = s_ab K_AB,
             formed once per element of the tables' union and added into
             each table that reads it, times its weight: exact, no node
    V        per nucleus C, the N = (la + lb + 1) // 2 + 1 point Rys rule at
             T = zeta |P - C|^2 (`ir.Rys`, `fj_rys<N>`) and
             `rys.recurrence.root_loop`'s bra recurrence at the point-charge
             limit (`WP = C - P`, `q/(p + q) = 1`), the weight scale
             S = -Z_C w0, into one per-record value per element, then
             added into each table times its weight

The `V` boundary reads one degree more than `rv_`'s (`la + lb + 1`, the
raised bra / ket), so one node more at even `la + lb`: `N` points integrate
`x^m` exactly for `m <= 2N - 1`, and the boundary is a polynomial of degree
`la + lb + 1` in the node.

DEAD CODE IS NEVER EMITTED (#92's filter): a 1D entry, a recurrence scalar
or a weight only where a table reads it.

ROUND-OFF, NOT BITWISE, against the hosts and the HGP twins: another
recurrence, another association, and for `V` a quadrature in place of the
Boys function (`rys.roots`). test/test_kernel_rys_grad.py states its bounds.

A builder: vendor-neutral IR. It imports neither `ao/` nor `gradient.host`
(its witness), nor the interpreter, nor `reference/`.
"""

from __future__ import annotations

from felizjueves.gradient import kernel_ghv, kernel_hgs, kernel_hgt
from felizjueves.hgp.vrr import ZERO, Cart
from felizjueves.ir import (
    Assign,
    Call,
    Decl,
    Expr,
    Fn,
    Index,
    Kernel,
    Lit,
    Note,
    Rys,
    Scalar,
    Stmt,
    Var,
)
from felizjueves.one_electron.kernel_hgp import boundary_union
from felizjueves.one_electron.kernel_rys import (
    _TWO_OVER_SQRT_PI,
    _overlap_tables,
    _product,
    _record_scalars,
)
from felizjueves.rys import recurrence as rr
from felizjueves.rys.roots import N_MAX, n_roots
from felizjueves.spec import OPERATOR_OF, Engine, Spec, Target

__all__ = ["L_MAX", "TARGETS", "build_rys_grad_kernel", "launch_shape",
           "pair_arrays", "rys_grad_name", "rys_grad_spec"]

L_MAX = 3  # through f: the HGP twins' scope, and this module's checked one
TARGETS = (Target.S, Target.T, Target.V)  # `--rys-grad-l`'s, in its order
_PREFIX = {Target.S: "rgs", Target.T: "rgt", Target.V: "rgv"}
_AXES = "xyz"

# The parameter block, the staging and the launch are the HGP twins'.
launch_shape = kernel_hgs.launch_shape
pair_arrays = kernel_hgs.pair_arrays


# ---------------------------------------------------------------------------
# The key
# ---------------------------------------------------------------------------


def rys_grad_spec(target: Target, la: int, lb: int) -> Spec:
    """The pair class `(la, lb)` of `target`'s gradient on `Engine.RYS`."""
    return Spec(OPERATOR_OF[target], 1, (la, lb), target, engine=Engine.RYS)


def _class(cls: Spec | tuple[Target, int, int]) -> tuple[Target, int, int]:
    spec = cls if isinstance(cls, Spec) else rys_grad_spec(*cls)
    if (spec.target not in TARGETS or spec.derivative_order != 1
            or spec.engine is not Engine.RYS):
        raise ValueError(f"{spec.key()} is not a d1 Rys S / T / V key; the "
                         "Rys one-electron d0 kernels are "
                         "one_electron.kernel_rys, the HGP gradients "
                         "kernel_hgs / kernel_hgt / kernel_ghv")
    if spec.levers:
        raise ValueError(f"{spec.key()}: the gradient kernels take no levers")
    la, lb = spec.am
    if max(la, lb) > L_MAX:
        raise ValueError(f"{spec.key()}: the Rys one-electron gradients are "
                         f"built for shells through f only (l <= {L_MAX})")
    if spec.target is Target.V and n_roots(la + lb + 1) > N_MAX:
        raise ValueError(f"{spec.key()}: needs {n_roots(la + lb + 1)} Rys "
                         f"nodes; rys.roots stops at N = {N_MAX}")
    return spec.target, la, lb


def rys_grad_name(cls: Spec | tuple[Target, int, int]) -> str:
    """The name `build_rys_grad_kernel(cls)` gives its kernel, unbuilt:
    `rgs_{la}{lb}`, `rgt_`, `rgv_` (the HGP twins' `hgs_` / `hgt_` / `ghv_`
    with the engine's letter)."""
    target, la, lb = _class(cls)
    return f"{_PREFIX[target]}_{la}{lb}"


# ---------------------------------------------------------------------------
# Small spellings
# ---------------------------------------------------------------------------


def _c(fn: Fn, *args: Expr) -> Call:
    return Call(fn, args)


def _sum(xs: list[Expr]) -> Expr:
    out = xs[0]
    for x in xs[1:]:
        out = _c(Fn.ADD, out, x)
    return out


def _digits(e: Cart) -> str:
    return "_".join(map(str, e))


def _weighted(acc: str, weight: str | None, value: Expr) -> Assign:
    """`acc += weight * value` (`weight` None: unweighted)."""
    v = value if weight is None else _c(Fn.MUL, Var(weight), value)
    return Assign(Var(acc), _c(Fn.ADD, Var(acc), v))


# ---------------------------------------------------------------------------
# The per-record bodies
# ---------------------------------------------------------------------------


def _overlap_record(bounds: dict, weights: list[Stmt],
                    weight: dict, acc) -> list[Stmt]:
    """`S` and `T`: the record's scalars and weights, the nodeless 1D tables
    once, every element of the tables' union once as `ov_e`, then into
    each table that reads it times its weight (module docstring)."""
    es = boundary_union(bounds)
    table_stmts, tables = _overlap_tables(es)
    record: list[Stmt] = [
        *_record_scalars(es),
        *weights,
        Note("the 1D overlap recurrence per axis, I(i + 1) = PA I(i) "
             "+ i/(2 zeta) I(i - 1), the seed u in the z axis"),
        *table_stmts,
        Note("the boundary: (e|0) = I_x I_y I_z, once per element, into "
             "each table that reads it times its weight"),
    ]
    record += [Decl(f"ov_{_digits(e)}", Scalar.F64, init=_product(tables, e))
               for e in es]
    for t, bnd in bounds.items():
        record += [_weighted(acc(t, e), weight[t], Var(f"ov_{_digits(e)}"))
                   for e in bnd]
    return record


def _overlap_s(la: int, lb: int, bounds: dict) -> list[Stmt]:
    return _overlap_record(bounds, kernel_hgs.weight_decls(),
                           kernel_hgs.WEIGHT, kernel_hgs.acc_name)


def _overlap_t(la: int, lb: int, bounds: dict) -> list[Stmt]:
    return _overlap_record(bounds, kernel_hgt.weight_decls(bounds),
                           kernel_hgt.WEIGHT, kernel_hgt.acc_name)


def _nuclear(la: int, lb: int, bounds: dict) -> list[Stmt]:
    """`V`, inside `kernel_ghv`'s nucleus loop: the record's scalars and
    weights, the Rys rule at `T = zeta |P - C|^2`, `root_loop`'s bra
    recurrence at the point-charge limit into one value per element, then
    into each table times its weight (module docstring)."""
    es = boundary_union(bounds)
    k, c = Var(kernel_ghv._REC), Var(kernel_ghv.NUC)
    cls = (la + lb + 1, 0, 0, 0)  # the raised boundary's span
    n = n_roots(la + lb + 1)
    assert max(sum(e) for e in es) == la + lb + 1
    record: list[Stmt] = [*_record_scalars(es), *kernel_ghv.weight_decls()]
    if "q_ppq" in rr.scalar_needs(cls):
        record += [Note("the point-charge limit of the ket, q -> infinity: "
                        "q/(p+q) -> 1, so B10 = (1 - x)/(2 zeta)"),
                   Decl("q_ppq", Scalar.F64, init=Lit(1.0))]
    wp = [Var(f"WP_{ax}") for ax in _AXES]
    record += [
        Note("the point-charge limit: W -> C, so WP = C - P"),
        *(Decl(f"WP_{ax}", Scalar.F64, init=_c(
            Fn.SUB, Index("Cnuc", (c, Lit(d))), Index(f"p_{ax}", (k,))))
          for d, ax in enumerate(_AXES)),
        Decl(rr.NODES, Scalar.F64, (Lit(n),)),
        Decl(rr.WEIGHTS, Scalar.F64, (Lit(n),)),
        Note(f"the {n}-point Rys rule at T = zeta |P - C|^2: SUM w x^m = F_m, "
             f"exact to m = {2 * n - 1} >= la + lb + 1"),
        Rys(rr.NODES, rr.WEIGHTS, n, _c(Fn.MUL, Var("zeta"), _sum(
            [_c(Fn.MUL, v, v) for v in wp]))),
        Note("w0 = s_ab K_AB (2/sqrt(pi)) sqrt(zeta) = c_a c_b K_AB "
             "2 pi / zeta"),
        Decl("w0", Scalar.F64, init=_c(Fn.MUL, _c(
            Fn.MUL, Var("u"), Lit(_TWO_OVER_SQRT_PI)),
            _c(Fn.SQRT, Var("zeta")))),
        Note("the weight scale, S = -Z w0: the attractive sign enters here, "
             "so the root loop's v + S w I_x I_y I_z is v - Z u"),
        Decl(rr.WEIGHT_SCALE, Scalar.F64, init=_c(
            Fn.MUL, Lit(-1.0), _c(Fn.MUL, Index("Z", (c,)), Var("w0")))),
        Note("this record's boundary (e|0) of nucleus c, from 0.0 over the "
             "nodes"),
        *(Decl(f"vn_{_digits(e)}", Scalar.F64, init=Lit(0.0)) for e in es),
        *rr.root_loop(cls, tuple((e, ZERO) for e in es),
                      lambda e, f: f"vn_{_digits(e)}", n_roots=n),
        Note("into each table times its weight"),
    ]
    for t, bnd in bounds.items():
        record += [_weighted(kernel_ghv.acc_name(t, e), kernel_ghv.WEIGHT[t],
                             Var(f"vn_{_digits(e)}")) for e in bnd]
    return record


# ---------------------------------------------------------------------------
# The builder
# ---------------------------------------------------------------------------

_SOURCE = "gradient/kernel_rys_grad.py"
_NODELESS = ("the pair's primitive pairs, serially: the Rys factorisation "
             "per record, I_x I_y I_z by the nodeless 1D recurrence")


def build_rys_grad_kernel(cls: Spec | tuple[Target, int, int], *,
                          name: str | None = None) -> Kernel:
    """The Rys one-electron gradient kernel of one class.

    `cls` is a d1 Rys `Target.S` / `T` / `V` `Spec`, or `(target, la, lb)`.
    See the module docstring.
    """
    target, la, lb = _class(cls)
    name = name or rys_grad_name((target, la, lb))
    if target is Target.S:
        return kernel_hgs.assemble(
            la, lb, name=name, record=_overlap_s,
            title="Rys gradient of the overlap", source=_SOURCE,
            per_record=f"{_NODELESS}, to la + lb + 1")
    if target is Target.T:
        return kernel_hgt.assemble(
            la, lb, name=name, record=_overlap_t,
            title="Rys gradient of the kinetic energy", source=_SOURCE,
            per_record=f"{_NODELESS}, to la + lb + 3")
    n = n_roots(la + lb + 1)
    return kernel_ghv.assemble(
        la, lb, name=name, record=_nuclear,
        title=("Rys nuclear-attraction gradient, class (la, lb) = ({la}, "
               "{lb}): G[X, k] += SUM_mn M_mn dV_mn/dR_Xk, the Rys rule per "
               "primitive pair and nucleus, the contraction, the HRR on "
               f"contracted values ({_SOURCE})"),
        per_record=("the pair's primitive pairs, serially: per record the "
                    f"{n}-point Rys rule and its 1D recurrence, to "
                    "la + lb + 1"))
