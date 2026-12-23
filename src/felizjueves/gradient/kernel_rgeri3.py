"""The three-center DF gradient kernel on Rys quadrature: `Target.ERI3` at
`derivative_order = 1`, `engine=Engine.RYS`.

    build_rgeri3_kernel(spec | (la, lb, lP)) -> Kernel       one per class
    rgeri3_name(spec | (la, lb, lP))         -> str          rgeri3_{la}{lb}{lP}
    rgeri3_spec(la, lb, lP)                  -> Spec         the class's d1 key
    RYS_GRAD_ERI3_L_MAX                      -> 8: `la + lb + lP + 1 <= 9`

The Rys twin of `kernel_hgeri3` (and so of `kernel_geri3`, McMurchie &
Davidson): the same class, keyed with `engine=Engine.RYS`
(``coulomb/d1/(la,lb|lP)/b1/eri3.rys/literal``), the same parameters in
the same order, the same staging, the same thread mapping (one thread per
cell, an AO shell pair crossed with an aux shell) and the same `G`
contract,

    G[A, k] += SUM_mnP Gam_mnP d(mn|P) / dR_{A,k}

nine `AtomicAdd`s per cell into a `G` ZEROED BY THE CALLER. A caller swaps
one builder for another and changes nothing else (test/df_grad_launch.py's
`run_eri3(engine=)`).

ONE THING DIFFERS FROM `hgeri3_`: the per-(bra record, aux record)
boundary values. `kernel_hgeri3.three_center_gradient_kernel` is the seam:
the derivative classes (`kernel_hgeri3.derivative_tables`: every centre's
raised class, `2 xi`, `2 eta`, `2 gam`, and lowered class), their
primitive-weighted contracted boundary sums, the bra HRRs ([Fock] eq 28)
on those sums, the Cartesian rule on all three centres and the scatter are
`hgeri3_`'s own. Where `hgeri3_` runs the HGP VRR over the union of every
table's boundary (`kernel_hgeri3.boundary`), this one runs the Rys rule
(`ir.Rys`, the device `fj_rys<N>`) and, per node, the per-axis 2D
recurrence (`rys.recurrence.root_loop`) over the rectangle `(E 0 | F 0)`,
`E` and `F` the highest `|e|` and `|f|` of that union, ket-centred (the aux
Gaussian's exponent-0 partner: `QC = 0`, `kernel_reri3`'s rule), and adds
each boundary value's product `I_x I_y I_z` into a local of its `vrr_name`,
zeroed per record pair, which the seam's weighted sums then read: the root
sum is inside the record sums, as `reri3_`'s is.

THE RULE'S SIZE. Every boundary value has `|e| + |f| <= la + lb + lP + 1`
(a raised class), so `N = (la + lb + lP + 1) // 2 + 1` nodes
(`quartet_rule(..., n_roots=)`), not the rectangle's `(E + F) // 2 + 1`:
the 2D tables are formed over the whole rectangle (a few entries no
boundary value reads), the quadrature only as large as the integrand's
degree. `N <= rys.roots.N_MAX = 5` bounds the class at `la + lb + lP <= 8`;
a class past it is refused.

ROUND-OFF, NOT BITWISE, against `gradient.host_df`, `kernel_geri3` and
`kernel_hgeri3`: another recurrence and a quadrature for the Boys function.

SCOPE. Correctness is tested for every class at `la + lb + lP <= 4`
interpreted, `slow` above `tiers.FAST_L_MAX` (test/test_kernel_rgeri3.py);
the CLI ladder is `--rys-grad-eri3-l`. No low-stack form, nothing measured,
nothing run on a card.

    params  exactly kernel_geri3's (its module docstring)

A builder: vendor-neutral IR. It imports neither `ao/` nor
`gradient.host_df` (its witness), nor the interpreter, nor `reference/`,
nor `plan/`, nor the MMD engine.
"""

from __future__ import annotations

from felizjueves.eri.density_fit.kernel_hgp import S_AUX
from felizjueves.gradient.kernel_hgeri3 import (
    KET,
    three_center_gradient_kernel,
)
from felizjueves.hgp import vrr
from felizjueves.hgp.recurrence import vrr_name
from felizjueves.ir import Decl, Expr, Index, Kernel, Lit, Note, Scalar, Stmt, Var
from felizjueves.rys import recurrence as rr
from felizjueves.rys.roots import N_MAX, n_roots
from felizjueves.spec import Engine, Operator, Spec, Target

__all__ = ["RYS_GRAD_ERI3_L_MAX", "build_rgeri3_kernel", "rgeri3_name",
           "rgeri3_spec"]

RYS_GRAD_ERI3_L_MAX = 2 * N_MAX - 2  # la + lb + lP: N = (L + 1)//2 + 1 <= 5


def rgeri3_spec(la: int, lb: int, lP: int) -> Spec:
    """The class `(la, lb, lP)` at derivative order 1 on the Rys engine:
    `.../d1/.../eri3.rys/...`."""
    return Spec(Operator.COULOMB, 1, (la, lb, lP), Target.ERI3,
                engine=Engine.RYS)


def _class(cls: Spec | tuple[int, int, int]) -> tuple[int, int, int]:
    spec = cls if isinstance(cls, Spec) else rgeri3_spec(*cls)
    if (spec.target is not Target.ERI3 or spec.derivative_order != 1
            or spec.engine is not Engine.RYS):
        raise ValueError(f"{spec.key()} is not a d1 Rys Target.ERI3 key")
    if spec.levers:
        raise ValueError(f"{spec.key()}: the gradient kernels take no levers")
    la, lb, lP = spec.am
    if n_roots(la + lb + lP + 1) > N_MAX:
        raise ValueError(f"{spec.key()}: the raised classes need "
                         f"{n_roots(la + lb + lP + 1)} Rys nodes; rys.roots "
                         f"stops at N = {N_MAX} "
                         f"(la + lb + lP <= {RYS_GRAD_ERI3_L_MAX})")
    return la, lb, lP


def rgeri3_name(cls: Spec | tuple[int, int, int]) -> str:
    """`rgeri3_` and the three `l`s, `_`-separated once any is two digits
    (`kernel_hgeri3.hgeri3_name`'s rule, `r` for the engine)."""
    am = _class(cls)
    return "rgeri3_" + ("_" if max(am) > 9 else "").join(map(str, am))


def _values(L: int):
    """The seam's `values(dag)`: one aux record's boundary values by the Rys
    rule (module docstring)."""
    def values(dag: vrr.VrrDag) -> tuple[Stmt, ...]:
        bnd = [(e, f) for e, f, _ in dag.targets]
        rect = (max(sum(e) for e, _ in bnd), 0,
                max(sum(f) for _, f in bnd), 0)
        n = n_roots(L + 1)
        ik = Var(KET)

        def scalar(name: str, e: Expr) -> Decl:
            return Decl(name, Scalar.F64, init=e)

        loop = rr.root_loop(rect, bnd, lambda e, f: vrr_name((e, f, 0)),
                            n_roots=n, ket_centred=True)

        return (
            Note("the aux record: Q = C = A_k, U_Q = s_aux (an exponent-0 "
                 "partner: QC = 0)"),
            *(Decl(f"Qk{d}", Scalar.F64, init=Index("A", (ik, Lit(d))))
              for d in range(3)),
            Decl("Uq", Scalar.F64, init=Index(S_AUX, (ik,))),
            Note(f"[e0|f0]^(0) by the Rys rule, every boundary value of the "
                 f"derivative HRRs at once over the rectangle {rect}, N = "
                 f"{n} nodes for |e| + |f| <= {L + 1}"),
            *(Decl(vrr_name(t), Scalar.F64, init=Lit(0.0))
              for t in dag.targets),
            *rr.quartet_rule(rect, scalar, bra=("pe", "P", "up"),
                             ket=("aq", "Qk", "Uq"), n_roots=n,
                             need=rr.loop_reads(loop)),
            *loop,
        )
    return values


def build_rgeri3_kernel(cls: Spec | tuple[int, int, int], *,
                        name: str | None = None) -> Kernel:
    """The Rys three-center gradient kernel of one class (module
    docstring); its parameters, launch and `G` contract are
    `kernel_geri3.build_geri3_kernel`'s."""
    la, lb, lP = _class(cls)
    L = la + lb + lP
    return three_center_gradient_kernel(
        (la, lb, lP), _values(L), name=name or rgeri3_name((la, lb, lP)),
        engine=f"Rys quadrature (N = {n_roots(L + 1)} nodes)",
        origin="gradient/kernel_rgeri3.py")
