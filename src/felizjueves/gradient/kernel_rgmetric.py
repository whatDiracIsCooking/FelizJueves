"""The DF metric gradient on Rys quadrature: `Target.METRIC` at d1, `engine=RYS`.

    build_rgmetric_kernel(spec | (lP, lQ)) -> Kernel   rgmetric_{lP}{lQ}
    rgmetric_spec(lP, lQ)                  -> Spec     `.../d1/.../metric.rys/...`
    rgmetric_name(spec | (lP, lQ))         -> str
    RYS_GRAD_METRIC_L_MAX                  -> 8: `lP + lQ + 1 <= 9`, N <= 5

The Rys twin of `kernel_hgmetric` (and so of `kernel_gmetric`): per aux
shell pair `(P, Q)`, staged as the d0 kernels stage it, the pair's
contribution to

    G[A, k] += SUM_PQ W_PQ d(P|Q) / dR_{A,k}

with the SAME parameters, launch, weights and `G` contract, so a caller
swaps one builder for another and changes nothing else
(`test/df_grad_launch.run_metric` takes `engine=`). `gradient.host_df.
metric_gradient` is the witness.

ONE THING DIFFERS FROM `hgmetric_`: how a Q record's raised and lowered
values `[a +- 1_k | b]` are formed. `kernel_hgmetric.metric_gradient_kernel`
is the seam; where the HGP kernel runs the HGP VRR of `hgmetric_dag`, this
one runs the Rys rule (`ir.Rys`, the device `fj_rys<N>`) and, per node, the
per-axis 2D recurrence (`rys.recurrence.root_loop`) over the rectangle
`(lP + 1 0 | lQ 0)`, single-centre on both sides (an aux Gaussian has an
exponent-0 partner: `PA = QC = 0`, `kernel_rmetric`'s rule), and adds each
target's product `I_x I_y I_z` into a local of that target's `vrr_name`,
zeroed per record. So the Cartesian rule, the `2 alpha_P` applied per
primitive inside the record loops, the weights `w_ab` and the scatter
(`G[atom_p] += g`, `G[atom_q] -= g`, `d/dB = -d/dA`) are `hgmetric_`'s own.

THE RULE'S SIZE. The raised class `(lP + 1 | lQ)` is the highest boundary
value, `|e| + |f| = lP + lQ + 1`, so `N = (lP + lQ + 1) // 2 + 1` nodes,
one more than `rmetric_` for an even `lP + lQ`. `N <= rys.roots.N_MAX = 5`
bounds the class at `lP + lQ <= 8`; a class past it is refused.

ROUND-OFF, NOT BITWISE, against `host_df`, `kernel_gmetric` and
`kernel_hgmetric`: another recurrence and a quadrature for the Boys
function (`rys.roots`: within 3.4e-15 of a 40-digit route, `N <= 5`).

SCOPE. Correctness is tested for every class `lP <= lQ`, `lP + lQ <= 8`
interpreted (test/test_kernel_rgmetric.py, `L > tiers.FAST_L_MAX` `slow`);
the CLI ladder is `--rys-grad-metric-l`. Nothing is measured, nothing has
run on a card.

    params  exactly kernel_gmetric's (its module docstring)

A builder: vendor-neutral IR. It imports neither `ao/` nor
`gradient.host_df` (its witnesses), nor `plan/`, nor `mmd/`, nor the
interpreter, nor `reference/`, nor a backend.
"""

from __future__ import annotations

from felizjueves.eri.density_fit.kernel_hgp import S_AUX
from felizjueves.gradient.kernel_hgmetric import (
    KET,
    hgmetric_dag,
    hgmetric_spec,
    metric_gradient_kernel,
)
from felizjueves.hgp.recurrence import vrr_name
from felizjueves.ir import Decl, Expr, Index, Kernel, Lit, Note, Scalar, Stmt, Var
from felizjueves.rys import recurrence as rr
from felizjueves.rys.roots import N_MAX, n_roots
from felizjueves.spec import Engine, Operator, Spec, Target

__all__ = ["RYS_GRAD_METRIC_L_MAX", "build_rgmetric_kernel", "rgmetric_name",
           "rgmetric_spec"]

RYS_GRAD_METRIC_L_MAX = 2 * N_MAX - 2  # lP + lQ: N = (lP + lQ + 1)//2 + 1 <= 5


def rgmetric_spec(lP: int, lQ: int) -> Spec:
    """The aux class `(lP, lQ)` at d1 on the Rys engine."""
    return Spec(Operator.COULOMB, 1, (lP, lQ), Target.METRIC,
                engine=Engine.RYS)


def _class(cls: Spec | tuple[int, int]) -> tuple[int, int]:
    spec = cls if isinstance(cls, Spec) else rgmetric_spec(*cls)
    if (spec.target is not Target.METRIC or spec.derivative_order != 1
            or spec.engine is not Engine.RYS):
        raise ValueError(f"{spec.key()} is not a d1 Rys Target.METRIC key")
    if spec.levers:
        raise ValueError(f"{spec.key()}: the gradient kernels take no levers")
    lP, lQ = spec.am
    if n_roots(lP + lQ + 1) > N_MAX:
        raise ValueError(f"{spec.key()}: the raised class needs "
                         f"{n_roots(lP + lQ + 1)} Rys nodes; rys.roots stops "
                         f"at N = {N_MAX} (lP + lQ <= {RYS_GRAD_METRIC_L_MAX})")
    return lP, lQ


def rgmetric_name(cls: Spec | tuple[int, int]) -> str:
    """`rgmetric_` and the two `l`s, `_`-separated once any is two digits."""
    am = _class(cls)
    return "rgmetric_" + ("_" if max(am) > 9 else "").join(map(str, am))


def _values(lP: int, lQ: int) -> tuple[Stmt, ...]:
    """One Q record's raised and lowered values by the Rys rule (module
    docstring), each target `(e, f, 0)` of `hgmetric_dag` as the local
    `vrr_name` of it."""
    targets = hgmetric_dag(hgmetric_spec(lP, lQ)).targets
    rect = (lP + 1, 0, lQ, 0)
    iq = Var(KET)

    def scalar(n: str, e: Expr) -> Decl:
        return Decl(n, Scalar.F64, init=e)

    loop = rr.root_loop(rect, [(e, f) for e, f, _ in targets],
                        lambda e, f: vrr_name((e, f, 0)),
                        n_roots=n_roots(lP + lQ + 1), single_centre=True)

    return (
        Note("the Q record: q = alpha, Q = A_q, U_Q = s_aux (an exponent-0 "
             "partner)"),
        Decl("q", Scalar.F64, init=Index("alpha", (iq,))),
        *(Decl(f"Qk{d}", Scalar.F64, init=Index("A", (iq, Lit(d))))
          for d in range(3)),
        Decl("Uq", Scalar.F64, init=Index(S_AUX, (iq,))),
        Note("[a +- 1_k | b] of this record pair, summed over the nodes"),
        *(Decl(vrr_name(t), Scalar.F64, init=Lit(0.0)) for t in targets),
        *rr.quartet_rule(rect, scalar, bra=("pe", "A", "up"),
                         need=rr.loop_reads(loop)),
        Note("single-centre sides: P - A = Q - C = 0, so C00 = x (W - P) "
             "and D00 = x (W - Q)"),
        *loop,
    )


def build_rgmetric_kernel(cls: Spec | tuple[int, int], *,
                          name: str | None = None) -> Kernel:
    """The Rys metric gradient kernel of one aux class (module docstring);
    its parameters, launch and `G` contract are `kernel_gmetric`'s."""
    lP, lQ = _class(cls)
    return metric_gradient_kernel(
        lP, lQ, _values(lP, lQ), name=name or rgmetric_name((lP, lQ)),
        engine=f"Rys quadrature (N = {n_roots(lP + lQ + 1)} nodes)",
        origin="gradient/kernel_rgmetric.py")
