"""The analytic nuclear gradients of `E_J`, `E_K` and the fused `E_2e` on
Rys quadrature: `Target.J`, `Target.K` and `Target.F` on `Engine.RYS` at
`derivative_order = 1`.

    build_grj_kernel(spec | (la, lb, lc, ld)) -> Kernel   grj_{la}{lb}{lc}{ld}
    build_grk_kernel(spec | (la, lc, lb, ld)) -> Kernel   grk_{la}{lc}_{lb}{ld}
    build_grf_kernel(spec | (la, lb, lc, ld)) -> Kernel   grf_{la}{lb}{lc}{ld}
    grj_spec / grk_spec / grf_spec(...)        -> Spec    the class's d1 key
    grj_name / grk_name / grf_name(...)        -> str
    hgp_twin(spec)                             -> the same key on Engine.HGP
    rys_values(am, boundary)                   -> the Rys part of grj_ / grf_
    rys_k_nest(am, boundary)                   -> the Rys part of grk_
    n_roots_of(spec | class)                   -> the rule's size, L // 2 + 1 at L + 1

WHAT THEY ARE: THE HGP GRADIENT KERNELS WITH ONE THING REPLACED. Each HGP
gradient kernel -- `kernel_ghj` (`dE_J/dR`, the bra derivative over every
ordered quartet), `kernel_ghk` (`dE_K/dR`, K's Hermite pairing, the bra
derivative) and `kernel_gf` (`dE_J - 1/2 dE_K` in one kernel per F class,
all four centres) -- takes the derivative by the Cartesian rule on
CONTRACTED values: per primitive quartet one VRR to Boys order `L + 1`
over the union of the raised and lowered classes' boundaries, the
boundary values summed into weighted contracted families (`2 alpha`, `2
beta`, ... ride on the primitive, eq 28 being linear in its boundary), one
HRR per derivative class after the nest, the deposit into `G`. The VRR is
the only place the recurrence is the engine's: the families, the HRRs, the
deposit, the staging, the mapping, the parameters and the launch are the
HGP kernel's own, reached through its seam (`kernel_ghj.build_ghj_kernel`'s
and `kernel_gf.build_gf_kernel`'s `values_of`, `kernel_ghk.build_ghk_kernel`'s
`nest_of`). So `grj_` is to `ghj_` what `eri/hjk/kernel_rj.py`'s `rj_` is
to `hj_`, and a `gr*_` unit is a DROP-IN for the HGP unit of the same
class: same signature, grid, block and output, the interpreted drivers
(`gradient.interpreted`) serving both through a `kernel=` / `build=` hook.

THE RYS PART. Where the HGP kernel runs one Boys evaluation and eqs 25-26,
the Rys kernel runs the `N`-point Rys rule (`ir.Rys`, the device
`fj_rys<N>`, `felizjueves.rys.roots`) and, per node, the per-axis 2D VRR
(`rys.recurrence`), whose root sum of `I_x I_y I_z` products IS the
boundary value `[e0|f0]^(0)` the HRR reads (`rys/recurrence.py`'s module
docstring). Two shapes, one per seam:

- `grj_`, `grf_` (`rys_values`): every boundary value of the primitive
  quartet is declared zero in the local the HGP VRR would have declared
  (`hgp.recurrence.vrr_name((e, f, 0))`), the root loop adds into it, and
  the HGP kernel's own weighted accumulate reads it unchanged.
- `grk_` (`rys_k_nest`): `kernel_ghk`'s nest contract is `kernel_hj`'s
  (`HJ.Nest`, the boundary added into the ket-inner sums), so its Rys part
  IS `kernel_rj.rys_nest` of `ghk`'s VRR class, statement for statement.

THE SIZE OF THE RULE. A boundary value `(e0|f0)` with `|e| + |f| = M`
is, per axis, a polynomial in the node of degree `floor(M / 2)`, so `N =
M // 2 + 1` nodes integrate it exactly; the highest boundary value of a
gradient class is one order above the class, `M = L + 1`, so `N =
n_roots(L + 1)` (`n_roots_of`). The 2D tables span the boundary's own
reach on each side -- `max |e|`, `max |f|` -- which for `grf_` is one order
above the class on BOTH sides (the bra-raised and ket-raised classes): the
corner `I(la + lb + 1, lc + ld + 1)` no boundary value reads is not spelled
(`rys.recurrence.root_loop` prunes the locals nothing kept reads, and
`quartet_rule(..., need=loop_reads(loop))` names only the scalars the
pruned loop reads), and the rule is sized by the highest VALUE, not by the
span (`rys.recurrence.quartet_rule`'s `n_roots=`).

THE REACH: `n_roots(L + 1) <= rys.roots.N_MAX = 5`, so `L <= 8`: every
class through `(dd|dd)`, as the d0 Rys `F`, `J` and `K`. A class past it is
refused.

THE KEYS. `Spec(COULOMB, 1, am, Target.J | K | F, engine=Engine.RYS)`,
legal through `spec.GRADIENT_OFF_NATIVE`, keyed
``coulomb/d1/(la,lb|lc,ld)/b1/j.rys/literal``, ``.../k.rys/...`` (`am` K's
Hermite pairing `(la, lc | lb, ld)`) and ``.../f.rys/...`` (`am` the AO
order): the HGP gradient keys with the engine swapped (`hgp_twin`). No
lever (each HGP builder refuses one), one batch.

NOT BITWISE against the HGP twin (another sum); held to it, to the MMD
host (`gradient.host`) and to PySCF by test/test_kernel_grys.py's bounds.

A builder: vendor-neutral IR. It imports neither `ao/` nor
`gradient.host` nor the interpreter nor `reference/`
(test/test_layering.py, rule `grys_builder`).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

from felizjueves.eri.hjk import kernel_hj as HJ
from felizjueves.eri.hjk import kernel_rj as RJ
from felizjueves.gradient import kernel_gf as GF
from felizjueves.gradient import kernel_ghj as GHJ
from felizjueves.gradient import kernel_ghk as GHK
from felizjueves.hgp.recurrence import vrr_name
from felizjueves.hgp.vrr import AmClass, Cart
from felizjueves.ir import Decl, Expr, Kernel, Lit, Note, Scalar, Stmt
from felizjueves.rys import recurrence as rr
from felizjueves.rys.roots import N_MAX, n_roots
from felizjueves.spec import Engine, Operator, Spec, Target

__all__ = [
    "build_grf_kernel",
    "build_grj_kernel",
    "build_grk_kernel",
    "grf_name",
    "grf_spec",
    "grj_name",
    "grj_spec",
    "grk_name",
    "grk_spec",
    "hgp_twin",
    "n_roots_of",
    "rys_k_nest",
    "rys_values",
]

_TARGETS = (Target.J, Target.K, Target.F)
_RECORD = frozenset({*(f"PA_{a}" for a in "xyz"), *(f"QC_{a}" for a in "xyz")})


# --- the keys ----------------------------------------------------------------


def grj_spec(la: int, lb: int, lc: int, ld: int) -> Spec:
    """The Rys `J` class `(la lb | lc ld)` at derivative order 1."""
    return Spec(Operator.COULOMB, 1, (la, lb, lc, ld), Target.J,
                engine=Engine.RYS)


def grk_spec(la: int, lc: int, lb: int, ld: int) -> Spec:
    """The Rys `K` class `(la, lc | lb, ld)` -- K's Hermite pairing -- at
    derivative order 1."""
    return Spec(Operator.COULOMB, 1, (la, lc, lb, ld), Target.K,
                engine=Engine.RYS)


def grf_spec(la: int, lb: int, lc: int, ld: int) -> Spec:
    """The Rys `F` class `(la lb | lc ld)`, AO order, at derivative order 1."""
    return Spec(Operator.COULOMB, 1, (la, lb, lc, ld), Target.F,
                engine=Engine.RYS)


_SPEC_OF = {Target.J: grj_spec, Target.K: grk_spec, Target.F: grf_spec}


def _spec_of(cls: AmClass | Spec, target: Target) -> Spec:
    if isinstance(cls, Spec):
        spec = cls
    elif isinstance(cls, tuple) and len(cls) == 4:
        spec = _SPEC_OF[target](*cls)
    else:
        raise TypeError(f"the Rys {target.value} gradient kernel takes four "
                        f"ints or a Spec, not {cls!r}")
    if (spec.target is not target or spec.engine is not Engine.RYS
            or spec.derivative_order != 1):
        raise ValueError(f"{spec.key()}: this builder builds Target."
                         f"{target.name} on Engine.RYS at derivative order 1 "
                         "only")
    n = n_roots(sum(spec.am) + 1)
    if n > N_MAX:
        raise ValueError(f"{spec.key()}: the gradient's boundary reaches "
                         f"L + 1 = {sum(spec.am) + 1}, which needs {n} Rys "
                         f"nodes; rys.roots stops at N = {N_MAX} ((dd|dd))")
    return spec


def hgp_twin(cls: Spec) -> Spec:
    """The same d1 key on `Engine.HGP`, which the HGP builder validates
    (its levers, its batch count) and builds the structure from."""
    if not isinstance(cls, Spec) or cls.target not in _TARGETS:
        raise TypeError(f"hgp_twin takes a d1 J, K or F Spec, not {cls!r}")
    return replace(_spec_of(cls, cls.target), engine=Engine.HGP)


def n_roots_of(cls: Spec) -> int:
    """The Rys rule's size for a gradient class: `n_roots(L + 1)` (module
    docstring, "THE SIZE OF THE RULE")."""
    return n_roots(sum(_spec_of(cls, cls.target).am) + 1)


def _named(prefix: str, hgp_name: str) -> str:
    return prefix + hgp_name.partition("_")[2]


def grj_name(cls: AmClass | Spec) -> str:
    """`grj_{la}{lb}{lc}{ld}`: `ghj_`'s spelling with the engine's letter."""
    return _named("grj_", GHJ.ghj_name(hgp_twin(_spec_of(cls, Target.J))))


def grk_name(cls: AmClass | Spec) -> str:
    """`grk_{la}{lc}_{lb}{ld}`: `ghk_`'s spelling with the engine's letter."""
    return _named("grk_", GHK.ghk_name(hgp_twin(_spec_of(cls, Target.K))))


def grf_name(cls: AmClass | Spec) -> str:
    """`grf_{la}{lb}{lc}{ld}`: `gf_`'s spelling with the engine's letter."""
    return _named("grf_", GF.gf_name(hgp_twin(_spec_of(cls, Target.F))))


# --- the Rys parts -----------------------------------------------------------


def _scalar(name: str, e: Expr) -> Decl:
    return Decl(name, Scalar.F64, init=e)


def rys_values(am: AmClass, bnd: Sequence[tuple[Cart, Cart]]
               ) -> tuple[frozenset[str], tuple[Stmt, ...]]:
    """`kernel_ghj` / `kernel_gf`'s `values_of` on Rys (module docstring,
    "THE RYS PART"): each boundary value's HGP local declared zero, the
    quartet scalars and the `n_roots(L + 1)` point rule over the span of
    `bnd`, and the root loop adding `I_x I_y I_z` into those locals."""
    bnd = tuple(bnd)
    span: AmClass = (max(sum(e) for e, _ in bnd), 0,
                     max(sum(f) for _, f in bnd), 0)
    n = n_roots(sum(am) + 1)
    if n > N_MAX:
        raise ValueError(f"{am}: L + 1 = {sum(am) + 1} needs {n} Rys nodes; "
                         f"rys.roots stops at N = {N_MAX}")

    def value(e: Cart, f: Cart) -> str:
        return vrr_name((e, f, 0))

    loop = rr.root_loop(span, bnd, value, n_roots=n)
    need = rr.loop_reads(loop)
    body = (
        Note(f"the Rys engine's part: the {len(bnd)} boundary values of this "
             f"primitive quartet, each zeroed, then N = {n} nodes and the 2D "
             f"VRR to (|e|, |f|) <= ({span[0]}, {span[2]}) adding into them "
             "(gradient/kernel_grys.py)"),
        *(Decl(value(e, f), Scalar.F64, init=Lit(0.0)) for e, f in bnd),
        *rr.quartet_rule(span, _scalar, n_roots=n, need=need),
        *loop,
    )
    return need & _RECORD, body


def rys_k_nest(am: AmClass, bnd: Sequence[tuple[Cart, Cart]]) -> HJ.Nest:
    """`kernel_ghk`'s `nest_of` on Rys: `kernel_rj.rys_nest` of the VRR
    class, which adds every boundary value into `kernel_hj`'s accumulators
    -- `ghk`'s ket-inner sums -- as `hgp_nest` does."""
    return replace(RJ.rys_nest(am, bnd), note=(
        "the Rys engine's part of the exchange gradient: N = "
        f"{n_roots(sum(am))} nodes per primitive quartet and the 2D VRR per "
        "node into the HGP boundary (gradient/kernel_grys.py)"))


# --- the kernels -------------------------------------------------------------


def build_grj_kernel(cls: AmClass | Spec, *, name: str | None = None
                     ) -> Kernel:
    """`dE_J/dR` of one ordered class on Rys quadrature: `ghj_` with the
    Rys rule and 2D VRR as its primitive quartet (module docstring)."""
    spec = _spec_of(cls, Target.J)
    la, lb, lc, ld = spec.am
    return GHJ.build_ghj_kernel(
        hgp_twin(spec), name=name or grj_name(spec), values_of=rys_values,
        opening=(f"dE_J/dR by Rys quadrature, class ({la}{lb}|{lc}{ld}) at "
                 f"d1: N = {n_roots_of(spec)} nodes and the 2D VRR per "
                 "primitive quartet into ghj_'s three contractions, its HRRs "
                 "after the nest, then the bra derivative on a's and b's "
                 "atoms (G zeroed by the caller; gradient/kernel_grys.py)"))


def build_grk_kernel(cls: AmClass | Spec, *, name: str | None = None
                     ) -> Kernel:
    """`dE_K/dR` of one K class on Rys quadrature: `ghk_` with
    `kernel_rj.rys_nest` as its primitive nest (module docstring)."""
    spec = _spec_of(cls, Target.K)
    la, lc, lb, ld = spec.am
    twin = hgp_twin(spec)
    return GHK.build_ghk_kernel(
        twin, name=name or grk_name(spec), nest_of=rys_k_nest,
        opening=(f"dE_K/dR by Rys quadrature, K class ({la}{lc}|{lb}{ld}): "
                 f"N = {n_roots_of(spec)} nodes and the 2D VRR of "
                 f"{GHK.vrr_class(twin)} inside the K_AB x K_CD nest, ghk_'s "
                 "raised and lowered HRRs after it, the bra derivative "
                 "contracted with D_ab D_cd (gradient/kernel_grys.py)"))


def build_grf_kernel(cls: AmClass | Spec, *, name: str | None = None,
                     weights: GF.GradWeights = GF.WEIGHTS) -> Kernel:
    """`dE_2e/dR = dE_J - 1/2 dE_K` of one F class on Rys quadrature:
    `gf_` with the Rys rule and 2D VRR as its primitive quartet (module
    docstring). `weights` is `kernel_gf`'s, for a test's mutation."""
    spec = _spec_of(cls, Target.F)
    la, lb, lc, ld = spec.am
    return GF.build_gf_kernel(
        hgp_twin(spec), name=name or grf_name(spec), weights=weights,
        values_of=rys_values,
        opening=(f"dE_2e/dR by Rys quadrature, F class ({la}{lb}|{lc}{ld}) "
                 f"in AO order at derivative order 1: kernel_f's mapping, N "
                 f"= {n_roots_of(spec)} nodes and the 2D VRR per primitive "
                 "quartet over the derivative classes' boundaries, gf_'s "
                 "five weighted families and one HRR per derivative class, "
                 "the derived weights w = deg (4 D_ab D_cd - D_ac D_bd - "
                 "D_ad D_bc) (gradient/kernel_grys.py)"))
