"""The kernel-body lever vocabulary, and which target may pull which lever (#337).

`Spec.levers` names departures from the literal reconstruction. Before
milestone 13 every such name belonged to a layer AROUND the kernel builder:
`no-sieve` and `tuned` to the plan layer (`plan/sieve.py`,
`plan/pipeline.py`), `recycle` to lowering (`lower.LEVERS`, applied after the
builder). Nothing could change an emitted statement. A KERNEL-BODY lever is
the missing kind: a name the builder itself reads, which changes the `Kernel`
it builds (a fused contraction, a precision, a thread mapping, ...).

THIS MODULE IS THE SEAM ONLY. It declares the vocabulary as DATA -- one
`Lever` per name in `VOCABULARY` -- and, per lever, a total legality table
over every target: legal, or refused with the REASON (the pattern of
`spec._PAIR_BATCH_REFUSAL` and `spec._F_BATCH_REFUSAL`, so a later reader
learns why, not just that). No lever's behaviour lands here: `VOCABULARY`
ships empty, and each lever issue of milestone 13 adds ONE entry here plus its
behaviour in its builder. Adding a lever is never an edit to `Spec`.

WHO READS IT.
  - `Spec.__post_init__` refuses a vocabulary lever on a target its table
    refuses, with the stated reason. A name NOT in the vocabulary is another
    layer's and passes through untouched, so its own layer refuses it as it
    always has (`plan.dag.build`: "no lever is implemented in the plan
    layer"); every pre-existing `Spec` and `Spec.key()` is unchanged.
  - The kernel builders (`kernel.build_pq_kernel(s)`,
    `kernel_k.build_k_kernel(s)`, and since #340 `kernel_f.build_f_kernel`,
    which has no plan to hand the rest to and so refuses them) split a
    spec's levers through the key (`Spec.kernel_body_levers`,
    `Spec.without_kernel_body_levers`, which call `split`; a builder never
    imports this module): the kernel-body ones stay with the builder,
    which records each in the built `Kernel` as a `Note` (`provenance`),
    and the rest go to the plan, which never sees a kernel lever. With no kernel
    lever the builders' output is byte-identical to before.

THE NAMES ARE ONE NAMESPACE. A kernel lever may not reuse a name another
layer owns (`OTHER_LAYERS`, restated here so this module stays a leaf; a test
pins it to `plan.sieve.NO_SIEVE`, `plan.pipeline.TUNED` and `lower.LEVERS`).

A leaf: it imports nothing from the package, so `spec` may import it. Targets
are named by their key slot (`Target.J == "j"`, a `StrEnum`), and
`TARGET_SLOTS` is pinned to `spec.Target` by a test. Since #401 a target on a
non-native recurrence is a slot of its own (`ENGINE_SLOTS`: `j.hgp`,
`k.hgp`, `spec.Spec.target_slot`), so legality is per SLOT (`SLOTS`) and
`refusal` takes the spec's `target_slot`.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

__all__ = [
    "DEFAULT_REFUSALS",
    "ENGINE_SLOTS",
    "OTHER_LAYERS",
    "SLOTS",
    "TARGET_SLOTS",
    "VOCABULARY",
    "Lever",
    "is_kernel_lever",
    "order_refusal",
    "provenance",
    "refusal",
    "split",
]

# Every `spec.Target`'s key slot, in the enum's order (pinned by a test).
TARGET_SLOTS: tuple[str, ...] = ("j", "dq", "jab", "k", "s", "t", "v", "f",
                                 "schwarz", "sx", "metric", "eri3",
                                 "pair_bound", "record_bound", "dipole",
                                 "quadrupole", "kx1", "kxc", "jx", "eri",
                                 "eri_dense", "soj", "sok", "soeri3",
                                 "octopole")

# THE ENGINE SLOTS (#401). A target built on a recurrence other than its
# native one keys as `<target>.<engine>` (`spec.Spec.target_slot`), and the
# same lever can mean nothing there: an MMD J lever acts on the [p|q] tower,
# which an HGP J kernel never runs. So legality is per SLOT, and every
# legality table covers these too. Only the off-native pairings `spec`
# admits are slots (HGP J and HGP K, the HGP one-electron S, T, V, dipole
# and quadrupole of `one_electron.kernel_hgp`, and the HGP DF metric and three-center
# of `eri.density_fit.kernel_hgp`; and the fused F and the split J and K on
# Rys quadrature, `eri.fock.kernel_frys`, `eri.hjk.kernel_rj` and
# `eri.hjk.kernel_rk`, and the Rys
# one-electron S, T, V, dipole and quadrupole of `one_electron.kernel_rys`,
# and the Rys metric of `eri.density_fit.kernel_rmetric`, and the Rys
# three-center of
# `eri.density_fit.kernel_reri3`; and the octopole on HGP and Rys, last so
# no earlier slot moves; and the HGP three-center spin-orbit tensor of
# `gradient.kernel_hsoeri3` (#821), after them; and the Rys spin-orbit
# three-center of `gradient.kernel_rsoeri3` (#824); and the spin-orbit
# J_k on HGP (#822); and the Rys spin-orbit exchange matrix of
# `gradient.kernel_rsok` (#826) and J_k of `gradient.kernel_rsoj`
# (#825); and the spin-orbit K_k on HGP of `gradient.kernel_hsok`
# (#823); a test pins this to `spec`).
ENGINE_SLOTS: tuple[str, ...] = ("j.hgp", "k.hgp", "s.hgp", "t.hgp", "v.hgp",
                                 "dipole.hgp", "quadrupole.hgp",
                                 "metric.hgp", "eri3.hgp",
                                 "f.rys", "j.rys", "k.rys", "s.rys", "t.rys",
                                 "v.rys", "dipole.rys", "quadrupole.rys",
                                 "metric.rys",
                                 "eri3.rys", "octopole.hgp", "octopole.rys",
                                 "soeri3.hgp",
                                 "soeri3.rys",  # rsoeri3_ (#824)
                                 "soj.hgp",  # hsoj_ (#822)
                                 "sok.rys",  # rsok_ (#826)
                                 "soj.rys",  # rsoj_ (#825)
                                 "sok.hgp")  # hsok_ (#823)

# Every slot a legality table covers: each target's native slot, then the
# engine slots.
SLOTS: tuple[str, ...] = TARGET_SLOTS + ENGINE_SLOTS

# Every derivative order a lever may be legal at: `spec.DERIVATIVE_ORDERS`,
# restated (this module is a leaf; a test pins the two).
ORDERS: frozenset[int] = frozenset((0, 1, 2, 3, 4))

# The `Spec.levers` names owned by layers other than the kernel builder.
OTHER_LAYERS: Mapping[str, str] = MappingProxyType({
    "no-sieve": "plan layer (plan/sieve.py, #162)",
    "tuned": "plan layer (plan/pipeline.py, #161)",
    "recycle": "lowering (lower.py, #55)",
})

_ONE_THREAD_PER_RECORD = (
    "has no kernel-body lever surface: it is one thread per record over an "
    "E fragment, with no [p|q] recurrence region and no batch for a lever to "
    "act on"
)

# F'S LEGALITY (#340). The fused Fock kernel (`kernel_f`, [Fock] §3.2) is the
# HGP engine: one block per bra pair, one thread per contracted quartet, the
# VRR inside the K_CD x K_AB nest, the HRR on contracted values after it, the
# six-block predigest and an atomic flush. It has NO [p|q] region, no Hermite
# targets and no E transform, so a lever written for the MMD kernels (J, K)
# has nothing there to act on, and F refuses it by default -- the J/K
# defaults' "unless its entry says so", with the HGP reason spelled out. F's
# own levers (#350-#361) each add "f" to their entry's `legal`: VRR boundary
# grouping (#350), the block-level Fab reduction (#351), a monotone ket key
# and break (#352), struct-typed pair reads (#353), the ETR recurrence
# (#354), mixed precision (#355; one name with the J instance where that
# declares it), the sliced HRR (#356), the per-group VRR schedule (#357),
# the atomic-free write-back (#358), the interleaved digest (#359), the
# per-bra-element buffer split (#360) and slice sub-slicing (#361). None is
# batch-shaped: `Spec.n_batches` stays 1 for F (`spec._F_BATCH_REFUSAL`),
# and #350's group count is that lever's own parameter, not the batch field.
# A NON-vocabulary lever (`OTHER_LAYERS`, or any other name) is refused by
# `kernel_f` itself (`kernel_f.F_NO_OUTER_LAYER`): the plan layer refuses an
# F spec and lowering's `recycle` is applied to [p|q] only, so no layer
# around the fused kernel would read it and the build would silently be the
# literal one.
_F_REFUSAL = (
    "the fused F kernel is the HGP engine ([Fock] §3.2): it has no [p|q] "
    "region, no Hermite targets and no E transform for an MMD lever to act "
    "on, so a lever is admitted on Target.F only when its entry names F "
    "(#350-#361); none is batch-shaped, n_batches stays 1"
)

# Why each target refuses a kernel-body lever unless the lever's own table
# says otherwise. A `Lever` that is illegal on a target may give its own,
# sharper reason; these are the defaults a declaration starts from.
DEFAULT_REFUSALS: Mapping[str, str] = MappingProxyType({
    "j": "no kernel-body lever is admitted on Target.J unless its entry says so",
    "k": "no kernel-body lever is admitted on Target.K unless its entry says so",
    "dq": f"the DQ kernel {_ONE_THREAD_PER_RECORD}",
    "jab": f"the JAB kernel {_ONE_THREAD_PER_RECORD}",
    "s": f"the S kernel {_ONE_THREAD_PER_RECORD}",
    "t": f"the T kernel {_ONE_THREAD_PER_RECORD}",
    "v": (
        "the V kernel has the J recurrence but no option surface: milestone "
        "11 shipped it one batch, by decision, and a V lever is a follow-up "
        "nobody has declared"
    ),
    "f": _F_REFUSAL,
    "schwarz": (
        "the Schwarz kernel has the J recurrence but no option surface: it "
        "is one thread per shell pair, one batch, by decision, and a "
        "Schwarz lever is a follow-up nobody has declared"
    ),
    "sx": f"the cross-overlap kernel {_ONE_THREAD_PER_RECORD}",
    "metric": (
        "the metric (P|Q) has the J recurrence but no option surface: it is "
        "one batch, by decision, and a metric lever is a follow-up nobody "
        "has declared"
    ),
    "eri3": (
        "the three-center (mn|P) has the J recurrence but no option surface: "
        "it is one batch, by decision, and a three-center lever is a "
        "follow-up nobody has declared"
    ),
    "pair_bound": (
        "the record bound kernel has no kernel-body lever surface: it is one "
        "thread per record over a closed form, two roots and a Horner fold, "
        "with no E fragment, no [p|q] recurrence region and no batch for a "
        "lever to act on"
    ),
    "record_bound": (
        "the dressed record bound kernel has no kernel-body lever surface: it "
        "is one thread per record over an E fragment and a closed form, with "
        "no [p|q] recurrence region and no batch for a lever to act on"
    ),
    "dipole": f"the dipole kernel {_ONE_THREAD_PER_RECORD}",
    "quadrupole": f"the quadrupole kernel {_ONE_THREAD_PER_RECORD}",
    "octopole": f"the octopole kernel {_ONE_THREAD_PER_RECORD}",
    **{slot: (
        "the exchange derivative matrix (hessian.kernel_kx) has no option "
        "surface: gk's rolled form with a matrix scatter, one batch, and a "
        "lever on it is a follow-up nobody has declared"
    ) for slot in ("kx1", "kxc", "jx")},
    "eri": (
        "the full ERI kernel has the J recurrence but no option surface: it "
        "is one thread per shell-pair quartet, one batch, by decision, and a "
        "full-ERI lever is a follow-up nobody has declared"
    ),
    "eri_dense": (
        "the dense ERI kernel has the J recurrence but no option surface: "
        "it is one thread per ordered shell quartet, one batch, by decision, "
        "and a dense-ERI lever is a follow-up nobody has declared"
    ),
    # #817: declared, refused on every engine by `spec` until each kernel
    # issue (#818..#826) lands, so nothing yet keys on these slots
    **{slot: (
        "the spin-orbit kernels are declared, not built (#817): no option "
        "surface exists yet, and a lever on one is a follow-up of its "
        "kernel issue"
    ) for slot in ("soj", "sok", "soeri3")},
    "soj.hgp": (
        "the HGP spin-orbit Coulomb kernel (gradient.kernel_hsoj, #822) has "
        "no option surface: kernel_hj's nest, one unit per ordered class, "
        "one batch, and a lever on it is a follow-up nobody has declared"
    ),
    "j.hgp": (
        "no kernel-body lever is admitted on an HGP Target.J unless its "
        "entry says so: the MMD J levers act on the [p|q] tower and the F "
        "levers on the fused digestion, and an HGP J kernel runs neither"
    ),
    "k.hgp": (
        "no kernel-body lever is admitted on an HGP Target.K unless its "
        "entry says so: the MMD K levers act on the [p|q] tower and the E "
        "fragments, and the F levers on the fused digestion; an HGP K kernel "
        "runs neither"
    ),
    **{f"{slot}.hgp": (
        f"the HGP {what} kernel (one_electron.kernel_hgp) has no option "
        "surface: one thread per contracted shell pair, a VRR per primitive "
        "pair and an HRR on contracted values, one batch, and a lever on it "
        "is a follow-up nobody has declared"
    ) for slot, what in (("s", "S"), ("t", "T"), ("v", "V"),
                         ("dipole", "dipole"), ("quadrupole", "quadrupole"),
                         ("octopole", "octopole"))},
    "metric.hgp": (
        "the HGP metric (P|Q) has no option surface: it is the VRR of "
        "(lP 0|lQ 0) with exponent-0 partners, one batch, and an HGP metric "
        "lever is a follow-up nobody has declared"
    ),
    "eri3.hgp": (
        "the HGP three-center (mn|P) has no option surface: it is the VRR "
        "and bra HRR of (la lb|lP 0) with an exponent-0 partner, one batch, "
        "and an HGP three-center lever is a follow-up nobody has declared"
    ),
    "soeri3.hgp": (
        "the HGP three-center spin-orbit tensor (gradient.kernel_hsoeri3, "
        "#821) has no option surface: the four shifted classes of one VRR "
        "and their bra HRRs, one batch, and a lever on it is a follow-up "
        "nobody has declared"
    ),
    "metric.rys": (
        "the Rys metric (P|Q) (eri.density_fit.kernel_rmetric) has no "
        "option surface: kernel_hgp's metric skeleton with the Rys rule and "
        "2D VRR per record pair, one batch, and a lever on it is a follow-up "
        "nobody has declared"
    ),
    "f.rys": (
        "the fused F on Rys quadrature (eri.fock.kernel_frys) has no option "
        "surface yet: the F levers act on the HGP VRR, its boundary and the "
        "seams around them, and which of them carries over to a Rys VRR is "
        "a follow-up nobody has declared"
    ),
    **{f"{slot}.rys": (
        f"the Rys {what} kernel (one_electron.kernel_rys) has no option "
        "surface: kernel_hgp's skeleton with the Rys factorisation per "
        "primitive pair, one batch, and a lever on it is a follow-up nobody "
        "has declared"
    ) for slot, what in (("s", "S"), ("t", "T"), ("v", "V"),
                         ("dipole", "dipole"),
                         ("quadrupole", "quadrupole"),
                         ("octopole", "octopole"))},
    "soj.rys": (
        "the Rys spin-orbit Coulomb kernel (gradient.kernel_rsoj, #825) has "
        "no option surface: kernel_hj's nest with the gradients on the 2D "
        "integrals, one unit per ordered class, one batch, and a lever on it "
        "is a follow-up nobody has declared"
    ),
    "eri3.rys": (
        "the Rys three-center (mn|P) (eri.density_fit.kernel_reri3) has no "
        "option surface: kernel_hgp's (mn|P) skeleton with the Rys rule and "
        "2D VRR per record pair, one batch, and a lever on it is a follow-up "
        "nobody has declared"
    ),
    "soeri3.rys": (
        "the Rys spin-orbit three-center W_k(mn|P) "
        "(gradient.kernel_rsoeri3, #824) has no option surface: one thread "
        "per cell, the two gradients on the 2D integrals, one batch, and a "
        "lever on it is a follow-up nobody has declared"
    ),
    "sok.rys": (
        "the Rys spin-orbit exchange matrix K_k (gradient.kernel_rsok, #826) "
        "has no option surface: one warp per bra record, the two gradients "
        "on the 2D integrals, one batch, and a lever on it is a follow-up "
        "nobody has declared"
    ),
    "sok.hgp": (
        "the HGP spin-orbit exchange kernel (gradient.kernel_hsok, #823) has "
        "no option surface: kernel_hk's nest, one unit per K class in its "
        "own order, one batch, and a lever on it is a follow-up nobody has "
        "declared"
    ),
    "j.rys": (
        "no kernel-body lever is admitted on a Rys Target.J unless its entry "
        "says so: the MMD J levers act on the [p|q] tower and the F levers "
        "on the fused digestion, and the split J on Rys quadrature "
        "(eri.hjk.kernel_rj) runs neither; only HGP J's class mode carries "
        "over"
    ),
    "k.rys": (
        "no kernel-body lever is admitted on a Rys Target.K unless its entry "
        "says so: the MMD K levers act on kernel_k's [p|q] tower and its "
        "seams, and the split K on Rys quadrature (eri.hjk.kernel_rk) runs "
        "neither; only HGP K's class mode carries over"
    ),
})


@dataclass(frozen=True)
class Lever:
    """One kernel-body lever: its name, the issue that builds it, what it
    changes, and its legality on every target.

    `legal` is the set of target slots on which the builder accepts it;
    `refusals` maps EVERY other slot to the reason it is refused -- the table
    is total, checked here, so no target is ever silently unconsidered.
    `Lever.of` fills the refusals from `DEFAULT_REFUSALS`.

    `orders` is the derivative orders the lever means anything at
    (`ORDERS`, every one, by default); `orders_why` says why the others are
    refused (`order_refusal`), given exactly when some are (#693:
    `uncontracted` is a d1 output form).
    """

    name: str
    issue: int
    what: str  # one line: what the lever changes in the built Kernel
    legal: frozenset[str]
    refusals: Mapping[str, str] = field(default_factory=dict)
    orders: frozenset[int] = ORDERS
    orders_why: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name or "+" in self.name:
            raise ValueError(f"lever name {self.name!r} must be a non-empty "
                             "string without '+' (the key's separator)")
        if self.name in OTHER_LAYERS:
            raise ValueError(f"lever name {self.name!r} is owned by the "
                             f"{OTHER_LAYERS[self.name]}")
        if type(self.issue) is not int or self.issue <= 0:
            raise ValueError(f"lever {self.name!r}: issue {self.issue!r}")
        if not isinstance(self.what, str) or not self.what:
            raise ValueError(f"lever {self.name!r} must say what it changes")
        object.__setattr__(self, "legal", frozenset(self.legal))
        object.__setattr__(self, "refusals",
                           MappingProxyType(dict(self.refusals)))
        if not self.legal:
            raise ValueError(f"lever {self.name!r} is legal on no target")
        both = self.legal & set(self.refusals)
        if both:
            raise ValueError(f"lever {self.name!r}: {sorted(both)} both legal "
                             "and refused")
        covered = self.legal | set(self.refusals)
        if covered != set(SLOTS):
            raise ValueError(
                f"lever {self.name!r}: the legality table must cover every "
                f"target exactly; missing {sorted(set(SLOTS) - covered)}"
                f", unknown {sorted(covered - set(SLOTS))}")
        for slot, why in self.refusals.items():
            if not isinstance(why, str) or not why:
                raise ValueError(f"lever {self.name!r}: refusal on {slot!r} "
                                 "states no reason")
        object.__setattr__(self, "orders", frozenset(self.orders))
        if not self.orders or not self.orders <= ORDERS:
            raise ValueError(f"lever {self.name!r}: orders "
                             f"{sorted(self.orders)} are not a non-empty "
                             f"subset of {sorted(ORDERS)}")
        if (self.orders != ORDERS) != bool(self.orders_why):
            raise ValueError(f"lever {self.name!r}: a reason is given for "
                             "the refused derivative orders exactly when "
                             "some are refused")

    @classmethod
    def of(cls, name: str, issue: int, what: str, legal: Iterable[str],
           *, orders: Iterable[int] | None = None,
           orders_why: str | None = None, **why_not: str) -> Lever:
        """A lever legal on `legal`, refused everywhere else with
        `DEFAULT_REFUSALS`' reason unless `why_not[slot]` gives its own;
        at `orders` only (every order by default), `orders_why` the reason
        for the rest."""
        legal = frozenset(legal)
        refusals = {s: why_not.get(s, DEFAULT_REFUSALS[s])
                    for s in SLOTS if s not in legal}
        unknown = set(why_not) - set(refusals)
        if unknown:
            raise ValueError(f"lever {name!r}: a reason given for "
                             f"{sorted(unknown)}, which is legal or no target")
        return cls(name, issue, what, legal, refusals,
                   ORDERS if orders is None else frozenset(orders),
                   orders_why)


# THE VOCABULARY. Empty at #337, by design: each lever issue adds its entry,
# e.g. `"fused": Lever.of("fused", 344, "...", {"j"})`.
VOCABULARY: dict[str, Lever] = {
    "fused": Lever.of(
        "fused", 344,
        "each [r]^(0) is contracted into J_p as the recurrence forms it, one "
        "target live at a time (j_levers/fused.py)",
        {"j"},
        k=("the K kernel's contraction is staged through both E fragments "
           "per bra record, not J_p += (-1)^|q| [p+q]^(0) D_q; fusing it is "
           "a separate lever nobody has declared"),
    ),
    "split": Lever.of(
        "split", 341,
        "one kernel per Cartesian element K[a_i, b_j], each carrying only "
        "that element's accumulator; n_a*n_b kernels per batch tile the "
        "block, each re-running the recurrence (k_levers/split.py)",
        {"k"},
        j=("the per-element split tiles K's K[a, b] accumulator block; a "
           "[p|q] kernel's output is J_p, one Hermite row per bra record, "
           "with no Cartesian element block to tile"),
        f=("the fused F kernel maps one thread per contracted quartet and "
           "digests into G; it has no K[a, b] warp accumulator to tile "
           "(and Target.F's lever surface is #340's)"),
    ),
    "coalesced": Lever.of(
        "coalesced", 345,
        "the K[a,b] block reduced in place in each lane's Ksh column, then "
        "stored lane-parallel (lane t writes K[bra, t + k*warp]) instead of "
        "by lane 0 one store at a time; no extra shared memory, no warp "
        "sync (k_levers/coalesced.py)",
        {"k"},
        j=("the coalesced write-back moves K's K[a, b] block store; a [p|q] "
           "kernel's lane-0 J_p write is J's own and nobody has declared a "
           "J instance"),
        f=("the fused F kernel maps one thread per contracted quartet and "
           "flushes G atomically; it has no warp-reduced K[a, b] block to "
           "store (and Target.F's lever surface is #340's)"),
    ),
    "shuffle": Lever.of(
        "shuffle", 349,
        "for a K[a,b] block no wider than the warp, the reduced values kept "
        "in registers and the owner lane of element o selecting Kab[o], then "
        "stored lane-parallel; no in-place Ksh stores, no extra shared "
        "memory; a wider block falls back to coalesced's write-back "
        "(k_levers/shuffle.py)",
        {"k"},
        j=("the register write-back moves K's K[a, b] block store; a [p|q] "
           "kernel's lane-0 J_p write is J's own and nobody has declared a "
           "J instance"),
        f=("the fused F kernel maps one thread per contracted quartet and "
           "flushes G atomically; it has no warp-reduced K[a, b] block to "
           "store (and Target.F's lever surface is #340's)"),
    ),
    "mixed": Lever.of(
        "mixed", 346,
        "the [p|q] recurrence, its [0]^(m) and the Boys argument in FP32; "
        "the parameters, D_q, the J_p accumulator, the reduction and the "
        "write stay FP64 (j_levers/mixed.py)",
        {"j"},
        k=("the K instance of the precision lever is #347's, two arms under "
           "names of their own: `kmixed` (FP32 recurrence) and `kmixed-de` "
           "(plus D/E operand narrowing)"),
    ),
    # #347: the K precision lever, TWO arms of one axis (the issue builds and
    # measures both points; a spec carrying both is refused by the module).
    # Names of their own, not `mixed`: that entry's `what` is J's text and is
    # in every J `mixed` unit's provenance Note.
    "kmixed": Lever.of(
        "kmixed", 347,
        "the compute-only arm: the K kernel's [p|q] recurrence, its [0]^(m) "
        "and the Boys argument in FP32; E^ac, E^bd, D_cd, the parameters, "
        "the I column, the K accumulator, the reduction and the write stay "
        "FP64 (k_levers/mixed.py)",
        {"k"},
        j="the J instance of the precision lever is `mixed` (#346)",
        f="the F instance of the precision lever is #355's",
    ),
    "kmixed-de": Lever.of(
        "kmixed-de", 347,
        "the fully narrowed arm: kmixed, plus the D and E operands -- XPA XPC "
        "XQB XQD and Dcd as const float* packed by the host, E^ac and E^bd "
        "formed in FP32; every accumulation stays FP64 (k_levers/mixed.py)",
        {"k"},
        j=("the D/E operand narrowing is K's: a [p|q] kernel reads no E "
           "block and its D_q is pre-contracted; J's precision lever is "
           "`mixed` (#346)"),
        f="the F instance of the precision lever is #355's",
    ),
    "interleave": Lever.of(
        "interleave", 343,
        "per (b,d) row, one Hermite index's I_p is formed in a register, "
        "contracted into each (a,c) row's running V and discarded, instead "
        "of the whole I column staged in shared memory "
        "(k_levers/interleave.py)",
        {"k"},
        j=("interleaving I_p reorders K's two-sided staged contraction "
           "(I[p] over E^bd, then V over E^ac); a [p|q] kernel contracts "
           "one side, J_p += (-1)^|q| [p+q]^(0) D_q, and stages no I column "
           "to interleave"),
        f=("the fused F kernel contracts HGP's contracted ERIs after the "
           "HRR, with no Hermite I[p] column to interleave (and Target.F's "
           "lever surface is #340's)"),
    ),
    "block-fab": Lever.of(
        "block-fab", 351,
        "the bra block's f_ab partial sums reduced across the block (warp "
        "shuffle, lane 0 into __shared__, a barrier, a column sum) and "
        "flushed with one AtomicAdd per element per block instead of one "
        "per thread (f_levers/block_fab.py)",
        {"f"},
        j=("the [p|q] kernel writes J_p by one lane-0 store or atomic per "
           "bra record already (a WarpReduce per p); it has no per-thread "
           "bra buffer flushed by every thread"),
        k=("the K kernel reduces its K[a, b] accumulator across its one "
           "warp already (WarpReduce, then lane 0); it has no per-thread "
           "bra buffer flushed by every thread of a block"),
    ),
    "stage-eac": Lever.of(
        "stage-eac", 342,
        "the bra record's E^ac block, block-uniform under one warp per bra "
        "record, staged once per block in __shared__ instead of per lane; "
        "the arithmetic unchanged (k_levers/stage_eac.py)",
        {"k"},
        j=("the [p|q] kernel contracts D_q on the ket and has no bra E^ac "
           "block to stage; J's E transforms are the DQ and JAB kernels'"),
        f=("the fused F kernel is the HGP engine: it has no E transform, so "
           "no E^ac block to stage (and Target.F's lever surface is #340's)"),
    ),
    "batched-vrr": Lever.of(
        "batched-vrr", 350,
        "the boundary accumulators staged in a thread-private local array, "
        "the VRR cut into schedule-contiguous groups along hgp.vrr's order "
        "and the primitive nest run once per group (recompute for "
        "registers); the group count a declared rule of the class "
        "(f_levers/batched_vrr.py)",
        {"f"},
        j=("the [p|q] kernel contracts each [r]^(0) into J_p inside its "
           "recurrence and carries no HGP boundary across a primitive nest; "
           "it has no contracted-value HRR for a staged boundary to feed"),
        k=("the K kernel is MMD: its [p|q] targets are contracted through "
           "the E fragments per bra record, with no HGP VRR boundary held "
           "across a primitive nest to stage or group"),
    ),
    "ket-break": Lever.of(
        "ket-break", 352,
        "the fused F kernel's ket loop ends at the first ket whose separable "
        "bound Gb (G_cd Mb) is under tau -- kets sorted descending by G_cd, "
        "Mb = M_ab[bra] dominating every ket's six-block dmax -- before the "
        "six-block skip, which stays (f_levers/ket_break.py)",
        {"f"},
        j=("the [p|q] kernel already breaks: its kets arrive sorted by "
           "I_q max|D_q| and its screen is that product (kernel.py)"),
        k=("the K kernel already breaks: its kets arrive sorted by I_bd "
           "alone with a global max|D| (kernel_k.py, NO_DENSITY_KEY)"),
    ),
    "struct-reads": Lever.of(
        "struct-reads", 353,
        "every packed pair-record read (bra_prim, ab_sh, ket_prim, AB, CD, "
        "the shell indices and AO offsets) through a struct view of its row "
        "instead of a positional index into the flat array; the layout and "
        "the arithmetic unchanged (f_levers/struct_reads.py)",
        {"f"},
        j=("the views are the fused F kernel's packed pair stream "
           "(kernel_f.pack's 8-field primitive-pair row), read through the F "
           "seams' field hook; the [p|q] kernel's per-field record arrays "
           "(P[n,3], zeta, Ip; Q, eta, Iq, D_q) pass through no such hook, "
           "and typing them would be a J lever of its own"),
        k=("the views are the fused F kernel's packed pair stream "
           "(kernel_f.pack's 8-field primitive-pair row), read through the F "
           "seams' field hook; the K kernel's per-field record arrays (P, "
           "XPA, XPC, Q, XQB, XQD, ...) pass through no such hook in "
           "k_levers.seams, and typing them would be a K lever of its own"),
    ),
    # #356: a composition, legal on F only WITH batched-vrr in the same spec
    # (eri/fock/levers/sliced_hrr.py refuses it alone, with its reason).
    "sliced-hrr": Lever.of(
        "sliced-hrr", 356,
        "the HRR run once per bra pair (a, b) on #350's staged boundary, each "
        "slice's ERIs digested before the next slice, so one slice's "
        "interior is live at a time; requires batched-vrr, whose group count "
        "it re-cuts at the sliced floor (f_levers/sliced_hrr.py)",
        {"f"},
        j=("the [p|q] kernel has no HGP HRR on contracted values: its J_p is "
           "contracted inside the recurrence, with no bra-pair HRR to slice"),
        k=("the K kernel is MMD: it has no HGP HRR on contracted values to "
           "slice, its bra transform is the E fragment per bra record"),
    ),
    # #355: the F precision lever. A name of its own, not `mixed`: that
    # entry's `what` is J's text and is in every J `mixed` unit's provenance.
    "fmixed": Lever.of(
        "fmixed", 355,
        "the fused F kernel's VRR, contracted boundary accumulators and HRR "
        "in FP32, Boys evaluated in fp64 on TO_F64(T) and narrowed; the "
        "screen, the density reads, the six Fock buffers, the parameters "
        "and the atomics stay FP64 (f_levers/mixed.py)",
        {"f"},
        j="the J instance of the precision lever is `mixed` (#346)",
        k=("the K instance of the precision lever is #347's: `kmixed` and "
           "`kmixed-de`"),
    ),
    # #357: a composition on batched-vrr, like #356's sliced-hrr
    # (eri/fock/levers/subdag_vrr.py refuses it alone, with its reason).
    "subdag-vrr": Lever.of(
        "subdag-vrr", 357,
        "each of #350's VRR groups emitted in a live-minimising list "
        "schedule of its own closure (in-closure consumer counts), kept "
        "where it lowers the group's peak live; the same statements in "
        "another topological order; requires batched-vrr, whose groups it "
        "leaves as cut (f_levers/subdag_vrr.py)",
        {"f"},
        j=("the [p|q] kernel's recurrence is MMD's (r, m) DAG, scheduled by "
           "plan/schedule.py, with no HGP VRR groups to schedule per group"),
        k=("the K kernel is MMD: its [p|q] recurrence is the plan layer's "
           "DAG, with no HGP VRR groups to schedule per group"),
    ),
    # #360: a composition, legal on F only WITH sliced-hrr (and so
    # batched-vrr) in the same spec (eri/fock/levers/slim_fock.py refuses it alone).
    "slim-fock": Lever.of(
        "slim-fock", 360,
        "each sliced-HRR slice (a, b) keeps a reduced Fock-buffer set -- the "
        "a rows of f_ac / f_ad and the b rows of f_bc / f_bd, zeroed and "
        "AtomicAdd-flushed per slice -- and f_cd is streamed by one "
        "AtomicAdd per ERI; f_ab is unchanged; requires sliced-hrr "
        "(f_levers/slim_fock.py)",
        {"f"},
        j=("the [p|q] kernel's output is J_p, one Hermite row per bra "
           "record; it has no six-block Fock digestion whose buffers a "
           "per-bra-element split could reduce"),
        k=("the K kernel accumulates one K[a, b] block per bra record in a "
           "warp; it has no six-block Fock digestion, and no sliced HRR, "
           "whose per-slice buffer set could be reduced"),
    ),
    # #361: a composition, legal on F only WITH slim-fock (and so sliced-hrr
    # and batched-vrr) in the same spec (eri/fock/levers/sub_slice.py refuses it).
    "sub-slice": Lever.of(
        "sub-slice", 361,
        "each sliced-HRR slice's HRR cut into n_sub ordered sub-slices -- "
        "contiguous runs of its ERIs, each its own HRR sub-DAG, tapped and "
        "digested into #360's reduced buffers before the next -- so fewer of "
        "the slice's values are live at once; atomic traffic unchanged; "
        "requires slim-fock (f_levers/sub_slice.py)",
        {"f"},
        j=("the [p|q] kernel has no HGP HRR on contracted values, so no "
           "sliced-HRR slice whose interior could be cut"),
        k=("the K kernel is MMD: it has no sliced HGP HRR and no reduced "
           "Fock-buffer set whose slice interior could be cut"),
    ),
    "scatter": Lever.of(
        "scatter", 358,
        "no atomics in the fused F kernel: block-fab's reduced f_ab and each "
        "quartet's five ket-dependent blocks stored to a per-launch slot "
        "buffer W sized by the launch (n_bra x n_ket), then the "
        "class-agnostic f_scatter kernel sums W into F, one thread per "
        "element, in a fixed order, so F is deterministic "
        "(f_levers/scatter.py, kernel_f_scatter.py)",
        {"f"},
        j=("the [p|q] kernel's J_p write is one lane-0 store per bra record "
           "at one batch (atomics only for a split class, passes.atomize); "
           "it has no per-thread F buffers for a slot buffer to replace"),
        k=("the K kernel's write-back is K's own seam (#345's coalesced "
           "store); it has no fused six-block digestion into F to scatter"),
    ),
    # #359: a composition on #356, legal on F only WITH sliced-hrr (and so
    # batched-vrr) in the same spec; the name sorts after sliced-hrr so
    # hooks_for applies it on the slices (eri/fock/levers/sliced_site_digest.py).
    "sliced-site-digest": Lever.of(
        "sliced-site-digest", 359,
        "each ERI of a sliced-HRR slice tapped and digested into the Fock "
        "buffers at its production site instead of after the slice's whole "
        "HRR, in the same order, so it dies there; requires sliced-hrr "
        "(f_levers/sliced_site_digest.py)",
        {"f"},
        j=("the [p|q] kernel has no HGP HRR on contracted values and no "
           "six-block predigest: its J_p is contracted inside the "
           "recurrence, with no slice digest to interleave"),
        k=("the K kernel is MMD: it has no HGP HRR slices and no six-block "
           "predigest, its K contraction is staged through the E fragments"),
    ),
    # #354: the ETR on the classes its declared rule (the cost model, gated
    # on accuracy) picks; eri/fock/levers/etr.py.
    "etr": Lever.of(
        "etr", 354,
        "on the classes the declared rule picks (the cost model, gated on "
        "a recorded accuracy check against the sweep), the fused F "
        "kernel's boundary is formed by eq 25 to |e| = L and the "
        "electron-transfer relation at m = 0 instead of the ket cascade "
        "(eq 26); the other classes keep the literal VRR "
        "(f_levers/etr.py)",
        {"f"},
        j=("the ETR is an HGP recurrence ([e0|f0] from the bra by "
           "translational invariance); the [p|q] kernel's MMD recurrence "
           "builds Hermite [r]^(0) from PQ alone, with no bra/ket "
           "Cartesian split to transfer across"),
        k=("the ETR is an HGP recurrence ([e0|f0] from the bra by "
           "translational invariance); the K kernel's MMD recurrence builds "
           "Hermite [r]^(0) from PQ alone, with no bra/ket Cartesian split "
           "to transfer across"),
    ),
    # #401: the HGP split J/K's class mode (milestone 14). The literal is the
    # CANONICAL class mode (one kernel per canonical class, its permutations
    # mapped onto it); `ordered` is one kernel per ORDERED class. Declared
    # here with its legality; its builder behaviour lands in the HGP J/K
    # kernel issues.
    "ordered": Lever.of(
        "ordered", 401,
        "one HGP kernel per ORDERED class (la, lb | lc, ld) instead of one "
        "per canonical class with its permutations mapped onto it (the "
        "literal class mode); the recurrence unchanged",
        {"j.hgp", "k.hgp", "j.rys", "k.rys"},
        j=("an MMD [p|q] kernel is keyed by its Hermite split (lp, lq), not "
           "by an HGP class's shell order, so it has no canonical/ordered "
           "class mode to choose between"),
        k=("an MMD K kernel is keyed by its Hermite pairs (la + lc, lb + "
           "ld), not by an HGP class's shell order, so it has no "
           "canonical/ordered class mode to choose between"),
        f=("the fused F kernel digests each canonical quartet into all of "
           "its 8-fold orbit (degeneracy weights derived from |orbit|); an "
           "ordered mode would undo the digestion its weights are derived "
           "for (and Target.F's lever surface is #340's)"),
    ),
    # #693: the DF metric's first derivative as a MATRIX, not a contraction.
    # An output form rather than a departure from a paper: the d1 metric
    # kernel (`gradient.kernel_gmetric`) contracts every d(P|Q)/dR into
    # `G[atom, 3]`, and the DF Hessian needs the derivative integrals
    # themselves. Its builder is `gradient.kernel_ipmetric`; ERI3's twin,
    # the three-center (nabla m n|P) in aux blocks, is #692's
    # `gradient.kernel_xeri3`. #687 widened it to the one-electron S, T and
    # V, whose CPHF right-hand side needs S^x and h^x as matrices: their ip1
    # form, the derivative on the centre of the first index,
    # `hessian.kernel_ip1e`.
    "uncontracted": Lever.of(
        "uncontracted", 693,
        "the derivative integrals themselves, in place of their contraction "
        "into G[atom, k]: M1[k, P, Q] = d(P|Q)/dA_k with A the centre of P, "
        "an n_aux x n_aux matrix per axis (gradient/kernel_ipmetric.py); "
        "X[k, m, n, P] = (nabla_k m n|P) over one aux block, libcint's "
        "int3c2e_ip1 (gradient/kernel_xeri3.py, #692); X1[k, m, n] = "
        "dX_mn/dA_k with A the centre of m for S, T and V, libcint's "
        "int1e_ip* negated (hessian/kernel_ip1e.py, #687)",
        {"metric", "eri3", "s", "t", "v"},
        orders=(1,),
        orders_why=("the uncontracted form is the first derivative's: at "
                    "d0 the metric, three-center and one-electron kernels "
                    "already write the integrals, and a d2 form is a "
                    "follow-up nobody has declared"),
        **{"eri3.hgp": ("the uncontracted three-center derivative is built "
                        "on the MMD engine only (gradient.kernel_xeri3); an "
                        "HGP twin is a follow-up nobody has declared"),
           "eri3.rys": ("the uncontracted three-center derivative is built "
                        "on the MMD engine only (gradient.kernel_xeri3); the "
                        "Rys (mn|P) has no gradient at all"),
           "metric.hgp": ("the uncontracted metric derivative is built on "
                          "the MMD engine only (gradient.kernel_ipmetric); "
                          "an HGP twin is a follow-up nobody has declared"),
           "metric.rys": ("the uncontracted metric derivative is built on "
                          "the MMD engine only (gradient.kernel_ipmetric); "
                          "the Rys metric has no gradient at all"),
           **{f"{t}.{e}": (f"the uncontracted {t.upper()} derivative is "
                           "built on the MMD engine only "
                           "(hessian.kernel_ip1e); an off-native twin is a "
                           "follow-up nobody has declared")
              for t in "stv" for e in ("hgp", "rys")}},
    ),
    # #687: V's OPERATOR term as a matrix, which no first-index derivative
    # holds -- d/dC_k of the operator at nucleus C moved with it, one launch
    # per nucleus (`hessian.kernel_ip1e`'s `iprv_`). Like `uncontracted`, an
    # output form, not a departure from a paper; it stands alone (a V key
    # with `rinv` is the operator term, with `uncontracted` the ip1 form).
    "rinv": Lever.of(
        "rinv", 687,
        "V's per-nucleus operator term as a matrix, XC[k, m, n] = "
        "dV^C_mn/dC_k for the one nucleus C = nuc a kernel argument, "
        "-Z_C (iprinv + iprinv^T) with libcint's rinv origin at C, in "
        "place of its contraction into G[C, k] (hessian/kernel_ip1e.py)",
        {"v"},
        orders=(1,),
        orders_why=("the operator term is the first derivative's: at d0 "
                    "there is none, and its second derivative is the d2 "
                    "kernel's own (hessian.kernel_h1e)"),
        **{"v.hgp": ("V's operator term as a matrix is built on the MMD "
                     "engine only (hessian.kernel_ip1e); an HGP twin is a "
                     "follow-up nobody has declared"),
           "v.rys": ("V's operator term as a matrix is built on the MMD "
                     "engine only (hessian.kernel_ip1e); a Rys twin is a "
                     "follow-up nobody has declared"),
           "s": "S has no operator: its derivative is the basis functions' "
                "alone (the uncontracted form)",
           "t": "T's operator commutes with a translation: its derivative "
                "is the basis functions' alone (the uncontracted form)"},
    ),
}


def is_kernel_lever(name: str) -> bool:
    """True when `name` is a kernel-body lever (in `VOCABULARY`)."""
    return name in VOCABULARY


def refusal(target: str, name: str) -> str | None:
    """Why `name` may not be pulled on `target`, or None when it may -- or
    when `name` is not a kernel-body lever at all (another layer's to judge).
    """
    lever = VOCABULARY.get(name)
    if lever is None or target in lever.legal:
        return None
    return lever.refusals[target]


def order_refusal(name: str, order: int) -> str | None:
    """Why `name` may not be pulled at derivative order `order`, or None
    when it may -- or when `name` is not a kernel-body lever at all."""
    lever = VOCABULARY.get(name)
    if lever is None or order in lever.orders:
        return None
    return lever.orders_why


def split(levers: Iterable[str]) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """`(kernel_body, rest)`, each in the given (sorted) order: what the
    builder keeps, and what it hands to the layers around it."""
    levers = tuple(levers)
    return (tuple(lv for lv in levers if is_kernel_lever(lv)),
            tuple(lv for lv in levers if not is_kernel_lever(lv)))


def provenance(name: str) -> str:
    """The `Note` a builder records for a kernel-body lever it was handed."""
    lever = VOCABULARY[name]
    return f"lever {lever.name} (#{lever.issue}): {lever.what}"
