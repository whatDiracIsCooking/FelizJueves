"""The import graph of src/felizjueves, as an exact, asserted allow-list.

Three of the kernel milestone's load-bearing rules are import-direction facts:
nothing that emits text may import `reference/` (#20), the interpreter must not
know what McMurchie-Davidson is (#23), and nothing in a built `Kernel` may be
CUDA- or HIP-specific (#25). This file is where they stop being prose.

TWO LAYERS, BOTH LITERAL.

- `RULE_OF` gives every module a rule, and `RULES` says, per rule, what it may
  import and what it must NOT import, each prohibition with its reason. A rule
  whose reason is not recorded gets relaxed by the next person who hits it.
- `EDGES` is the exact set of internal imports each module makes today. It is
  checked against the tree in BOTH directions: an import not listed fails, and
  a listed edge that no longer occurs fails too (a stale entry is drift with a
  green test over it). Every listed edge must also satisfy its module's rule.

So a new module FAILS until it is given a rule and its edges -- that per-PR
edit is the mechanism, not a cost. Do not make the rules coarse to avoid churn:
"anything may import `ir`" passes forever and detects nothing.

WHAT THIS CANNOT SEE. It reads the source with `ast`, so it sees every
`import` statement wherever it is written -- module level, inside a function,
under `if TYPE_CHECKING:` -- but not a RUNTIME reach: `importlib`, an
`__import__` call, or (by design) a callable injected by the caller. An
engine or an oracle passed in as an argument is invisible here, and that
inversion of control is the shape to prefer: `interp.py` takes its Boys
evaluator as `boys=` and the pins pass `reference.boys.boys`, so the
interpreter itself never reaches `reference/`. Nor is this a design review:
it can tell you the layering is what was declared, never that it is right.

Names are relative to `felizjueves`; `__init__` is the root package.
"""

from __future__ import annotations

import ast
import functools
import json
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / "src" / "felizjueves"
PKG = "felizjueves"


@dataclass(frozen=True)
class Rule:
    why: str
    may: frozenset[str]  # prefixes: "plan" admits "plan" and "plan.*";
    #                      "=ir" admits `ir` alone (see `_under`)
    must_not: dict[str, str] = field(default_factory=dict)  # prefix -> reason


def _rule(why: str, may: tuple[str, ...], **must_not: str) -> Rule:
    return Rule(why, frozenset(may), dict(must_not))


_REF = "reference"
_GROUND_TRUTH = ("an import from reference/ makes it share ancestry with the "
                 "ground truth it is checked against, and the pin compares a "
                 "thing to itself (#20)")
# #508: the one-electron host references, which lived under `ao/` (so every
# `ao` prefix below reached them) until they moved into `one_electron/`.
_ONE_E_HOST = ("one_electron.one_electron", "one_electron.overlap",
               "one_electron.kinetic", "one_electron.potential",
               "one_electron.multipole")  # #520: born in one_electron/
# #509: the DF host references and adapters, which lived under `ao/` too
# until they moved into `eri/density_fit/`.
_DF_HOST = ("eri.density_fit.metric", "eri.density_fit.metric_drive",
            "eri.density_fit.eri3", "eri.density_fit.eri3_drive")
# #510: the shared ERI host modules, which lived under `ao/` the same way
# until they moved into `eri/`.
_ERI_HOST = ("eri.eri", "eri.hgp_drive", "eri.schwarz")
# #513: the fused Fock build's host sweep, `eri/fock/fock.py`, which moved into
# `eri/fock/` with the rest of the fused build.
_FOCK_HOST = ("eri.fock.fock",)
# Every module that left the `ao` prefix: a rule or a transitive check that
# says `ao` names these too, so its reach is unchanged.
# #512: `eri.k_exchange.k` (the host K) left `ao/` for `eri/k_exchange/` as well.
_K_HOST = ("eri.k_exchange.k",)
# #511: the J chain's host modules (`eri/j_coulomb/j.py`, `eri/j_coulomb/drive.py`,
# `eri/j_coulomb/staged.py`)
# left `ao/` for `eri/j_coulomb/` with the rest of the chain.
_J_HOST = ("eri.j_coulomb.j", "eri.j_coulomb.drive", "eri.j_coulomb.staged")
_LEFT_AO = (*_ONE_E_HOST, *_DF_HOST, *_ERI_HOST, *_FOCK_HOST, *_K_HOST,
            *_J_HOST)

RULES: dict[str, Rule] = {
    "root": _rule("the package marker; nothing to compose", ()),
    "spec": _rule("the frozen key every subsystem joins on; it depends on "
                  "nothing but the lever vocabulary (a leaf, #337), so that "
                  "everything may depend on it", ("levers",)),
    "levers": _rule(
        "levers.py (#337): the kernel-body lever vocabulary and its "
        "per-target legality table, as data. A leaf, so that `spec` can "
        "refuse an illegal (target, lever) at construction; targets are "
        "named by their key slot, never by importing `spec`",
        (),
        spec="`spec` imports this module to validate; the reverse is a cycle",
        plan="the plan layer's levers are its own; this vocabulary is the "
             "builders'",
        **{"ir.lower":
            "lowering's levers are its own (`lower.LEVERS`)"}),
    "literature": _rule(
        "published tables and the rules that score against them; self-contained "
        "so that a score cannot be bent by the code it scores",
        ("literature",),
        plan="the plan is what literature/ scores; scoring must not import the "
             "candidate"),
    "plan": _rule(
        "host-side planning, [JEngine, v2, sec. 6] steps 1-3; it reads the key "
        "and the published tables, and knows nothing of IR or devices",
        ("spec", "plan", "literature"),
        **{"=ir": "the plan counts; it emits no instructions"},
        **{"performance.dispatch":
            "nothing measured may reach the plan's cost model: a "
                 "dispatch choice is admitted by the plan, never imported "
                 "by it (#145)"},
        reference=_GROUND_TRUTH),
    "reference": _rule(
        "numeric ground truth (#20) with independent ancestry: it may use only "
        "its own primitives (pq -> boys)",
        ("reference",),
        spec="ground truth takes plain numbers, not the generation key",
        plan="the reference must not share the MILD/DAG/sieve path it checks",
        **{"=ir": "the reference is not built from the IR it checks"},
        **{"mmd.recurrence":
            "the reference is the recurrence run directly, not the "
                   "builder's version of it"}),
    "device": _rule(
        "the hardware vocabulary, `Arch` and `MeasuredKey` (#37): data, keyed "
        "on `Spec`",
        ("spec",),
        **{"=ir": "an arch is data about a card, not about a kernel"},
        emit="backends read `Arch`; `Arch` does not know the backends",
        reference=_GROUND_TRUTH),
    "gate": _rule(
        "the card gate (#109): wait for a quiet card before a measurement, "
        "and refuse the phase when it is not. Stdlib only, so that a driver, "
        "the probes and the tests can all reach it",
        (),
        literature="a gate decides whether a measurement is taken; it must "
                   "not know what the measurement will be scored against"),
    "probe": _rule(
        "ceilings.py (#109): the roofline ceiling probes and their record, "
        "behind the gate. It writes what `device` reads",
        ("performance.device", "performance.gate"),
        literature="the published tables must never see a ceiling a re-probe "
                   "rewrites (#109's hazard)",
        plan="the plan counts; a card's measured ceiling must not reach it",
        reference=_GROUND_TRUTH),
    "ir": _rule(
        "the instruction set: types only (#22). May reach `spec` and the device "
        "vocabulary; today it needs neither",
        ("spec", "performance.device"),
        plan="types only -- the IR does not know how a plan is made (#22)",
        reference=_GROUND_TRUTH),
    "interp": _rule(
        "an instruction-set machine for ir.py and nothing more (#23); Boys is "
        "injected (`boys=`), not imported",
        ("=ir",),
        reference="same ancestry as its own pin: the interpreter would be "
                  "checked against the module it was built on (#23)",
        plan="it executes instructions; it does not know the recurrence (#23)",
        **{"mmd.recurrence":
            "recurrence.py is McMurchie-Davidson; interp.py must not "
                   "know what that is (#23)"},
        **{"mmd.kernel":
            "the builder is what the interpreter checks"},
        emit="interpreting is not emitting; neither may lean on the other"),
    "lower": _rule(
        "IR -> IR rewrites: lower.py (register recycling, #24) and passes.py "
        "(the levers, first `atomize`, #48)",
        ("=ir",),
        reference=_GROUND_TRUTH,
        emit="lowering is backend-neutral; a backend consumes its output",
        plan="lowering rewrites instructions, not plans"),
    "builder": _rule(
        "plan -> IR: recurrence.py (the McMurchie-Davidson recurrence as IR, "
        "#23) and kernel.py (the [p|q] contract, Alg. 1, #25). They read the "
        "plan and the key and produce a vendor-neutral `Kernel`; a split "
        "class's kernels are built then `passes.atomize`d (#49), so a "
        "builder may apply a pass. It reads the kernel-body levers through "
        "the key (`Spec.kernel_body_levers`, #337), never `levers` directly",
        ("spec", "plan", "=ir", "mmd.recurrence", "ir.passes"),
        levers="the builder reads the lever vocabulary through `spec`, its "
               "one key (#337); the vendor-neutral import set is pinned",
        emit="nothing in the produced `Kernel` may be CUDA- or HIP-specific "
             "(#25)",
        **{"performance.device":
            "the `Kernel` is arch-neutral; the arch enters at emission"},
        **{"ir.interp":
            "the builder is checked by the interpreter, never built on it"},
        reference=_GROUND_TRUTH),
    "fragment": _rule(
        "e_fragment.py (#152): device-code `Fragment`s for the AO side's "
        "quantities, first the McMurchie-Davidson `E`. It builds IR (`ir`) "
        "and reads the Hermite order from the plan's targets, which "
        "`ao.hermite` restates and a test pins equal",
        ("=ir", "plan.targets"),
        ao="`ao.hermite` is the reference the fragment is interpreted "
           "against, and `ao.shell` the layout it is pinned to: importing "
           "either shares ancestry with its witness (#20); the Cartesian "
           "order is restated and a test asserts the two equal",
        **{"mmd.hermite":
            "as `ao`: the host `E` is the reference the fragment is "
            "interpreted against (#20); it moved beside the fragment (#505), "
            "not into its reach"},
        **{"ir.interp":
            "the fragment is checked by the interpreter, never built on "
               "it; and the interpreter must not know what `E` is (#152)"},
        emit="a fragment is vendor-neutral IR; the arch enters at emission",
        **{"performance.device":
            "the IR is arch-neutral"},
        reference=_GROUND_TRUTH),
    "emit": _rule(
        "IR -> text, one backend per vendor sharing emit/_c.py (#26/#27), and "
        "`gpu`, one text for both over FelizJueves's own headers. Reads "
        "a finished `Kernel` and an `Arch`",
        ("=ir", "performance.device", "emit"),
        reference="#20's hazard: a reference an emitter can reach is a "
                  "reference an emitter can be derived from",
        **{"ir.interp":
            "emitting is not interpreting; the golden files and the kernel "
               "tier check the text"},
        plan="a backend spells a `Kernel`; it does not decide one",
        **{"mmd.kernel":
            "a backend takes any `Kernel`; composing builder + backend is "
               "a driver's job, not a backend's"},
        **{"mmd.recurrence":
            "as `kernel`: the backend does not know which kernel it is "
                   "spelling"}),
    "driver": _rule(
        "CLIs that COMPOSE builder + backend and write or measure the result: "
        "`python -m felizjueves.emit` (KERNEL_GEN_CMD, #28) and "
        "`python -m felizjueves.performance.measured` (#28). Their own rule, "
        "so that emit/*'s "
        "stays narrow. A driver also LOWERS what it built when the Spec names "
        "a lowering lever (`measured.cell_kernels`, #55): build -> lower -> emit. "
        "`measured` writes its rows into `measured_store` (#94), and compiles "
        "#113's asymmetric study cells through `asym`, and #205's K cells "
        "through `kernel_k`",
        ("spec", "performance.device", "=ir", "mmd.kernel", "ir.lower",
         "emit", "performance.measured_store", "performance.asym",
         "eri.j_coulomb.kernel_dq", "eri.j_coulomb.kernel_jab",
         "eri.k_exchange.kernel_k"),
        reference="a driver emits text: #20's hazard applies to it as much as "
                  "to a backend",
        **{"ir.interp":
            "a driver ships kernels; it does not check them -- the tests do"},
        plan="a driver goes through the builder, so the kernel it writes is "
             "the kernel the tests built"),
    "analysis": _rule(
        "model against measurement: kernelrank.py ranks lower.KernelCost "
        "against the Measured rows (#54), batchreport.py derives a "
        "recommended n_batches from their wall-clock alone (#56; its EDGES "
        "hold it off `lower`), and ridge.py scores #114's declared "
        "ridge-crossing rule off the counter rows (its EDGES hold it to the "
        "store and the card), and crossread.py reads those three against "
        "each other (#115; the one analysis that may import its siblings, "
        "and only the three it cross-reads). It reads both sides and feeds "
        "neither",
        ("spec", "performance.device", "mmd.kernel", "ir.lower",
         "performance.measured_store", "performance.kernelrank",
         "performance.batchreport", "performance.ridge"),
        **{"performance.measured":
            "an analysis reads the STORE (`measured_store`), never the "
                 "driver that compiles into it: a ranking must not need a "
                 "toolchain to be recomputed (#94)"},
        plan="a model-vs-measurement result must never reach the "
             "calibrated instrument the literature floors are measured with",
        literature="nothing in KernelCost may feed a literature floor "
                   "(lower.py); the limits it records are read by tests",
        reference=_GROUND_TRUTH),
    "plan_analysis": _rule(
        "planrank.py (#165): the plan layer's counts against the measured "
        "rows -- PlanCost of the literal, no-sieve and tuned plans of a cell "
        "against its spills and its same-session wall-clock. Not `analysis`: "
        "it must read `plan` (the counts are the plan's), which `analysis` "
        "may not. It reads both sides and feeds neither: nothing may import "
        "it (`plan` and `literature` admit no such edge), and a plan chosen "
        "on its reading is #166's hand-recorded decision, not a loop the "
        "code closes. `gate` only for GPU_BUSY_MAX, the clean-phase bound",
        ("spec", "performance.device", "performance.gate", "plan",
         "performance.measured_store", "performance.kernelrank"),
        literature="the reading may not feed a literature floor: a floor "
                   "moved by what a card did with a kernel is no longer the "
                   "paper's number (#165's hazard)",
        **{"performance.measured":
            "an analysis reads the STORE, never the driver that "
                 "compiles into it: the reading must be recomputable "
                 "without a toolchain (#94)"},
        **{"performance.dispatch":
            "the reading is not a choice; dispatch chooses from the "
                 "clock alone, and nothing here may become its input"},
        **{"eri.j_coulomb.launch":
            "the reading is about one class's kernel, not a molecule's "
               "launch plan, and must not reach what the plan launches"},
        reference=_GROUND_TRUTH),
    "dispatch": _rule(
        "dispatch.py (#145): the batch count of a class, chosen from the "
        "measured wall-clock rows by batchreport's rule (best median) and "
        "INJECTED into `launch.launches` as `resolve=`. Not `analysis`: it "
        "feeds the launch plan, by injection. It reads the store and the "
        "card, nothing else",
        ("performance.device", "performance.measured_store", "performance.batchreport"),
        **{"ir.lower":
            "measured rows only, never a model: `lower.KernelCost` is the "
              "model #54's limits record mis-ranking the hardware (#145)"},
        **{"performance.kernelrank":
            "a model-vs-measurement ranking is not a choice: the "
                   "clock arbitrates, never a model or byte proxy (#145)"},
        **{"performance.ridge":
            "a counter/roofline verdict is a byte proxy, not the clock"},
        **{"performance.crossread":
            "the cross-read reports disagreements; it does not choose"},
        plan="nothing measured may reach the plan's cost model; the plan "
             "admits the chosen count in `launch`, not here",
        **{"eri.j_coulomb.launch":
            "the resolver is injected into the launch plan; it does not "
               "need the plan, and importing it would invite the reverse"},
        **{"performance.measured":
            "the resolver reads the STORE, never the driver: a choice "
                 "must not need a toolchain (#94)"},
        literature="a dispatch choice is not scored against the published "
                   "tables, and nothing measured may feed a floor",
        reference=_GROUND_TRUTH),
    "study": _rule(
        "asym.py (#113): the asymmetric split, a STUDY that builds a batch "
        "list the generator refuses (plan + the builder's `_pq_kernel` + "
        "`passes.atomize`) and judges its rows against the literal ones read "
        "from the store. Not `builder`: it reads the store; not `analysis`: "
        "it plans",
        ("spec", "performance.device", "=ir", "plan", "mmd.kernel",
         "ir.passes", "performance.measured_store"),
        literature="the study's verdict is recorded by hand in claims.json / "
                   "limits.json and read by tests; nothing measured may feed "
                   "a literature floor",
        **{"performance.measured":
            "the study reads the STORE; the driver compiles its cells, "
                 "never the reverse (#94)"},
        emit="the study builds kernels; spelling them is the driver's job",
        **{"ir.interp":
            "the kernel tier checks the study's kernels, not the "
               "interpreter"},
        reference=_GROUND_TRUTH),
    "store": _rule(
        "measured_store.py (#94): the `Measured` record, its file and read "
        "path, the declared SUBGRID and the verdicts read off the rows. It "
        "names cells (`kernel.pq_spec`) and lowering levers (`lower.LEVERS`) "
        "but knows no toolchain, so the fast tier and the analyses read it "
        "without one (`TOOLCHAIN_STDLIB` below holds the runtime half)",
        ("spec", "performance.device", "mmd.kernel", "ir.lower"),
        **{"performance.measured":
            "the driver writes into the store, never the reverse: a store "
                 "that imports its driver drags a toolchain into every reader "
                 "(#94)"},
        emit="the store records what a compiler said about text; spelling the "
             "text is the driver's job (#94)",
        **{"=ir": "a row is keyed on a Spec, not on instructions"},
        **{"ir.interp":
            "a measurement is not an interpretation"},
        **{"performance.dispatch":
            "the resolver reads the store; a store that imports it "
                 "is a cycle, and a choice would shape its own evidence "
                 "(#145)"},
        plan="a stored measurement must never reach the instrument the "
             "literature floors are measured with",
        literature="nothing measured may feed a literature floor",
        reference=_GROUND_TRUTH),
    "ao": _rule(
        "the AO layer (#80, #81, #83, #85, #86): shells, the basis and the "
        "one normalisation convention, the pure Hermite coefficients `E`, the "
        "dressed pair data with its Schwarz bound (whose `[r]^(0)` evaluator "
        "is injected as `one_centre=`, never imported), the ERI block and the "
        "Coulomb matrix (whose `[p|q]` evaluator is injected as `pq=`) -- "
        "input data a "
        "kernel is eventually run on, in plain tuples and floats",
        ("ao", "mmd.hermite"),
        spec="a shell is input data, not a generation key: no `Spec` field "
             "and no `key()` (#80)",
        plan="the AO side restates the Cartesian order rather than importing "
             "it; a test asserts the two agree, so neither drifts silently",
        **{"=ir": "the AO layer describes basis functions, not instructions"},
        emit="the definition of the input must not be shaped by how a kernel "
             "is spelled",
        reference="the reference is checked against what the AO layer feeds "
                  "it; sharing ancestry would compare a thing to itself "
                  "(#20)"),
    "adapter": _rule(
        "ao/drive.py (#87): runs the GENERATED kernel in the interpreter as "
        "ao.j's `jp=` seam -- builder + interp + ao, producing numbers. Not "
        "a `driver`: that rule ships kernel text and must not interpret or "
        "plan, and this module does both (it asks the plan which n_batches "
        "a class admits, #64). Not `ao`: the AO layer may not know IR. "
        "Also ao/staged.py (#143): the same, over a LAUNCH PLAN -- it reads "
        "`launch`'s `ClassLaunch`es, and `passes.atomize`s a one-batch "
        "kernel because one `J_p` per bra class has a writer per ket class. "
        "And ao/drive.py's chain (#155): `Target.DQ` -> `[p|q]` -> "
        "`Target.JAB` composed over that staging, so the adapter reaches "
        "`ao.staged` and builds its own `launch` plan from the DQ kernel's "
        "read-back `Dmax`",
        ("spec", "mmd.kernel", "=ir", "ir.interp", "plan", "ao", "mmd.hermite",
         "eri.j_coulomb.launch", "eri.launch_common", "ir.passes",
         "eri.j_coulomb.kernel_dq", "eri.j_coulomb.kernel_jab"),
        reference="the kernel's numbers are compared against reference/; "
                  "Boys arrives by injection (`boys=`), so the adapter "
                  "shares no ancestry with its witness (#20)",
        emit="it produces numbers, not text: a backend's spelling is the "
             "kernel tier's to check, not this adapter's"),
    "launch": _rule(
        "launch.py (#138): the whole-molecule launch plan as a VALUE -- which "
        "class kernels run over which bra and ket index records, in which "
        "order. It reads the key, asks the plan which batch counts a class "
        "admits, builds the class's kernels, and takes its records from the "
        "AO layer (milestone 6 (a)); the bound arrives injected (`bound=`). "
        "`ir` for the `Kernel` type it carries; the records, the sort, the "
        "bound check and the batch admission it shares with its siblings "
        "from `launch_common` (#504)",
        ("spec", "plan", "mmd.kernel", "=ir", "ao", "mmd.hermite", "eri.launch_common"),
        reference=_GROUND_TRUTH + "; the bound is injected (`bound=`), as "
                  "ao/pairs.py takes its `one_centre=`",
        **{"ir.interp":
            "the plan is data: nothing is launched or interpreted here"},
        **{"eri.j_coulomb.drive": "the adapter runs kernels; the staged driver beside "
                       "it imports this plan (#143), so the plan importing "
                       "the adapter is a cycle and drags the interpreter in "
                       "-- `class_spec` is restated, and a test pins the "
                       "two equal",
           "eri.j_coulomb.staged": "the staged driver (#143) runs this plan; the plan "
                        "importing it is the same cycle as `ao.drive`"},
        emit="the plan is data: no text is emitted (#138's acceptance)",
        **{"performance.measured":
            "a batch count is the plan's admission or an injected "
                 "resolver's (#145), never a toolchain's"},
        **{"performance.dispatch":
            "the resolver is injected (`resolve=`, #145), never "
                 "imported: the plan stays data and the policy "
                 "replaceable"},
        **{"performance.measured_store":
            "nothing measured may reach the plan by import: a "
                       "dispatch policy arrives injected (#145)"},
        literature="a launch plan is not scored against the published "
                   "tables; nothing here may feed a floor"),
    "k_launch": _rule(
        "launch_k.py (#204): the K launch plan as a VALUE, BESIDE `launch` "
        "-- which K class kernels run over which ordered bra and ket index "
        "records, in which order -- and its walk in Python. It imports "
        "from `launch_common` (#504; `launch` before it) the part the two "
        "plans share (`PairRec`, the stable "
        "sort, the bound check, the batch admission) and from `ao` its "
        "records and the host's staged contraction; the bound, the ket "
        "sort key and the K kernel builder arrive injected (`bound=`, "
        "`key=`, `build=`)",
        ("spec", "=ir", "ao", "mmd.hermite", "eri.j_coulomb.launch",
         "eri.launch_common"),
        reference=_GROUND_TRUTH + "; the bound and `pq` are injected",
        **{"ir.interp":
            "the plan is data and the walk is ao.k's arithmetic; "
               "nothing is interpreted here"},
        **{"mmd.kernel":
            "J's builder is `launch`'s business, and the K builder "
               "(`kernel_k`, #198) arrives injected as `build=`: this plan "
               "names a class's `Spec`, it does not build it"},
        plan="the batch admission is `launch_common.batches_for`'s, "
             "shared, not "
             "restated: a second path to the plan could disagree with J's",
        emit="the plan is data: no text is emitted",
        **{"eri.j_coulomb.drive": "the adapter runs kernels; a plan importing it drags "
                       "the interpreter in",
           "eri.j_coulomb.staged": "the staged J driver reads `launch`'s plans; this "
                        "plan importing it is the same cycle as `launch`'s"},
        **{"performance.measured":
            "no toolchain reaches a plan"},
        **{"performance.dispatch":
            "no K dispatch resolver exists (milestone 10's scope); "
                 "when one does it is injected, never imported (#145)"},
        **{"performance.measured_store":
            "nothing measured may reach the plan by import"},
        literature="a launch plan is not scored against the published "
                   "tables; nothing here may feed a floor"),
    "jab_builder": _rule(
        "kernel_jab.py (#154): the bra-transform-and-scatter kernel, "
        "`Target.JAB` -- key -> IR, with the `E` block fragment inlined "
        "(`e_fragment`) and the Hermite order from the plan's targets",
        ("spec", "=ir", "mmd.e_fragment", "plan.targets"),
        ao="`ao.j.jab_from_host` is the witness the kernel is interpreted "
           "against; importing the AO layer shares ancestry with it (#20)",
        **{"ir.interp":
            "the builder is checked by the interpreter, never built on it"},
        emit="nothing in the produced `Kernel` may be CUDA- or HIP-specific",
        **{"performance.device":
            "the `Kernel` is arch-neutral; the arch enters at emission"},
        reference=_GROUND_TRUTH),
    "dq_builder": _rule(
        "kernel_dq.py (#153): the ket pre-contraction kernel, `Target.DQ` -- "
        "the key, the `E` block fragment (inlined), the Hermite order from "
        "the plan's targets, and IR. ao/drive.py's `KernelDQ` runs it in "
        "the interpreter as `ao.j`'s `dq=` seam",
        ("spec", "=ir", "mmd.e_fragment", "plan.targets"),
        ao="`ao.j.dq_from_host` is the reference the kernel is interpreted "
           "against, and `ao.pairs.dress` the dressing it must not form: "
           "importing either shares ancestry with its witness (#20); the "
           "weight and the dressing arrive as host scalars",
        **{"ir.interp":
            "the builder is checked by the interpreter, never built on it"},
        emit="a builder produces vendor-neutral IR; the arch enters at "
             "emission (#156)",
        **{"performance.device":
            "the `Kernel` is arch-neutral"},
        reference=_GROUND_TRUTH),
    "count": _rule(
        "kdup.py (#202): the duplicated-work count, J against K, per class "
        "and batch count -- counted from `plan`'s batch partition, its "
        "`PlanCost` and the `E` nonzero pattern, with no card, no compiler "
        "and no built kernel. Not `analysis`: it must read `plan`, which "
        "`analysis` may not; not `plan_analysis`: it reads no measured row. "
        "It reads the plan and feeds nothing: no module imports it "
        "(test/test_k_duplication.py)",
        ("spec", "plan"),
        **{"mmd.kernel":
            "the count is the arithmetic half of a claim settled BEFORE "
               "any K kernel is built (#202): `k_spec` is restated and a "
               "test pins the two equal"},
        **{"=ir": "the count reads no instructions: a builder's output would make "
           "it a measurement of one kernel, not of the plan"},
        **{"mmd.e_fragment":
            "the `E` nonzero pattern is restated from the plan's "
                   "targets; the fragment is a builder"},
        **{"ir.interp":
            "nothing here is run"},
        emit="nothing here is spelled",
        **{"performance.measured":
            "no toolchain: the count is recomputed in the fast tier"},
        **{"performance.measured_store":
            "no measured row may shape the arithmetic half; "
                       "`SUBGRID_LS` is restated and a test pins it"},
        literature="the count scores nothing: the claim is E3's (#207), and "
                   "nothing here may move a floor",
        ao="the AO layer is the K witness's home, not the plan's",
        reference=_GROUND_TRUTH),
    "k_builder": _rule(
        "kernel_k.py (#198): the exchange kernel, `Target.K` -- the staged "
        "contraction as IR: J's plan, schedule and recurrence region "
        "(`plan`, `recurrence`), J's key split and launch mapping "
        "(`kernel`), and two `E` block fragments inlined (`e_fragment`); "
        "a split class's kernels are built then `passes.atomize`d (#203), "
        "as the `builder` rule lets `kernel.py` do",
        ("spec", "plan", "=ir", "mmd.recurrence", "mmd.e_fragment", "mmd.kernel",
         "ir.passes", "eri.k_exchange.levers"),
        ao="`ao.k.k_quartet` is the witness the kernel is interpreted "
           "against, and `ao.pairs.dress` the dressing it must not form: "
           "importing either shares ancestry with its witness (#20); both "
           "dressings arrive as host scalars",
        **{"ir.interp":
            "the builder is checked by the interpreter, never built on it"},
        emit="nothing in the produced `Kernel` may be CUDA- or HIP-specific",
        **{"performance.device":
            "the `Kernel` is arch-neutral; the arch enters at emission"},
        reference=_GROUND_TRUTH),
}

RULE_OF: dict[str, str] = {
    "__init__": "root",
    "performance": "root",  # #507: the package marker of performance/
    "spec": "spec",
    "literature": "literature",
    "literature.claims": "literature",
    "literature.limits": "literature",
    "literature.rules": "literature",
    "literature.scoreboard": "literature",
    "literature.tables": "literature",
    "plan": "plan",
    "plan.__main__": "plan",
    "plan.batching": "plan",
    "plan.cost": "plan",
    "plan.dag": "plan",
    "plan.mild": "plan",
    "plan.optimum": "plan",
    "plan.order_search": "plan",
    "plan.pipeline": "plan",
    "plan.recovery": "plan",
    "plan.schedule": "plan",
    "plan.search": "plan",
    "plan.sieve": "plan",
    "plan.targets": "plan",
    "reference": "reference",
    "reference.boys": "reference",
    "reference.pq": "reference",
    "performance.device": "device",
    "performance.gate": "gate",
    "performance.ceilings": "probe",
    "ir": "ir",
    "ir.interp": "interp",
    "ir.lower": "lower",
    "ir.passes": "lower",
    "mmd.recurrence": "builder",
    "mmd.kernel": "builder",
    "mmd.e_fragment": "fragment",
    "emit": "emit",
    "emit._c": "emit",
    "emit.cuda": "emit",
    "emit.hip": "emit",
    "emit.gpu": "emit",
    "emit.__main__": "driver",
    "performance.measured": "driver",
    "performance.measured_store": "store",
    "performance.asym": "study",
    "performance.kernelrank": "analysis",
    "performance.batchreport": "analysis",
    "performance.ridge": "analysis",
    "performance.dispatch": "dispatch",
    "performance.crossread": "analysis",
    "performance.planrank": "plan_analysis",
    "ao": "ao",
    "ao.shell": "ao",
    "ao.bse": "ao",
    "mmd.hermite": "ao",
    "ao.pairs": "ao",
    "eri.eri": "ao",
    "ao.density": "ao",
    "eri.j_coulomb.j": "ao",
    "eri.k_exchange.k": "ao",
    "eri.j_coulomb.drive": "adapter",
    "eri.j_coulomb.staged": "adapter",
    "eri.j_coulomb.launch": "launch",
    "eri.launch_common": "launch_common",
    "eri.k_exchange.launch_k": "k_launch",
    "eri.j_coulomb.kernel_jab": "jab_builder",
    "eri.j_coulomb.kernel_dq": "dq_builder",
    "eri.k_exchange.kdup": "count",
    "eri.k_exchange.kernel_k": "k_builder",
    "levers": "levers",
}

EDGES: dict[str, frozenset[str]] = {k: frozenset(v) for k, v in {
    "__init__": (),
    "performance": (),
    "spec": ("levers",),
    "literature": (),
    "literature.claims": (),
    "literature.limits": (),
    "literature.rules": ("literature.tables",),
    "literature.scoreboard": ("literature.rules", "literature.tables"),
    "literature.tables": (),
    "plan": (),
    "plan.__main__": ("literature.rules", "literature.scoreboard",
                      "literature.tables", "plan.cost", "plan.pipeline",
                      "plan.recovery", "plan.search", "plan.sieve", "spec"),
    "plan.batching": ("plan.targets", "spec"),
    "plan.cost": ("plan.dag",),
    "plan.dag": ("plan.batching", "plan.mild", "plan.targets", "spec"),
    "plan.mild": ("plan.batching", "plan.targets"),
    "plan.optimum": ("plan.cost", "plan.targets"),
    "plan.order_search": ("plan.cost",),
    # #161: the `tuned` lever builds the searched board's recorded plan, so
    # pipeline reads searched_cuts.json through plan.search's loader and
    # replays it with its searched_plan. The builder (kernel) reaches it
    # only through pipeline.plan: no new edge in the `builder` rule.
    "plan.pipeline": ("plan.cost", "plan.dag", "plan.search", "plan.sieve",
                      "spec"),
    "plan.recovery": ("literature.rules", "literature.tables", "plan.batching",
                      "plan.cost", "plan.dag", "plan.sieve", "plan.targets",
                      "spec"),
    "plan.schedule": ("plan.dag",),
    # #172: plan.order_search is the climb and the frontier the searched
    # board's build step runs; plan.search is its one importer (pinned in
    # test_plan_order_search.py), and plan.targets names the orders' type.
    "plan.search": ("plan.batching", "plan.cost", "plan.dag",
                    "plan.order_search", "plan.recovery", "plan.sieve",
                    "plan.targets"),
    "plan.sieve": ("plan.batching", "plan.dag", "plan.targets", "spec"),
    "plan.targets": (),
    "reference": (),
    "reference.boys": (),
    "reference.pq": ("reference.boys",),
    "performance.device": ("spec",),
    "performance.gate": (),
    "performance.ceilings": ("performance.device", "performance.gate"),
    "ir": (),
    "ir.interp": ("ir",),
    "ir.lower": ("ir",),
    "ir.passes": ("ir",),
    "mmd.recurrence": ("ir", "plan.dag", "plan.pipeline", "plan.schedule",
                   "plan.targets", "spec"),
    "mmd.kernel": ("ir", "ir.passes", "plan.dag", "plan.pipeline", "plan.schedule",
               "plan.targets", "mmd.recurrence", "spec"),
    "mmd.e_fragment": ("ir", "plan.targets"),
    "emit": (),
    "emit._c": ("performance.device", "ir"),
    "emit.cuda": ("performance.device", "emit._c", "ir"),
    "emit.hip": ("performance.device", "emit._c", "ir"),
    "emit.gpu": ("performance.device", "emit._c", "ir"),
    "emit.__main__": ("performance.device", "emit.cuda", "emit.hip",
                      "mmd.kernel", "eri.j_coulomb.kernel_dq",
                      "eri.j_coulomb.kernel_jab", "spec"),
    "performance.measured": ("performance.asym", "performance.device",
                             "emit.cuda", "emit.hip", "ir", "mmd.kernel",
                             "eri.k_exchange.kernel_k", "ir.lower",
                             "performance.measured_store", "spec"),
    "performance.measured_store": ("performance.device", "mmd.kernel",
                                   "ir.lower", "spec"),
    "performance.asym": ("performance.device", "ir", "mmd.kernel",
                         "performance.measured_store", "ir.passes",
                         "plan.batching", "plan.dag", "plan.sieve",
                         "plan.targets", "spec"),
    "performance.kernelrank": ("performance.device", "mmd.kernel",
                               "ir.lower", "performance.measured_store",
                               "spec"),
    "performance.batchreport": ("performance.device", "performance.measured_store"),
    "performance.ridge": ("performance.device", "performance.measured_store"),
    "performance.dispatch": ("performance.batchreport", "performance.device",
                             "performance.measured_store"),
    "performance.crossread": ("performance.batchreport", "performance.device",
                              "performance.kernelrank",
                              "performance.measured_store",
                              "performance.ridge", "spec"),
    # #165: PlanCost (plan.pipeline, plan.cost) against the store's rows;
    # kernelrank for its rank statistic, gate for GPU_BUSY_MAX.
    "performance.planrank": ("performance.device", "performance.gate",
                             "performance.kernelrank",
                             "performance.measured_store", "plan.cost",
                             "plan.pipeline", "spec"),
    "ao": (),
    "ao.shell": (),
    "ao.bse": (),
    "mmd.hermite": (),
    "ao.pairs": ("mmd.hermite", "ao.shell"),
    "eri.eri": ("mmd.hermite", "ao.pairs", "ao.shell"),
    # #503: the density contract, `tau`, `EPair` and the ket records, out of
    # eri.j_coulomb.j so that K, F, Schwarz and the launch plans need not import J.
    "ao.density": ("mmd.hermite", "ao.pairs", "ao.shell"),
    "eri.j_coulomb.j": ("ao.density", "mmd.hermite", "ao.pairs", "ao.shell"),
    # #197: K reuses the density contract and EPair (ao.density since #503),
    # and eri.eri for its third index path (`k_from_eris`).
    "eri.k_exchange.k": ("ao.density", "eri.eri", "mmd.hermite", "ao.shell"),
    "eri.j_coulomb.drive": ("ao.density", "eri.j_coulomb.j", "ao.shell",
                            "eri.j_coulomb.staged", "ir.interp", "ir",
                            "mmd.kernel", "eri.j_coulomb.kernel_dq",
                            "eri.j_coulomb.kernel_jab", "eri.j_coulomb.launch",
                            "eri.launch_common", "plan.pipeline", "spec"),
    "eri.j_coulomb.staged": ("ao.density", "ao.pairs", "ao.shell", "ir.interp",
                             "ir", "mmd.kernel", "eri.j_coulomb.launch",
                             "eri.launch_common", "ir.passes"),
    "eri.j_coulomb.launch": ("ao.density", "eri.j_coulomb.j", "ao.pairs",
                             "ao.shell", "ir", "mmd.kernel",
                             "eri.launch_common", "spec"),
    # #504: what the launch plans share, out of `launch`; it asks the plan
    # which batch counts a class admits.
    "eri.launch_common": ("plan.pipeline", "spec"),
    # #204: the K plan beside J's -- the shared part from `launch` (from
    # `launch_common` since #504), the
    # records and the host's staged contraction from `ao`.
    "eri.k_exchange.launch_k": ("ao.density", "eri.k_exchange.k", "ao.shell",
                                "ir", "eri.launch_common", "spec"),
    "eri.j_coulomb.kernel_jab": ("mmd.e_fragment", "ir", "plan.targets", "spec"),
    "eri.j_coulomb.kernel_dq": ("mmd.e_fragment", "ir", "plan.targets", "spec"),
    # #202: the partition, the plan's cost and the targets; nothing built.
    "eri.k_exchange.kdup": ("plan.batching", "plan.pipeline", "plan.targets",
                            "spec"),
    # #337: the plan reached through `kernel.builder_plan`, which strips the
    # kernel-body levers, so `plan.pipeline` is no longer imported here.
    # #367: the lever seams (`k_levers.seams`, the frozen defaults moved
    # there) and the registry that composes a spec's levers (`k_levers`).
    "eri.k_exchange.kernel_k": ("ir", "eri.k_exchange.levers",
                                "eri.k_exchange.levers.seams", "mmd.kernel",
                                "mmd.recurrence", "spec"),
    "levers": (),
}.items()}

# The rules under which a module writes kernel text, for #20's hazard.
EMITS_TEXT = ("emit", "driver")


# ---------------------------------------------------------------------------
# The walk
# ---------------------------------------------------------------------------


def _name(path: Path) -> str:
    parts = path.relative_to(ROOT).with_suffix("").parts
    if parts == ("__init__",):
        return "__init__"
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _modules() -> dict[str, Path]:
    return {_name(p): p for p in sorted(ROOT.rglob("*.py"))}


def imports_of(source: str, name: str, is_package: bool,
               known: set[str]) -> set[str]:
    """Every felizjueves module `source` imports, at ANY depth of the AST.

    `from felizjueves.emit import cuda` resolves to `emit.cuda` when that is a
    module; otherwise a `from X import name` is an edge to X.
    """
    here = [] if name == "__init__" else name.split(".")
    pkg = here if is_package else here[:-1]
    found: set[str] = set()

    def internal(dotted: str) -> str | None:
        if dotted == PKG:
            return "__init__"
        if dotted.startswith(PKG + "."):
            return dotted[len(PKG) + 1:]
        return None

    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if (m := internal(alias.name)) is not None:
                    found.add(m)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = pkg[:len(pkg) - (node.level - 1)]
                tail = [node.module] if node.module else []
                m = ".".join(base + tail) or "__init__"
            else:
                m = internal(node.module or "")
            if m is None:
                continue
            for alias in node.names:
                sub = alias.name if m == "__init__" else f"{m}.{alias.name}"
                found.add(sub if sub in known else m)
    found.discard(name)
    return found


def _graph() -> dict[str, set[str]]:
    """The import graph of src/felizjueves: parsed once per process (it was
    re-parsed by each of the ~50 tests that read it, a fast-tier minute),
    handed to each caller as a fresh copy so no test sees another's edits."""
    return {n: set(edges) for n, edges in _parsed_graph().items()}


@functools.cache
def _parsed_graph() -> dict[str, frozenset[str]]:
    mods = _modules()
    known = set(mods)
    return {n: frozenset(imports_of(p.read_text(), n, p.name == "__init__.py",
                                    known))
            for n, p in mods.items()}


def _under(module: str, prefix: str) -> bool:
    """`prefix` covers `module` and all below it; `"=ir"` covers `ir` only.

    The exact form (#502) is for a module that becomes a package: once `ir/__init__.py`
    is `ir/`, `may=("ir",)` would also admit `ir.interp` and `ir.lower`, and
    `"=ir"` keeps the old reach. In `must_not`, pass it as `**{"=ir": why}`.
    """
    if prefix.startswith("="):
        return module == prefix[1:]
    return module == prefix or module.startswith(prefix + ".")


# ---------------------------------------------------------------------------
# The tests
# ---------------------------------------------------------------------------


def test_the_walk_sees_function_level_imports() -> None:
    """A late import inside a function is still an import; it must be seen."""
    src = ("def f():\n"
           "    if True:\n"
           "        from felizjueves.reference.boys import boys\n"
           "    import felizjueves.plan.dag\n"
           "    from felizjueves.emit import cuda\n"
           "    from . import ir\n")
    known = {"reference.boys", "plan.dag", "emit", "emit.cuda", "ir"}
    assert imports_of(src, "ir.interp", False, known) == {
        "reference.boys", "plan.dag", "emit.cuda", "ir"}


def test_every_module_has_a_rule() -> None:
    # A new package FAILS until it is given one. This is the whole mechanism.
    mods = set(_modules())
    unruled = sorted(mods - set(RULE_OF))
    assert not unruled, f"modules with no rule in RULE_OF: {unruled}"
    no_edges = sorted(mods - set(EDGES))
    assert not no_edges, f"modules with no EDGES entry: {no_edges}"
    gone = sorted((set(RULE_OF) | set(EDGES)) - mods)
    assert not gone, f"rules for modules that no longer exist: {gone}"
    assert set(RULE_OF.values()) == set(RULES), "a rule nothing uses, or a typo"
    for rule in RULES.values():
        assert rule.why and all(rule.must_not.values()), "every rule needs a reason"


def test_no_import_outside_its_rule() -> None:
    graph = _graph()
    unlisted = {m: sorted(got - EDGES.get(m, frozenset()))
                for m, got in graph.items() if got - EDGES.get(m, frozenset())}
    assert not unlisted, f"imports not on the allow-list: {unlisted}"
    breaches = []
    for m, edges in EDGES.items():
        rule = RULES[RULE_OF[m]]
        for e in sorted(edges):
            banned = [r for p, r in rule.must_not.items() if _under(e, p)]
            if banned:
                breaches.append(f"{m} -> {e}: MUST NOT ({banned[0]})")
            elif not any(_under(e, p) for p in rule.may):
                breaches.append(f"{m} -> {e}: outside rule "
                                f"{RULE_OF[m]!r} (may: {sorted(rule.may)})")
    assert not breaches, "\n".join(breaches)


def test_no_rule_is_stale() -> None:
    # An allow-list entry nothing exercises is removed, not kept "just in case".
    graph = _graph()
    stale = {m: sorted(edges - graph.get(m, set()))
             for m, edges in EDGES.items() if edges - graph.get(m, set())}
    assert not stale, f"allow-listed imports that no longer occur: {stale}"


def test_nothing_that_emits_text_imports_the_reference() -> None:
    # #20's hazard, as a test rather than a sentence. Named after the rule so
    # that a failure reads as the finding it is. TRANSITIVE: an emitter that
    # reaches reference/ through any chain of imports can be derived from it.
    graph = _graph()

    def reach(m: str) -> set[str]:
        seen: set[str] = set()
        todo = [m]
        while todo:
            for e in graph.get(todo.pop(), set()):
                if e not in seen:
                    seen.add(e)
                    todo.append(e)
        return seen

    emitters = sorted(m for m in graph if RULE_OF.get(m) in EMITS_TEXT)
    assert emitters, "no emitters found: the rule names have drifted"
    reached = {m: sorted(e for e in reach(m) if _under(e, _REF))
               for m in emitters}
    reached = {m: r for m, r in reached.items() if r}
    assert not reached, f"text emitters that reach reference/: {reached}"


def test_the_launch_plan_reaches_neither_reference_nor_a_launcher() -> None:
    # #138's acceptance, TRANSITIVELY: the plan's bound is injected, and the
    # plan is data -- no chain of imports from it reaches reference/, the
    # interpreter, a backend, or the adapter that runs kernels.
    # #204: the K plan beside it, the same; and it reaches no K builder --
    # `kernel_k` (#198) arrives injected as `build=`.
    graph = _graph()
    for root, extra in (("eri.j_coulomb.launch", ()),
                        ("eri.launch_common", ("eri.j_coulomb.launch",)),
                        ("eri.k_exchange.launch_k", ("eri.k_exchange.kernel_k",))):
        seen: set[str] = set()
        todo = [root]
        while todo:
            for e in graph.get(todo.pop(), set()):
                if e not in seen:
                    seen.add(e)
                    todo.append(e)
        for banned in (_REF, "ir.interp", "emit", "eri.j_coulomb.drive",
                       "eri.j_coulomb.staged", "performance.dispatch",
                       "performance.measured", "performance.measured_store",
                       *extra):
            hit = sorted(e for e in seen if _under(e, banned))
            assert not hit, f"{root} reaches {hit}"


def test_nothing_measured_reaches_back_through_the_resolver() -> None:
    # #145's hazard, TRANSITIVELY: the resolver reads the store, so neither
    # the store nor the plan (its cost model) nor the launch plan may reach it
    # by any chain of imports -- the policy arrives injected (`resolve=`).
    graph = _graph()

    def reach(m: str) -> set[str]:
        seen: set[str] = set()
        todo = [m]
        while todo:
            for e in graph.get(todo.pop(), set()):
                if e not in seen:
                    seen.add(e)
                    todo.append(e)
        return seen

    for m in sorted(graph):
        if (_under(m, "plan") or m in ("performance.measured_store",
                                       "eri.j_coulomb.launch")) and (
                "performance.dispatch" in reach(m)):
            raise AssertionError(f"{m} reaches dispatch")


# #94: the store half knows no toolchain. The internal edges above keep it off
# the driver and `emit/`; these are the standard-library modules through which
# a module runs a compiler, finds one, or asks the box who it is -- the driver
# imports every one of them, and the store none.
TOOLCHAIN_STDLIB = frozenset({"subprocess", "shutil", "socket", "tempfile",
                              "concurrent", "os", "time"})


def _stdlib_imports(path: Path) -> set[str]:
    found: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            found |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and not node.level and node.module:
            found.add(node.module.split(".")[0])
    return found


def test_the_measured_store_imports_no_toolchain() -> None:
    store = _stdlib_imports(ROOT / "performance" / "measured_store.py")
    assert not store & TOOLCHAIN_STDLIB, (
        f"measured_store imports {sorted(store & TOOLCHAIN_STDLIB)}: running a "
        "compiler is the driver's (felizjueves.performance.measured), not the "
        "store's (#94)")
    # ...and the list names what the driver really uses, so it is not vacuous
    assert TOOLCHAIN_STDLIB <= _stdlib_imports(ROOT / "performance" / "measured.py")


def test_the_dq_builder_reaches_neither_its_witness_nor_a_machine() -> None:
    # #153, TRANSITIVELY: the pre-contraction kernel is built from IR, the
    # `E` fragment and the key alone. No chain of imports reaches the AO
    # layer it is checked against (`eri.j_coulomb.j.dq_from_host`), the interpreter,
    # reference/, a backend or a card.
    graph = _graph()
    seen: set[str] = set()
    todo = ["eri.j_coulomb.kernel_dq"]
    while todo:
        for e in graph.get(todo.pop(), set()):
            if e not in seen:
                seen.add(e)
                todo.append(e)
    for banned in (_REF, "ao", *_LEFT_AO, "ir.interp", "emit", "performance.device"):
        hit = sorted(e for e in seen if _under(e, banned))
        assert not hit, f"kernel_dq reaches {hit}"
    # the adapter is its one runner
    assert "eri.j_coulomb.kernel_dq" in graph["eri.j_coulomb.drive"]


# ---------------------------------------------------------------------------
# #233 (milestone 11): the one-electron assembly and the overlap matrix, both
# under the `ao` rule. `one_electron.one_electron` is the symmetric loop `S`, `T` and
# `V` share, from `ao.shell` alone; `one_electron.overlap` is `S` as the `t = 0` column
# of the block `ao.pairs` already dresses.
# ---------------------------------------------------------------------------

RULE_OF |= {
    "one_electron.one_electron": "ao",
    "one_electron.overlap": "ao",
}
EDGES |= {k: frozenset(v) for k, v in {
    "one_electron.one_electron": ("ao.shell",),
    "one_electron.overlap": ("one_electron.one_electron", "ao.pairs", "ao.shell"),
}.items()}


# ---------------------------------------------------------------------------
# #235 (milestone 11): the nuclear attraction `V`, under the `ao` rule. It is
# the point-charge limit of the J engine's `[p|q]` over the dressed block of
# `ao.pairs`; its `[r]^(0)` evaluator arrives injected (`ao.pairs.OneCentre`),
# so it reaches no `reference/`.
# ---------------------------------------------------------------------------

RULE_OF |= {
    "one_electron.potential": "ao",
}
EDGES |= {k: frozenset(v) for k, v in {
    "one_electron.potential": ("mmd.hermite", "one_electron.one_electron",
                               "ao.pairs", "ao.shell"),
}.items()}


# ---------------------------------------------------------------------------
# #234 (milestone 11): the kinetic matrix, under the `ao` rule. `one_electron.kinetic`
# is `T` by the fixed +/-2 ket shift on `mmd.hermite`'s axis tables, dressed
# by `ao.pairs.dress` and assembled by `one_electron.one_electron`.
# ---------------------------------------------------------------------------

RULE_OF |= {
    "one_electron.kinetic": "ao",
}
EDGES |= {k: frozenset(v) for k, v in {
    "one_electron.kinetic": ("mmd.hermite", "one_electron.one_electron",
                             "ao.pairs", "ao.shell"),
}.items()}


# ---------------------------------------------------------------------------
# #520 (milestone 19): the multipole (dipole) host reference, under the `ao`
# rule, `T`'s shape: `mmd.hermite`'s axis tables and the Hermite moments
# about `C`, over `ao.pairs.primitive_pairs`' records, assembled by
# `one_electron.one_electron`. It is the witness the dipole kernel (#521) is
# held to, so it joins `_ONE_E_HOST` and every builder rule bans it.
# ---------------------------------------------------------------------------

RULE_OF |= {
    "one_electron.multipole": "ao",
}
EDGES |= {k: frozenset(v) for k, v in {
    "one_electron.multipole": ("mmd.hermite", "one_electron.one_electron",
                               "ao.pairs", "ao.shell"),
}.items()}


# ---------------------------------------------------------------------------
# #237 (milestone 11): the overlap kernel, `Target.S`. A builder like
# `kernel_jab`: the key, IR and the `E` fragment's `t = 0` column, inlined.
# It is checked against `one_electron.overlap.overlap_block` in the interpreter, so
# neither may be its ancestor, nor `reference/`.
# ---------------------------------------------------------------------------

RULES |= {
    "s_builder": _rule(
        "kernel_s.py (#237): the overlap kernel, `Target.S` -- key -> IR, "
        "with the `E` fragment's `t = 0` column inlined (`e_fragment`) and "
        "`kernel_jab`'s scatter rule restated, not imported",
        ("spec", "=ir", "mmd.e_fragment"),
        ao="`ao.overlap.overlap_block` is the witness the kernel is "
           "interpreted against, and `ao.pairs.dress` the prefactor it must "
           "not form: importing either shares ancestry with it (#20)",
        **{"ir.interp":
            "the builder is checked by the interpreter, never built on it"},
        emit="nothing in the produced `Kernel` may be CUDA- or HIP-specific",
        **{"performance.device":
            "the `Kernel` is arch-neutral; the arch enters at emission"},
        reference=_GROUND_TRUTH),
}
RULE_OF |= {
    "one_electron.kernel_s": "s_builder",
}
EDGES |= {k: frozenset(v) for k, v in {
    "one_electron.kernel_s": ("mmd.e_fragment", "ir", "spec"),
}.items()}


# ---------------------------------------------------------------------------
# The record bound kernel, `Target.PAIR_BOUND`: each record's `Ip` / `Iq` in
# its closed form at PQ = 0. A builder like `kernel_s`: the key, IR and the
# Hermite order. It is checked against `ao.pairs.pair_bound` through
# `reference.pq` in the interpreter, so neither may be its ancestor.
# ---------------------------------------------------------------------------

RULES |= {
    "pair_bound_builder": _rule(
        "kernel_pair_bound.py: the record bound kernel, `Target.PAIR_BOUND` "
        "-- key -> IR, the closed form of `ao.pairs.pair_bound` at PQ = 0, "
        "its coefficients folded from the Hermite order (`plan.targets`)",
        ("spec", "=ir", "plan.targets"),
        ao="`ao.pairs.pair_bound` is the witness the kernel is interpreted "
           "against: importing it shares ancestry with it (#20)",
        **{"ir.interp":
            "the builder is checked by the interpreter, never built on it"},
        emit="nothing in the produced `Kernel` may be CUDA- or HIP-specific",
        **{"performance.device":
            "the `Kernel` is arch-neutral; the arch enters at emission"},
        reference=_GROUND_TRUTH),
}
RULE_OF |= {
    "eri.kernel_pair_bound": "pair_bound_builder",
}
EDGES |= {k: frozenset(v) for k, v in {
    "eri.kernel_pair_bound": ("ir", "plan.targets", "spec"),
}.items()}


def test_the_pair_bound_builder_reaches_neither_its_witness_nor_a_machine(
        ) -> None:
    # TRANSITIVELY: no chain of imports from `kernel_pair_bound` reaches the
    # AO layer that holds its witness, reference/, the interpreter, a backend
    # or a card.
    graph = _graph()
    seen: set[str] = set()
    todo = ["eri.kernel_pair_bound"]
    while todo:
        for e in graph.get(todo.pop(), set()):
            if e not in seen:
                seen.add(e)
                todo.append(e)
    assert "plan.targets" in seen
    for banned in (_REF, "ao", *_LEFT_AO, "ir.interp", "emit", "performance.device"):
        hit = sorted(e for e in seen if _under(e, banned))
        assert not hit, f"kernel_pair_bound reaches {hit}"


# ---------------------------------------------------------------------------
# #499: K's dressed record bound kernel, `Target.RECORD_BOUND`: each ordered
# record's `eri.k_exchange.k.record_bounds`. A builder like `kernel_dq`: the key, IR and
# the `E` fragment inlined, with `kernel_pair_bound`'s per-`p` closed form.
# It is checked against `eri.k_exchange.k.record_bounds` through `reference.pq` in the
# interpreter, so neither may be its ancestor.
# ---------------------------------------------------------------------------

RULES |= {
    "record_bound_builder": _rule(
        "kernel_record_bound.py (#499): K's dressed record bound kernel, "
        "`Target.RECORD_BOUND` -- key -> IR, the `E` fragment inlined "
        "(`e_fragment`) and each `I_p` in `kernel_pair_bound`'s closed form",
        ("spec", "=ir", "plan.targets", "mmd.e_fragment", "eri.kernel_pair_bound"),
        ao="`ao.k.record_bounds` is the witness the kernel is interpreted "
           "against, and `ao.pairs.dress` the prefactor it must not form: "
           "importing either shares ancestry with it (#20)",
        **{"ir.interp":
            "the builder is checked by the interpreter, never built on it"},
        emit="nothing in the produced `Kernel` may be CUDA- or HIP-specific",
        **{"performance.device":
            "the `Kernel` is arch-neutral; the arch enters at emission"},
        reference=_GROUND_TRUTH),
}
RULE_OF |= {
    "eri.k_exchange.kernel_record_bound": "record_bound_builder",
}
EDGES |= {k: frozenset(v) for k, v in {
    "eri.k_exchange.kernel_record_bound": ("mmd.e_fragment", "ir",
                                           "eri.kernel_pair_bound",
                                           "plan.targets", "spec"),
}.items()}


def test_the_record_bound_builder_reaches_neither_its_witness_nor_a_machine(
        ) -> None:
    # TRANSITIVELY, as for `kernel_pair_bound`, whose closed form it reuses.
    graph = _graph()
    seen: set[str] = set()
    todo = ["eri.k_exchange.kernel_record_bound"]
    while todo:
        for e in graph.get(todo.pop(), set()):
            if e not in seen:
                seen.add(e)
                todo.append(e)
    assert {"mmd.e_fragment", "eri.kernel_pair_bound"} <= seen
    for banned in (_REF, "ao", *_LEFT_AO, "ir.interp", "emit", "performance.device"):
        hit = sorted(e for e in seen if _under(e, banned))
        assert not hit, f"kernel_record_bound reaches {hit}"


def test_the_s_builder_reaches_neither_its_witness_nor_a_machine() -> None:
    # #237, TRANSITIVELY: no chain of imports from `kernel_s` reaches the AO
    # layer it is checked against, the interpreter, reference/, a backend or
    # a card.
    graph = _graph()
    seen: set[str] = set()
    todo = ["one_electron.kernel_s"]
    while todo:
        for e in graph.get(todo.pop(), set()):
            if e not in seen:
                seen.add(e)
                todo.append(e)
    assert "mmd.e_fragment" in seen
    for banned in (_REF, "ao", *_LEFT_AO, "ir.interp", "emit", "performance.device"):
        hit = sorted(e for e in seen if _under(e, banned))
        assert not hit, f"kernel_s reaches {hit}"


# ---------------------------------------------------------------------------
# #238 (milestone 11): the kinetic-energy kernel, `Target.T`. `kernel_s`'s
# shape: the key, IR and the `E` fragment's kinetic bracket (the axis tables
# at `lb + 2` and the fixed ket shift), inlined. It is checked against
# `one_electron.kinetic.kinetic_block` in the interpreter, so neither may be its
# ancestor, nor `reference/`.
# ---------------------------------------------------------------------------

RULES |= {
    "t_builder": _rule(
        "kernel_t.py (#238): the kinetic-energy kernel, `Target.T` -- key -> "
        "IR, with the `E` fragment's kinetic bracket inlined (`e_fragment`) "
        "and `kernel_jab`'s scatter rule restated, not imported",
        ("spec", "=ir", "mmd.e_fragment"),
        ao="`ao.kinetic.kinetic_block` is the witness the kernel is "
           "interpreted against, and `ao.pairs.dress` the prefactor it must "
           "not form: importing either shares ancestry with it (#20)",
        **{"ir.interp":
            "the builder is checked by the interpreter, never built on it"},
        emit="nothing in the produced `Kernel` may be CUDA- or HIP-specific",
        **{"performance.device":
            "the `Kernel` is arch-neutral; the arch enters at emission"},
        reference=_GROUND_TRUTH),
}
RULE_OF |= {
    "one_electron.kernel_t": "t_builder",
}
EDGES |= {k: frozenset(v) for k, v in {
    "one_electron.kernel_t": ("mmd.e_fragment", "ir", "spec"),
}.items()}


def test_the_t_builder_reaches_neither_its_witness_nor_a_machine() -> None:
    # #238, TRANSITIVELY: no chain of imports from `kernel_t` reaches the AO
    # layer it is checked against, the interpreter, reference/, a backend or
    # a card.
    graph = _graph()
    seen: set[str] = set()
    todo = ["one_electron.kernel_t"]
    while todo:
        for e in graph.get(todo.pop(), set()):
            if e not in seen:
                seen.add(e)
                todo.append(e)
    assert "mmd.e_fragment" in seen
    for banned in (_REF, "ao", *_LEFT_AO, "ir.interp", "emit", "performance.device"):
        hit = sorted(e for e in seen if _under(e, banned))
        assert not hit, f"kernel_t reaches {hit}"


# ---------------------------------------------------------------------------
# #239 (milestone 11): the nuclear-attraction kernel, `Target.V` -- the plan
# layer's first non-J consumer. A builder like `kernel_s`, plus the plan
# layer and `recurrence` (the J engine's `[t]^(0)` statements, imported, not
# rewritten). Checked against `one_electron.potential.potential_block` in the
# interpreter, so neither may be its ancestor, nor `reference/`.
# ---------------------------------------------------------------------------

RULES |= {
    "v_builder": _rule(
        "kernel_v.py (#239): the nuclear-attraction kernel, `Target.V` -- "
        "key -> IR, with the plan layer's DAG and schedule (`plan`), the J "
        "engine's prelude and recurrence statements (`recurrence`), the `E` "
        "block fragment inlined (`e_fragment`) and `kernel_jab`'s scatter "
        "rule restated, not imported",
        ("spec", "=ir", "mmd.e_fragment", "plan", "mmd.recurrence"),
        ao="`ao.potential.potential_block` is the witness the kernel is "
           "interpreted against, and `ao.pairs.dress` the prefactor it must "
           "not form: importing either shares ancestry with it (#20)",
        **{"ir.interp":
            "the builder is checked by the interpreter, never built on it"},
        emit="nothing in the produced `Kernel` may be CUDA- or HIP-specific",
        **{"performance.device":
            "the `Kernel` is arch-neutral; the arch enters at emission"},
        reference=_GROUND_TRUTH),
}
RULE_OF |= {
    "one_electron.kernel_v": "v_builder",
}
EDGES |= {k: frozenset(v) for k, v in {
    "one_electron.kernel_v": ("mmd.e_fragment", "ir", "plan.dag",
                              "plan.pipeline", "plan.schedule", "plan.targets",
                              "mmd.recurrence", "spec"),
}.items()}


def test_the_v_builder_reaches_neither_its_witness_nor_a_machine() -> None:
    # #239, TRANSITIVELY: no chain of imports from `kernel_v` reaches the AO
    # layer it is checked against, the interpreter, reference/, a backend or
    # a card -- and it does reach the plan layer, through `recurrence`.
    graph = _graph()
    seen: set[str] = set()
    todo = ["one_electron.kernel_v"]
    while todo:
        for e in graph.get(todo.pop(), set()):
            if e not in seen:
                seen.add(e)
                todo.append(e)
    assert {"mmd.e_fragment", "mmd.recurrence", "plan.pipeline"} <= seen
    for banned in (_REF, "ao", *_LEFT_AO, "ir.interp", "emit", "performance.device"):
        hit = sorted(e for e in seen if _under(e, banned))
        assert not hit, f"kernel_v reaches {hit}"


# ---------------------------------------------------------------------------
# #241 (milestone 11): the one-electron launch, BESIDE `ClassLaunch` in
# `launch.py`. Its records come from the AO layer (`ao.pairs.pair_list` and
# `primitive_pairs`, `ao.density.epair`), and its walker reproduces the host's
# `S`, `T` and `V` from the plan with the host's own axis pieces
# (`mmd.hermite.e_axis`, `one_electron.kinetic.kinetic_axis`), the host's placement
# (`one_electron.one_electron.matrix`) and nucleus check (`one_electron.potential`).
# Still
# under rule "launch": `ao` was already allowed, `one_centre` is injected,
# and no builder of S, T or V is imported -- the plan restates their keys
# (test/test_launch.py pins them equal), it does not build kernels.
# ---------------------------------------------------------------------------

EDGES["eri.j_coulomb.launch"] = EDGES["eri.j_coulomb.launch"] | frozenset(
    ("mmd.hermite", "one_electron.kinetic", "one_electron.one_electron",
     "one_electron.potential"))


def test_the_one_electron_launch_builds_no_one_electron_kernel() -> None:
    # #241's acceptance ("no kernel is launched or interpreted in this
    # module"), TRANSITIVELY: nothing `launch` reaches is an S, T or V
    # builder, the interpreter, or reference/.
    graph = _graph()
    seen: set[str] = set()
    todo = ["eri.j_coulomb.launch"]
    while todo:
        for e in graph.get(todo.pop(), set()):
            if e not in seen:
                seen.add(e)
                todo.append(e)
    assert {"one_electron.one_electron", "one_electron.potential"} <= seen
    for banned in (_REF, "ir.interp", "one_electron.kernel_s",
                   "one_electron.kernel_t", "one_electron.kernel_v"):
        hit = sorted(e for e in seen if _under(e, banned))
        assert not hit, f"launch reaches {hit}"


# ---------------------------------------------------------------------------
# #242 (milestone 11): the generator CLI writes the one-electron ladder
# (`--one-e-l`), so the driver composes the three new builders with the
# backends, as it does `kernel_dq` and `kernel_jab`. Still rule "driver":
# it builds and emits; the builders' own rules keep them off `ao`.
# ---------------------------------------------------------------------------

_ONE_E_BUILDERS = ("one_electron.kernel_s", "one_electron.kernel_t",
                   "one_electron.kernel_v")
RULES["driver"] = Rule(RULES["driver"].why + ", and #242's one-electron "
                       "ladder through `kernel_s`, `kernel_t`, `kernel_v`",
                       RULES["driver"].may | frozenset(_ONE_E_BUILDERS),
                       RULES["driver"].must_not)
EDGES["emit.__main__"] = EDGES["emit.__main__"] | frozenset(_ONE_E_BUILDERS)


# ---------------------------------------------------------------------------
# #273 (milestone 12): engine #2, the HGP recurrence of `[Fock]` §3, as the
# package `hgp/`. The rule is PACKAGE-WIDE: every module under `hgp/` gets
# rule "hgp" here, so a new `hgp.*` module is held to it the moment it exists
# (it still needs its own EDGES entry, the per-PR edit), and the transitive
# test below walks every `hgp.*` module.
# ---------------------------------------------------------------------------

RULES |= {
    "hgp": _rule(
        "hgp/ (#273): engine #2, the Head-Gordon-Pople recurrence of "
        "[Fock] §3 -- the VRR as an (e, f, m) DAG (`hgp.vrr`), and its "
        "siblings. Kept off the MMD engine so that neither is bent into "
        "the other's shape (milestone 12, pin 11)",
        ("hgp", "spec"),
        plan="the plan layer keys on `total_am`, which indexes a [JEngine] "
             "row an HGP class does not have, and its (r, m) DAG is graded "
             "by m -- every edge raises m by one, which its order, sieve and "
             "recycling rest on -- while the HGP VRR has same-m edges (#273): "
             "importing it would bend one engine into the other's shape "
             "(milestone 12, pin 11)",
        reference=_GROUND_TRUTH),
}
RULE_OF |= {m: "hgp" for m in _modules() if _under(m, "hgp")}

# #505: engine #1's modules moved into `mmd/` (kernel, recurrence, e_fragment,
# mmd.hermite), each keeping its own rule above; the package marker itself is
# the one new module, and imports nothing.
RULES |= {
    "mmd_package": _rule(
        "mmd/__init__.py (#505): the McMurchie-Davidson engine's package "
        "marker, a docstring and no code",
        (),
        reference=_GROUND_TRUTH),
}
RULE_OF["mmd"] = "mmd_package"
EDGES["mmd"] = frozenset()

# #514: the split HGP J / K cell moved into `eri/hjk/` (kernel_hj, kernel_hk,
# launch_hjk, walk_hjk), each keeping its own rule below; the two package
# markers are the new modules, and import nothing.
RULES |= {
    "eri_package": _rule(
        "eri/__init__.py (#514): the ERI builds' package marker, a docstring "
        "and no code",
        (),
        reference=_GROUND_TRUTH),
    "eri_hjk_package": _rule(
        "eri/hjk/__init__.py (#514): the split HGP J / K cell's package "
        "marker, a docstring and no code",
        (),
        reference=_GROUND_TRUTH),
}
RULE_OF["eri"] = "eri_package"
EDGES["eri"] = frozenset()
RULE_OF["eri.hjk"] = "eri_hjk_package"
EDGES["eri.hjk"] = frozenset()

# #512: the MMD exchange K moved into `eri/k_exchange/` (eri.k_exchange.k, kernel_k,
# kernel_kblock, kernel_record_bound, launch_k, launch_kblock, kdup and the
# K lever package, now `eri.k_exchange.levers`), each keeping its own rule;
# the package marker is the one new module, and imports nothing.
RULES |= {
    "eri_k_exchange_package": _rule(
        "eri/k_exchange/__init__.py (#512): the MMD exchange K's package "
        "marker, a docstring and no code",
        (),
        reference=_GROUND_TRUTH),
}
RULE_OF["eri.k_exchange"] = "eri_k_exchange_package"
EDGES["eri.k_exchange"] = frozenset()

# #511: the Coulomb J chain moved into `eri/j_coulomb/` (eri.j_coulomb.j,
# eri.j_coulomb.drive,
# eri.j_coulomb.staged, kernel_dq, kernel_jab, launch and the J lever package, now
# `eri.j_coulomb.levers`), each keeping its own rule; the package marker is
# the one new module, and imports nothing.
RULES |= {
    "eri_j_coulomb_package": _rule(
        "eri/j_coulomb/__init__.py (#511): the Coulomb J chain's package "
        "marker, a docstring and no code",
        (),
        reference=_GROUND_TRUTH),
}
RULE_OF["eri.j_coulomb"] = "eri_j_coulomb_package"
EDGES["eri.j_coulomb"] = frozenset()
EDGES |= {k: frozenset(v) for k, v in {
    "hgp": (),
    "hgp.vrr": (),
    "hgp.hrr": ("hgp.vrr",),  # #274: the class check, Cartesians, targets
    "hgp.cost": ("hgp.hrr", "hgp.vrr"),  # #276: FLOPs off both DAGs
}.items()}

# #279: `hgp.recurrence`, the bridge from `hgp/` to `ir/__init__.py` -- the HGP twin
# of the MMD `recurrence` (rule "builder"). It is the one `hgp.*` module that
# may reach the IR, so it gets its own rule; the package-wide prohibitions
# (plan, reference) are restated, and the transitive test below holds it too.
RULES |= {
    "hgp_builder": _rule(
        "hgp/recurrence.py (#279): the HGP VRR (eqs 25-26) and HRR (eq 28) "
        "as IR -- the statements off `hgp.vrr` / `hgp.hrr`'s DAGs, and "
        "standalone recurrence-only `Kernel`s keyed on a `Target.F` `Spec`",
        ("=ir", "spec", "hgp"),
        plan=RULES["hgp"].must_not["plan"],
        reference=_GROUND_TRUTH + "; its pins compare against "
                  "reference/pq.py's fundamental and ao/eri.py",
        emit="the builder is vendor-neutral; a backend spells its output",
        **{"ir.interp":
            "the interpreter is what checks the builder; it must not "
               "know HGP, and the builder must not lean on it (#23)"}),
}
RULE_OF["hgp.recurrence"] = "hgp_builder"
EDGES["hgp.recurrence"] = frozenset(("hgp.hrr", "hgp.vrr", "ir", "spec"))


# #281: `eri.hgp_drive`, the HGP engine's ERI block INTERPRETED -- the
# `eri.j_coulomb.drive` precedent (builder + interp + ao, producing numbers) for engine
# #2. It cannot live under `hgp/` (rule `hgp` admits only `hgp` and `spec`,
# and `hgp_builder` bans `interp`), so it is an adapter of its own: the
# MMD adapter's rule does not admit `hgp`, and widening it would let the
# MMD driver reach the engine it is meant to be independent of.
RULES |= {
    "hgp_adapter": _rule(
        "ao/hgp_drive.py (#281): `hgp.recurrence`'s VRR and HRR kernels run "
        "in the interpreter on contracted shell quartets -- the HGP twin of "
        "`ao.eri.eri_block`, same signature, for the cross-engine pin and "
        "for `ao.fock`'s injected `eri=` slot (#286)",
        ("spec", "=ir", "ir.interp", "hgp", "ao", "mmd.hermite"),
        reference=_GROUND_TRUTH + "; Boys arrives by injection (`boys=`), "
                  "and the pin compares against ao/eri.py and libcint",
        plan=RULES["hgp"].must_not["plan"],
        emit="it produces numbers, not text: a backend's spelling is the "
             "kernel tier's to check",
        **{"mmd.kernel":
            "the MMD builder is the other engine: reaching it would make "
               "the cross-engine pin share ancestry with its witness"},
        **{"eri.eri": "ao/eri.py is the witness this evaluator is pinned "
                     "against; importing it would compare an engine to "
                     "itself",
           "eri.j_coulomb.drive": "the MMD adapter runs the other engine"}),
}
RULE_OF["eri.hgp_drive"] = "hgp_adapter"
EDGES["eri.hgp_drive"] = frozenset(("ao.shell", "hgp.hrr", "hgp.recurrence",
                                    "ir.interp", "ir", "spec"))


def test_no_hgp_module_reaches_the_plan_or_the_reference() -> None:
    # Milestone 12, pin 11, TRANSITIVELY and package-wide: no chain of
    # imports from any module under hgp/ reaches plan/ or reference/.
    graph = _graph()
    roots = [m for m in graph if _under(m, "hgp")]
    assert "hgp.vrr" in roots
    for root in roots:
        assert RULE_OF[root] in ("hgp", "hgp_builder"), root
        seen: set[str] = set()
        todo = [root]
        while todo:
            for e in graph.get(todo.pop(), set()):
                if e not in seen:
                    seen.add(e)
                    todo.append(e)
        for banned in ("plan", _REF):
            hit = sorted(e for e in seen if _under(e, banned))
            assert not hit, f"{root} reaches {hit}"


# ---------------------------------------------------------------------------
# #275 (milestone 12): the two-electron Fock witness, under the `ao` rule.
# `eri.fock.fock` sweeps every ordered quartet with the ERI block function
# INJECTED (`eri=`), so it imports no engine: only the density contract
# (`ao.density` since #503) and `ao.shell`'s basis.
# ---------------------------------------------------------------------------

RULE_OF |= {
    "eri.fock.fock": "ao",
}
EDGES |= {k: frozenset(v) for k, v in {
    "eri.fock.fock": ("ao.density", "ao.shell"),
}.items()}


# ---------------------------------------------------------------------------
# #285 (milestone 12): the fused Fock build's pair stream, `launch_f`, as a
# VALUE beside `launch` and `launch_k`: the contracted pairs, their pruned
# primitive pairs, the degree-uniform batches, eq. 29's magnitudes and the
# pre-launch screen. Its bound is injected (`bound=`), so it reaches no
# reference/; it builds no kernel and evaluates no ERI.
# ---------------------------------------------------------------------------

RULES |= {
    "f_launch": _rule(
        "launch_f.py (#285): the fused Fock build's pair stream as a VALUE "
        "-- contracted pairs, pruned primitive pairs, batches keyed by "
        "class, contraction degree and eq. 29 magnitude, and the batch "
        "pairs launched. Its records come from the AO layer, the shared "
        "bound check and stable sort from `launch_common` (#504), the "
        "`Spec` it names from `spec`; the bound arrives injected "
        "(`bound=`)",
        ("spec", "ao", "mmd.hermite", "eri.launch_common"),
        reference=_GROUND_TRUTH + "; the bound is injected (`bound=`), as "
                  "ao/pairs.py takes its `one_centre=`",
        plan="the plan layer keys on `total_am`, which indexes a [JEngine] "
             "row an F class does not have, and refuses an F spec "
             "(milestone 12, pin 11)",
        emit="the plan is data: no text is emitted",
        **{"performance.dispatch":
            "nothing measured may reach a launch plan by import (#145)"},
        **{"performance.measured":
            "a launch plan is data, never a toolchain's reading"},
        **{"performance.measured_store":
            "nothing measured may reach a launch plan by import "
                       "(#145)"}),
}
RULE_OF |= {
    "eri.fock.launch_f": "f_launch",
}
EDGES |= {k: frozenset(v) for k, v in {
    "eri.fock.launch_f": ("ao.density", "ao.pairs", "ao.shell", "eri.launch_common",
                 "spec"),
}.items()}


def test_the_f_pair_stream_reaches_neither_reference_nor_a_machine() -> None:
    # #285, TRANSITIVELY: no chain of imports from `launch_f` reaches
    # reference/ (its bound is injected), a backend, the measured layer, the
    # dispatch policy, or the adapters that run kernels.
    graph = _graph()
    seen: set[str] = set()
    todo = ["eri.fock.launch_f"]
    while todo:
        for e in graph.get(todo.pop(), set()):
            if e not in seen:
                seen.add(e)
                todo.append(e)
    assert "ao.pairs" in seen
    for banned in (_REF, "ir.interp", "emit", "eri.j_coulomb.drive",
                   "eri.j_coulomb.staged", "performance.dispatch",
                   "performance.measured", "performance.measured_store"):
        hit = sorted(e for e in seen if _under(e, banned))
        assert not hit, f"launch_f reaches {hit}"


# ---------------------------------------------------------------------------
# #282 (milestone 12): the fused Fock kernel, `Target.F`, up to the ERIs --
# a builder beside `kernel_k`: the key, IR, and the HGP statements of
# `hgp.recurrence` over `hgp.vrr` / `hgp.hrr`'s DAGs. It is interpreted
# against a host path built from #279's kernels and against `eri/eri.py`, so
# neither the AO layer nor reference/ may be its ancestor, and it keeps off
# the plan layer as hgp/ does (milestone 12, pin 11).
# ---------------------------------------------------------------------------

RULES |= {
    "f_builder": _rule(
        "kernel_f.py (#282): the fused Fock kernel of [Fock] §3.2 up to the "
        "ERIs -- the K_CD x K_AB nest, the contracted boundary accumulators "
        "and the HRR after the loop, its statements from `hgp.recurrence` "
        "over `hgp.vrr` / `hgp.hrr`'s DAGs, keyed on a `Target.F` `Spec`",
        ("spec", "=ir", "hgp"),
        plan=RULES["hgp"].must_not["plan"],
        ao="`ao/eri.py` is the integrals' witness and `launch_f`'s records "
           "come from the AO layer: the kernel takes packed host scalars "
           "(`kernel_f.pack`), and importing either shares ancestry (#20)",
        **{"ir.interp":
            "the builder is checked by the interpreter, never built on it"},
        emit="nothing in the produced `Kernel` may be CUDA- or HIP-specific",
        **{"performance.device":
            "the `Kernel` is arch-neutral; the arch enters at emission"},
        reference=_GROUND_TRUTH),
}
RULE_OF["eri.fock.kernel_f"] = "f_builder"
EDGES["eri.fock.kernel_f"] = frozenset(
    ("hgp.hrr", "hgp.recurrence", "hgp.vrr", "ir", "spec"))


def test_the_f_builder_reaches_neither_its_witness_nor_a_machine() -> None:
    # #282, TRANSITIVELY: no chain of imports from `kernel_f` reaches the
    # plan layer, the AO layer, reference/, the interpreter, a backend or a
    # card -- nor `launch_f`, whose records it consumes only as packed data.
    graph = _graph()
    seen: set[str] = set()
    todo = ["eri.fock.kernel_f"]
    while todo:
        for e in graph.get(todo.pop(), set()):
            if e not in seen:
                seen.add(e)
                todo.append(e)
    assert "hgp.recurrence" in seen
    for banned in ("plan", _REF, "ao", *_LEFT_AO, "ir.interp", "emit",
                   "performance.device", "eri.fock.launch_f"):
        hit = sorted(e for e in seen if _under(e, banned))
        assert not hit, f"kernel_f reaches {hit}"


# ---------------------------------------------------------------------------
# #286 (milestone 12): `walk_f`, the fused Fock build's pair stream WALKED --
# milestone 6's launch oracle for the fused kernel. It reads `launch_f`'s
# plan by duck type and must not import it (the walker independent of the
# plan builder, m6's discipline); it rebuilds the records from the AO
# layer's shells, builds and packs through `kernel_f`, and runs each launch
# through an INJECTED executor (`run=`), so it reaches no interpreter and
# no reference/. Nor may it reach the witnesses it is checked against.
# ---------------------------------------------------------------------------

RULES |= {
    "f_walk": _rule(
        "walk_f.py (#286): `launch_f`'s plan walked with `kernel_f`'s "
        "kernel -- the plan checked against the basis, the records rebuilt "
        "from the shells, every launch run through an injected executor "
        "(`run=`), `F` closed, and every unique quartet's fate recorded",
        ("spec", "=ir", "ao", "mmd.hermite", "eri.fock.kernel_f"),
        **{"eri.fock.launch_f":
            "the walker is independent of the plan builder (m6's "
                 "discipline, #286): it reads the plan by duck type, never "
                 "a second call into, or a type from, the module that made it"},
        reference=_GROUND_TRUTH + "; the executor (and its Boys) arrives "
                  "injected (`run=`)",
        **{"ir.interp":
            "the kernel runs through the injected `run=`; the walker "
               "evaluates nothing itself"},
        plan=RULES["hgp"].must_not["plan"],
        emit="the walk interprets; no text is emitted",
        **{"performance.device":
            "the walk runs no card"},
        **{"performance.dispatch":
            "nothing measured may reach a launch plan by import (#145)"},
        **{"performance.measured":
            "a walk is not a toolchain's reading"},
        **{"performance.measured_store":
            "nothing measured may reach a walk by import"}),
}
RULE_OF["eri.fock.walk_f"] = "f_walk"
EDGES["eri.fock.walk_f"] = frozenset(("ao.density", "ao.shell", "ir",
                                      "eri.fock.kernel_f", "spec"))


def test_the_f_walker_reaches_neither_its_plan_builder_nor_its_witness() -> None:
    # #286, TRANSITIVELY: no chain of imports from `walk_f` reaches the plan
    # builder, reference/, the interpreter, a backend, the dispatch policy,
    # or the witnesses the walk is held to (`eri.fock.fock`'s sweep, `eri.eri`,
    # `eri.hgp_drive`).
    graph = _graph()
    seen: set[str] = set()
    todo = ["eri.fock.walk_f"]
    while todo:
        for e in graph.get(todo.pop(), set()):
            if e not in seen:
                seen.add(e)
                todo.append(e)
    assert "eri.fock.kernel_f" in seen
    for banned in ("eri.fock.launch_f", "eri.j_coulomb.launch", _REF,
                   "ir.interp", "emit", "performance.device", "performance.dispatch",
                   "performance.measured", "eri.fock.fock", "eri.eri",
                   "eri.hgp_drive", "engine"):
        hit = sorted(e for e in seen if _under(e, banned))
        assert not hit, f"walk_f reaches {hit}"


# ---------------------------------------------------------------------------
# #292 (milestone 12, G1): `engine`, the protocol both ERI engines satisfy,
# extracted last, and the rule that makes it stick: NOTHING ABOVE THE
# ENGINES MAY IMPORT AN ENGINE BY NAME -- this file's preference for injected
# callables (module docstring: `interp`'s `boys=`), made exact for the new
# boundary.
#
# WHAT "AN ENGINE" IS, by module: the entry points `engine` names and the
# recurrence machinery behind them (`ENGINES`). MMD is `plan/`, `recurrence`,
# `kernel` and `eri.eri`; HGP is `hgp/`, `kernel_f` and `eri.hgp_drive`. The
# modules that are one engine's private consumers (`launch`, `kernel_k`,
# `eri.j_coulomb.drive`, `launch_f`, ...) are neither an engine nor above one: their
# own rules above hold them.
#
# WHAT "ABOVE" IS, precisely: (a) every module that imports `engine` -- a
# consumer of the protocol, computed from the tree, so a new one is held the
# moment it appears; and (b) the modules DECLARED engine-neutral here
# (`DECLARED_ABOVE`): today `eri.fock.fock`, the Fock witness whose ERI arrives as
# `eri=` (#275). Such a module may not reach an engine module through any
# chain of imports except through `engine` itself. "By name" therefore
# means: by any import at all, direct or transitive, other than the protocol.
#
# Also tree-wide: no module but `engine` (and the engines' own modules)
# names BOTH engines -- one that does is above them by definition and must
# go through the protocol. Tests are outside `src/` and are witnesses: they
# name both engines on purpose, to compare them.
# ---------------------------------------------------------------------------

ENGINES: dict[str, tuple[str, ...]] = {
    "mmd": ("plan", "mmd.recurrence", "mmd.kernel", "eri.eri"),
    "hgp": ("hgp", "eri.fock.kernel_f", "eri.hgp_drive"),
}
DECLARED_ABOVE = ("eri.fock.fock",)
_ENGINE_WHY = ("the protocol names the engines' ENTRY POINTS (`ao.eri`, "
               "`ao.hgp_drive`, `kernel`, `kernel_f`) and nothing behind "
               "them: reaching {} would make an engine's private machinery "
               "part of the shared surface (#292's push-back-down list)")

RULES |= {
    "engine": _rule(
        "engine.py (#292): the `Engine` protocol -- name, target, eri, "
        "eri_and_scale, kernel -- and its two implementations, `Mmd` over "
        "`ao.eri` + `kernel` and `Hgp` over `ao.hgp_drive` + `kernel_f`. "
        "The one module in src/ that names both engines; each engine's "
        "special function is injected at construction",
        ("spec", "=ir", "ao.shell", "eri.eri", "eri.hgp_drive", "mmd.kernel",
         "eri.fock.kernel_f"),
        reference=_GROUND_TRUTH + "; `pq=` and `boys=` arrive injected, as "
                  "`interp` takes `boys=`",
        plan=_ENGINE_WHY.format("plan/ (MILD, the sieve, the partition, "
                                "the total_am row)"),
        hgp=_ENGINE_WHY.format("hgp/ (the VRR/HRR DAGs)"),
        **{"mmd.recurrence":
            _ENGINE_WHY.format("the MMD recurrence")},
        **{"ir.interp":
            "the protocol evaluates nothing itself; HGP's adapter runs "
               "the interpreter, and the protocol must not lean on it"},
        emit="a `Kernel` is vendor-neutral; spelling it is a driver's job",
        **{"performance.device":
            "the `Kernel` is arch-neutral; the arch enters at emission"}),
}
RULE_OF["engine"] = "engine"
EDGES["engine"] = frozenset(("eri.eri", "eri.hgp_drive", "ao.shell", "ir",
                             "mmd.kernel", "eri.fock.kernel_f", "spec"))


def _engine_of(module: str) -> str | None:
    for name, prefixes in ENGINES.items():
        if any(_under(module, p) for p in prefixes):
            return name
    return None


def _above(graph: dict[str, set[str]]) -> set[str]:
    return ({m for m, es in graph.items() if "engine" in es}
            | set(DECLARED_ABOVE))


def engines_named_from_above(graph: dict[str, set[str]]) -> dict[str, list]:
    """For each module above the engines, the engine modules it reaches by
    any chain of imports that does not pass through `engine`."""
    out = {}
    for root in sorted(_above(graph)):
        seen: set[str] = set()
        todo = [root]
        while todo:
            for e in graph.get(todo.pop(), set()):
                if e not in seen and e != "engine":
                    seen.add(e)
                    todo.append(e)
        hit = sorted(e for e in seen if _engine_of(e))
        if hit:
            out[root] = hit
    return out


def test_nothing_above_the_engines_names_an_engine() -> None:
    graph = _graph()
    assert set(DECLARED_ABOVE) <= set(graph), "a declared module is gone"
    assert not any(_engine_of(m) for m in _above(graph)), (
        "a module is declared above the engines and is one of them")
    assert not (hit := engines_named_from_above(graph)), (
        f"modules above the engines that name one (#292): {hit}")


def test_only_the_protocol_names_both_engines() -> None:
    graph = _graph()
    both = sorted(m for m, es in graph.items()
                  if not _engine_of(m) and m != "engine"
                  and m not in GENERATORS
                  and len({_engine_of(e) for e in es} - {None}) == 2)
    assert not both, f"modules naming both engines outside `engine`: {both}"
    named = {_engine_of(e) for e in graph["engine"]} - {None}
    assert named == set(ENGINES), named  # the registry really holds both


def test_the_engine_rule_can_fail() -> None:
    # A module above (it imports `engine`) that also imports `hgp.vrr`, and
    # the declared `eri.fock.fock` reaching `eri.eri` through two hops: both are
    # caught; the route through `engine` itself is not a breach.
    graph = {"engine": {"eri.eri", "eri.fock.kernel_f"}, "eri.eri": set(),
             "eri.fock.kernel_f": {"hgp.vrr"}, "hgp.vrr": set(),
             "consumer": {"engine", "hgp.vrr"}, "via": {"mid"},
             "mid": {"eri.eri"}, "eri.fock.fock": {"via"}, "clean": {"engine"}}
    assert engines_named_from_above(graph) == {
        "eri.fock.fock": ["eri.eri"], "consumer": ["hgp.vrr"]}


# ---------------------------------------------------------------------------
# #287 (milestone 12): the generator CLI writes the fused Fock kernel behind
# `--fock-class` / `--fock-l`, so `emit.__main__` composes `kernel_f` with the
# backends as it composes `kernel` -- and so names BOTH engines. It cannot go
# through the protocol instead: it writes MMD's split batch kernels
# (`kernel.build_pq_kernels`, the selector), which #292 pushed back DOWN as
# engine-private, so it would be a module above the engines that names one.
# The exemption is NARROW and stated as a test: a generator names each engine
# by its ENTRY POINT only (`kernel`, `kernel_f`), never the machinery behind
# it (`plan/`, `recurrence`, `hgp/`, the AO layer).
# ---------------------------------------------------------------------------

GENERATORS = {"emit.__main__": frozenset(("mmd.kernel", "eri.fock.kernel_f"))}
RULES["driver"] = Rule(RULES["driver"].why + ", and #287's fused Fock "
                       "kernel through `kernel_f`, by its entry point only",
                       RULES["driver"].may | frozenset(("eri.fock.kernel_f",)),
                       RULES["driver"].must_not)
EDGES["emit.__main__"] = EDGES["emit.__main__"] | frozenset(("eri.fock.kernel_f",))


def test_a_generator_names_the_engines_by_their_entry_points_only() -> None:
    graph = _graph()
    for m, entry in GENERATORS.items():
        named = {e for e in graph[m] if _engine_of(e)}
        assert named <= entry, (
            f"{m} names engine machinery behind an entry point: "
            f"{sorted(named - entry)}")
        assert {_engine_of(e) for e in entry} == set(ENGINES), entry


# ---------------------------------------------------------------------------
# #288 (milestone 12): the `--remeasure` driver compiles the fused Fock
# kernel's F cells (`--target f`), so `measured` composes `kernel_f` with the
# backends as it composes `kernel` -- the second generator naming both
# engines, under #287's same narrow exemption: by ENTRY POINT only
# (`kernel`, `kernel_f`), never `hgp/` or the plan behind them.
# ---------------------------------------------------------------------------

GENERATORS["performance.measured"] = frozenset(("mmd.kernel",
                                                "eri.fock.kernel_f"))
EDGES["performance.measured"] |= frozenset(("eri.fock.kernel_f",))


# ---------------------------------------------------------------------------
# #367 (milestone 13, SK): the K kernel's lever seams. `k_levers.seams` holds
# `KHooks`, `KContext` and the frozen defaults `kernel_k`'s skeleton calls;
# `k_levers` is the registry a lever module plugs into. Both sit BELOW
# `kernel_k` (it imports them), so neither may reach it back, and they keep
# the `k_builder` rule's prohibitions: what they build is part of the K
# kernel. A K lever module (`eri/k_exchange/levers/<name>.py`) is ruled `k_lever` too.
# ---------------------------------------------------------------------------

RULES |= {
    "k_lever": _rule(
        "k_levers/ (#367): the K kernel's lever seams (`seams`: the hooks, "
        "their context and the frozen defaults, statements built from the "
        "plan's targets and schedule, the recurrence's node names and the "
        "`E` fragments) and the registry composing a spec's K levers, one "
        "module per lever; since #345 also the batch kernel's atomic "
        "write (`seams.atomize`, the `passes.atomize` default)",
        ("spec", "plan", "=ir", "mmd.recurrence", "mmd.e_fragment",
         "eri.k_exchange.levers", "ir.passes"),
        **{"eri.k_exchange.kernel_k":
            "the skeleton imports the seams: a seam or a lever reaching "
            "back into `kernel_k` is a cycle"},
        ao=RULES["k_builder"].must_not["ao"],
        **{"ir.interp":
            RULES["k_builder"].must_not["ir.interp"]},
        emit=RULES["k_builder"].must_not["emit"],
        **{"performance.device":
            RULES["k_builder"].must_not["performance.device"]},
        reference=_GROUND_TRUTH),
}
RULE_OF |= {m: "k_lever" for m in _modules()
            if _under(m, "eri.k_exchange.levers")}
EDGES |= {k: frozenset(v) for k, v in {
    "eri.k_exchange.levers": ("eri.k_exchange.levers.seams", "spec"),
    "eri.k_exchange.levers.seams": ("mmd.e_fragment", "ir", "ir.passes",
                                    "plan.schedule", "plan.targets",
                                    "mmd.recurrence", "spec"),
}.items()}


def test_the_k_seams_reach_neither_the_skeleton_nor_a_machine() -> None:
    # #367, TRANSITIVELY: from the seams and the registry no chain of
    # imports reaches `kernel_k` (the cycle), the K witness in `ao/`, the
    # interpreter, reference/, a backend or a card.
    graph = _graph()
    for root in ("eri.k_exchange.levers", "eri.k_exchange.levers.seams"):
        seen: set[str] = set()
        todo = [root]
        while todo:
            for e in graph.get(todo.pop(), set()):
                if e not in seen:
                    seen.add(e)
                    todo.append(e)
        for banned in ("eri.k_exchange.kernel_k", _REF, "ao", *_LEFT_AO,
                       "ir.interp", "emit", "performance.device"):
            hit = sorted(e for e in seen if _under(e, banned))
            assert not hit, f"{root} reaches {hit}"


# ---------------------------------------------------------------------------
# #368 (milestone 13, SF): the fused F kernel's lever seams, K's (#367) shape.
# `f_levers.seams` holds `FHooks`, `FContext` and the frozen defaults
# `kernel_f`'s skeleton calls; `f_levers` is the registry an F lever module
# plugs into. Both sit BELOW `kernel_f` (it imports them), so neither may
# reach it back, and they keep the `f_builder` rule's prohibitions (no plan
# layer, pin 11): what they build is part of the F kernel. An F lever module
# (`eri/fock/levers/<name>.py`) is ruled `f_lever` too.
# ---------------------------------------------------------------------------

RULES |= {
    "f_lever": _rule(
        "f_levers/ (#368): the fused F kernel's lever seams (`seams`: the "
        "hooks, their context and the frozen defaults, statements built from "
        "`hgp.recurrence` over `hgp.vrr` / `hgp.hrr`'s DAGs) and the registry "
        "composing a spec's F levers, one module per lever",
        ("spec", "=ir", "hgp", "eri.fock.levers"),
        **{"eri.fock.kernel_f":
            "the skeleton imports the seams: a seam or a lever reaching "
                 "back into `kernel_f` is a cycle"},
        plan=RULES["f_builder"].must_not["plan"],
        ao=RULES["f_builder"].must_not["ao"],
        **{"ir.interp":
            RULES["f_builder"].must_not["ir.interp"]},
        emit=RULES["f_builder"].must_not["emit"],
        **{"performance.device":
            RULES["f_builder"].must_not["performance.device"]},
        reference=_GROUND_TRUTH),
}
RULE_OF |= {m: "f_lever" for m in _modules() if _under(m, "eri.fock.levers")}
EDGES |= {k: frozenset(v) for k, v in {
    "eri.fock.levers": ("eri.fock.levers.seams", "spec"),
    "eri.fock.levers.seams": ("hgp.hrr", "hgp.recurrence", "hgp.vrr", "ir", "spec"),
}.items()}
RULES["f_builder"] = Rule(RULES["f_builder"].why + "; its lever seams live "
                          "in `f_levers/` (#368)",
                          RULES["f_builder"].may | frozenset(("eri.fock.levers",)),
                          RULES["f_builder"].must_not)
EDGES["eri.fock.kernel_f"] = EDGES["eri.fock.kernel_f"] | frozenset(
    ("eri.fock.levers", "eri.fock.levers.seams"))
# #352: the monotone ket key's early break, an F lever module on the seams.
# Its key lives in `launch_f` and its dominating factor in `walk_f`, which
# restate its two names rather than import it (test_f_lever_ket_break.py).
EDGES["eri.fock.levers"] |= frozenset(("eri.fock.levers.ket_break",))
EDGES["eri.fock.levers.ket_break"] = frozenset(("eri.fock.levers.seams", "ir", "spec"))


def test_the_f_seams_reach_neither_the_skeleton_nor_a_machine() -> None:
    # #368, TRANSITIVELY: from the seams and the registry no chain of
    # imports reaches `kernel_f` (the cycle), the plan layer, the AO layer,
    # reference/, the interpreter, a backend, a card or `launch_f`.
    graph = _graph()
    for root in ("eri.fock.levers", "eri.fock.levers.seams"):
        seen: set[str] = set()
        todo = [root]
        while todo:
            for e in graph.get(todo.pop(), set()):
                if e not in seen:
                    seen.add(e)
                    todo.append(e)
        for banned in ("eri.fock.kernel_f", "plan", _REF, "ao", *_LEFT_AO, "ir.interp",
                       "emit", "performance.device", "eri.fock.launch_f"):
            hit = sorted(e for e in seen if _under(e, banned))
            assert not hit, f"{root} reaches {hit}"


# ---------------------------------------------------------------------------
# #344 (milestone 13): `eri/j_coulomb/levers/`, the J kernel-body levers' behaviour, one
# module per lever (`fused` first; #346's mixed precision follows). The
# vocabulary entry is `levers`'; the IR the lever builds is here, reached
# from `kernel._pq_kernel` by one hook. Builder-side, so the `builder` rule's
# bans hold: no reference/, no interpreter, no backend, no card.
# ---------------------------------------------------------------------------

RULES |= {
    "j_lever": _rule(
        "j_levers/ (#344): the [p|q] kernel's kernel-body levers, IR in and "
        "IR out, called by `kernel.py`'s hook when `Spec.kernel_body_levers` "
        "names one. It reads the recurrence's node names and the targets' "
        "type; the plan, the batch and the contraction arrive as arguments",
        ("=ir", "mmd.recurrence", "plan.targets"),
        **{"mmd.kernel":
            "`kernel.py` calls the lever; the reverse is a cycle"},
        levers="the builder reads the vocabulary through `spec`; a lever's "
               "behaviour does not re-read it",
        emit="nothing in the produced `Kernel` may be CUDA- or HIP-specific",
        **{"performance.device":
            "the `Kernel` is arch-neutral; the arch enters at emission"},
        **{"ir.interp":
            "the lever is checked by the interpreter, never built on it"},
        reference=_GROUND_TRUTH),
}
RULE_OF |= {"eri.j_coulomb.levers": "j_lever", "eri.j_coulomb.levers.fused": "j_lever",
            "eri.j_coulomb.levers.mixed": "j_lever"}
EDGES |= {k: frozenset(v) for k, v in {
    "eri.j_coulomb.levers": (),
    "eri.j_coulomb.levers.fused": ("ir", "plan.targets", "mmd.recurrence"),
    "eri.j_coulomb.levers.mixed": ("ir", "mmd.recurrence"),
}.items()}
RULES["builder"] = Rule(RULES["builder"].why + "; its J kernel-body levers' "
                        "behaviour lives in `j_levers/` (#344)",
                        RULES["builder"].may | frozenset(("eri.j_coulomb.levers",)),
                        RULES["builder"].must_not)
EDGES["mmd.kernel"] = EDGES["mmd.kernel"] | frozenset(("eri.j_coulomb.levers.fused",
                                                "eri.j_coulomb.levers.mixed"))


# ---------------------------------------------------------------------------
# #341 (milestone 13, M1): the per-element split, the first K lever module.
# `k_levers` imports it to register it; it moves hooks only, so it reaches
# the seams, the IR (its `Note`) and `Spec`, and nothing below `k_lever`'s
# prohibitions.
# ---------------------------------------------------------------------------

EDGES["eri.k_exchange.levers"] = EDGES["eri.k_exchange.levers"] | frozenset(
    ("eri.k_exchange.levers.split",))
EDGES["eri.k_exchange.levers.split"] = frozenset(("ir",
    "eri.k_exchange.levers.seams", "spec"))

# #345 (milestone 13, M6): the coalesced K write-back, a K lever module that
# moves `write_back` only; the same reach as #341's.
EDGES["eri.k_exchange.levers"] = EDGES["eri.k_exchange.levers"] | frozenset(
    ("eri.k_exchange.levers.coalesced",))
EDGES["eri.k_exchange.levers.coalesced"] = frozenset(("ir",
    "eri.k_exchange.levers.seams", "spec"))

# #349 (milestone 13, M7): the register write-back for small K blocks. It
# moves `write_back` and `atomize` and falls back to (and reuses the atomize
# of) #345's `coalesced`, so it reaches that module too.
EDGES["eri.k_exchange.levers"] = EDGES["eri.k_exchange.levers"] | frozenset(
    ("eri.k_exchange.levers.shuffle",))
EDGES["eri.k_exchange.levers.shuffle"] = frozenset(("ir",
    "eri.k_exchange.levers.coalesced", "eri.k_exchange.levers.seams", "spec"))


# #342 (milestone 13, M2): `E^ac` staged in shared memory, a K lever module.
# It moves `bind_e_ac` / `e_ac` only, inlining the `E` fragment it reads off
# the context (and checking it is write-once), so it reaches the seams, the
# IR, the `E` fragment and `Spec`.
EDGES["eri.k_exchange.levers"] = EDGES["eri.k_exchange.levers"] | frozenset(
    ("eri.k_exchange.levers.stage_eac",))
EDGES["eri.k_exchange.levers.stage_eac"] = frozenset(("mmd.e_fragment", "ir",
    "eri.k_exchange.levers.seams", "spec"))


# #350 (milestone 13, H1): the batched VRR, the first F lever module. It
# moves four F hooks, groups the boundary with `hgp.vrr`'s new (additive)
# functions and reads `hgp.hrr`'s DAG for its group-count rule's floor, so
# it reaches the seams, `hgp`, the IR and `Spec`, nothing below `f_lever`'s
# prohibitions.
EDGES["eri.fock.levers"] |= frozenset(("eri.fock.levers.batched_vrr",))
EDGES["eri.fock.levers.batched_vrr"] = frozenset(("eri.fock.levers.seams", "hgp.hrr",
                                           "hgp.recurrence", "hgp.vrr", "ir",
                                           "spec"))

# #355 (milestone 13, H12): mixed-precision F. It moves the `real` / `cast`
# precision hooks and wraps `quartet_scalars`, `vrr`, `hrr` and `eri`; it
# reaches the seams, the IR and `Spec` only (its F32 literal rounding is its
# own, not `j_levers.mixed`'s: `f_lever` does not admit `j_levers`).
EDGES["eri.fock.levers"] |= frozenset(("eri.fock.levers.mixed",))
EDGES["eri.fock.levers.mixed"] = frozenset(("eri.fock.levers.seams", "ir", "spec"))


# #356 (milestone 13, H2): the sliced HRR, an F lever module composed on
# #350's. It slices with `hgp.hrr`'s new (additive) functions and re-cuts
# `batched_vrr`'s groups at its floor, so it reaches that sibling lever, the
# seams, `hgp`, the IR and `Spec`, nothing below `f_lever`'s prohibitions.
EDGES["eri.fock.levers"] |= frozenset(("eri.fock.levers.sliced_hrr",))
EDGES["eri.fock.levers.sliced_hrr"] = frozenset(("eri.fock.levers.batched_vrr",
                                          "eri.fock.levers.seams", "hgp.hrr",
                                          "hgp.vrr", "ir", "spec"))

# #359 (milestone 13, H3): the interleaved digest per slice, an F lever
# module composed on #356's. It supplies #356's slice body and re-installs
# #350's nest at its floor, naming the HRR nodes it digests after, so it
# reaches both sibling levers, the seams, `hgp`, the IR and `Spec`.
EDGES["eri.fock.levers"] = EDGES["eri.fock.levers"] | frozenset((
    "eri.fock.levers.sliced_site_digest",))
EDGES["eri.fock.levers.sliced_site_digest"] = frozenset((
    "eri.fock.levers.batched_vrr", "eri.fock.levers.seams",
    "eri.fock.levers.sliced_hrr", "hgp.hrr", "hgp.recurrence", "hgp.vrr", "ir", "spec"))


# #357 (milestone 13, H6): the dedicated sub-DAG VRR schedule, an F lever
# module that wraps the `vrr` hook only. It composes on #350 (requires it,
# reads its name and group count), schedules with `hgp.vrr`'s new (additive)
# functions, and reaches the seams and `Spec`, nothing below `f_lever`'s
# prohibitions.
EDGES["eri.fock.levers"] |= frozenset(("eri.fock.levers.subdag_vrr",))
EDGES["eri.fock.levers.subdag_vrr"] = frozenset(("eri.fock.levers.batched_vrr",
                                          "eri.fock.levers.seams", "hgp.vrr",
                                          "spec"))


# #360 (milestone 13, H4): the per-bra-element Fock-buffer split, an F lever
# module composed on #356's slices (it wraps `sliced_hrr.contracted_with`),
# so it reaches that sibling lever, the seams, `hgp.vrr` (the Cartesian
# counts of its declared buffer sizes), the IR and `Spec`.
EDGES["eri.fock.levers"] |= frozenset(("eri.fock.levers.slim_fock",))
EDGES["eri.fock.levers.slim_fock"] = frozenset(("eri.fock.levers.seams",
                                          "eri.fock.levers.sliced_hrr", "hgp.vrr",
                                          "ir", "spec"))


# #361 (milestone 13, H5): slice-interior sub-slicing, an F lever module
# composed on #360's reduced buffers (it wraps `slim_fock.contracted_over`
# with a body of #356's `slice_body`s), cutting with `hgp.hrr`'s new
# (additive) `sub_slices`; it reaches those two sibling levers, the seams,
# `hgp`, the IR and `Spec`.
EDGES["eri.fock.levers"] |= frozenset(("eri.fock.levers.sub_slice",))
EDGES["eri.fock.levers.sub_slice"] = frozenset(("eri.fock.levers.seams",
                                          "eri.fock.levers.sliced_hrr",
                                          "eri.fock.levers.slim_fock", "hgp.hrr",
                                          "hgp.vrr", "ir", "spec"))


# ---------------------------------------------------------------------------
# #347 (milestone 13, M9): mixed-precision K. `k_levers.mixed` reuses
# `j_levers.mixed`'s F32 prelude and node narrowing, so the two engines'
# fp32 recurrence is one spelling: the `k_lever` rule admits `j_levers` (a
# sibling lever package, builder-side, under the same bans).
# ---------------------------------------------------------------------------

RULES["k_lever"] = Rule(RULES["k_lever"].why + "; a K lever may reuse a J "
                        "lever's IR (`j_levers`, #347's fp32 recurrence)",
                        RULES["k_lever"].may | frozenset(("eri.j_coulomb.levers",)),
                        RULES["k_lever"].must_not)
EDGES["eri.k_exchange.levers"] = EDGES["eri.k_exchange.levers"] | frozenset(
    ("eri.k_exchange.levers.mixed",))
EDGES["eri.k_exchange.levers.mixed"] = frozenset(("mmd.e_fragment", "ir",
    "eri.j_coulomb.levers.mixed", "eri.k_exchange.levers.seams",
    "mmd.recurrence", "spec"))


# #353 (milestone 13, H10): struct-typed pair-record reads, an F lever
# module. It moves the `field` hook only (its records are `ir.Record`s, its
# reads `ir.Member`s), so it reaches the seams, the IR and `Spec`, nothing
# below `f_lever`'s prohibitions; the spelling of the view is `emit/_c.py`'s.
EDGES["eri.fock.levers"] |= frozenset(("eri.fock.levers.struct_reads",))
EDGES["eri.fock.levers.struct_reads"] = frozenset(("eri.fock.levers.seams",
                                                    "ir", "spec"))


# ---------------------------------------------------------------------------
# #339 (milestone 13): the lever ladder as a registry. `lever_ladder` is a
# leaf beside `levers` (data only: the families and the unit name; no
# builder), read by both drivers; the generator CLI now also composes
# `kernel_k` (the K lever ladder) and names `ir.Kernel`; and the store reads
# the kernel-body vocabulary to know a KERNEL arm (`measured_store.kind_of`).
# ---------------------------------------------------------------------------

RULES |= {
    "lever_ladder": _rule(
        "lever_ladder.py (#339): which flags a kernel-body lever gets on the "
        "generator CLI -- the families (J, K, F), their flags and the lever "
        "unit's name -- as data read off `levers.VOCABULARY`. A leaf beside "
        "`levers`, so both drivers read one table",
        ("levers",),
        **{"mmd.kernel":
            "the registry names no builder: the CLI maps each family to "
               "its builder, so the table stays data"},
        emit="a registry spells no text",
        **{"performance.measured_store":
            "the store reads the vocabulary itself; the ladder "
                       "is the CLI's"}),
}
RULE_OF["ir.lever_ladder"] = "lever_ladder"
EDGES["ir.lever_ladder"] = frozenset(("levers",))
RULES["driver"] = Rule(RULES["driver"].why + ", and #339's lever ladders "
                       "through `lever_ladder`",
                       RULES["driver"].may | frozenset(("ir.lever_ladder",)),
                       RULES["driver"].must_not)
EDGES["emit.__main__"] = EDGES["emit.__main__"] | frozenset(
    ("ir", "eri.k_exchange.kernel_k", "ir.lever_ladder"))
EDGES["performance.measured"] = EDGES["performance.measured"] | frozenset(
    ("ir.lever_ladder",))
RULES["store"] = Rule(RULES["store"].why + "; and the kernel-body lever "
                      "vocabulary (`levers`, a leaf), whose entries are its "
                      "KERNEL arms (#339)",
                      RULES["store"].may | frozenset(("levers",)),
                      RULES["store"].must_not)
EDGES["performance.measured_store"] = (
    EDGES["performance.measured_store"] | frozenset(("levers",)))


# ---------------------------------------------------------------------------
# #343 (milestone 13, M3): interleaved I_p, the warp arm. It replaces the
# contraction region, so beside the seams and the IR it reads the
# recurrence's node names (`recurrence.node_name`), as the seams do.
# ---------------------------------------------------------------------------

EDGES["eri.k_exchange.levers"] = EDGES["eri.k_exchange.levers"] | frozenset(
    ("eri.k_exchange.levers.interleave",))
EDGES["eri.k_exchange.levers.interleave"] = frozenset(("ir",
    "eri.k_exchange.levers.seams", "mmd.recurrence", "spec"))

# #348 (milestone 13, M4): the split arm is the composition interleave+split,
# not a lever of its own. `interleave` reads `split.NAME` to name the arm in
# the element kernels' region (`interleave.arm`); `split` imports nothing of
# `interleave`, so the edge is one way.
EDGES["eri.k_exchange.levers.interleave"] = (
    EDGES["eri.k_exchange.levers.interleave"]
    | frozenset(("eri.k_exchange.levers.split",)))


# ---------------------------------------------------------------------------
# The Schwarz matrix sqrt((mn|mn)): the host reference and staging
# (`eri.schwarz`, under the `ao` rule, `pq` injected) and the kernel builder
# (`kernel_schwarz`, `kernel_v`'s rule restated: the plan layer's DAG for the
# J quartet (la lb|la lb), the recurrence statements, the `E` fragment). The
# generator CLI writes its ladder (`--schwarz-l`), so the driver composes it.
# ---------------------------------------------------------------------------

RULES |= {
    "schwarz_builder": _rule(
        "kernel_schwarz.py: the Schwarz kernel, `Target.SCHWARZ` -- key -> "
        "IR, with the plan layer's DAG and schedule for the J quartet "
        "(la lb|la lb) (`plan`), the J engine's prelude and recurrence "
        "statements (`recurrence`), the `E` block fragment inlined twice "
        "(`e_fragment`) and `kernel_jab`'s scatter rule restated",
        ("spec", "=ir", "mmd.e_fragment", "plan", "mmd.recurrence"),
        ao="`ao.schwarz` (through `ao.eri`) is the witness the kernel is "
           "interpreted against: importing it shares ancestry with it (#20)",
        **{"ir.interp":
            "the builder is checked by the interpreter, never built on it"},
        emit="nothing in the produced `Kernel` may be CUDA- or HIP-specific",
        **{"performance.device":
            "the `Kernel` is arch-neutral; the arch enters at emission"},
        reference=_GROUND_TRUTH),
}
RULE_OF |= {
    "eri.schwarz": "ao",
    "eri.kernel_schwarz": "schwarz_builder",
}
EDGES |= {k: frozenset(v) for k, v in {
    "eri.schwarz": ("ao.density", "eri.eri", "ao.shell"),
    "eri.kernel_schwarz": ("mmd.e_fragment", "ir", "plan.dag", "plan.pipeline",
                           "plan.schedule", "plan.targets", "mmd.recurrence", "spec"),
}.items()}
RULES["driver"] = Rule(RULES["driver"].why + ", and the Schwarz ladder "
                       "through `kernel_schwarz`",
                       RULES["driver"].may | frozenset(("eri.kernel_schwarz",)),
                       RULES["driver"].must_not)
EDGES["emit.__main__"] = EDGES["emit.__main__"] | frozenset(
    ("eri.kernel_schwarz",))


def test_the_schwarz_builder_reaches_neither_its_witness_nor_a_machine(
        ) -> None:
    graph = _graph()
    seen: set[str] = set()
    todo = ["eri.kernel_schwarz"]
    while todo:
        for e in graph.get(todo.pop(), set()):
            if e not in seen:
                seen.add(e)
                todo.append(e)
    assert {"mmd.e_fragment", "mmd.recurrence", "plan.pipeline"} <= seen
    for banned in (_REF, "ao", *_LEFT_AO, "ir.interp", "emit", "performance.device"):
        hit = sorted(e for e in seen if _under(e, banned))
        assert not hit, f"kernel_schwarz reaches {hit}"


# ---------------------------------------------------------------------------
# #351 (milestone 13, H7): the block-level f_ab reduction, an F lever
# module. `f_levers` imports it to register it; it moves `shared_decl` and
# `flush_bra` only, so it reaches the seams, the IR (`Barrier`,
# `WarpReduce`), `hgp.vrr` (the bra block's Cartesian counts, for the
# declared footprint) and `Spec`.
# ---------------------------------------------------------------------------

EDGES["eri.fock.levers"] |= frozenset(("eri.fock.levers.block_fab",))
EDGES["eri.fock.levers.block_fab"] = frozenset(("eri.fock.levers.seams",
                                                 "hgp.vrr", "ir", "spec"))


# ---------------------------------------------------------------------------
# #358 (milestone 13, H8): the atomic-free write-back. The lever module
# (`f_levers.scatter`) composes block-fab's reduction and moves the two
# flushes and the params; the scatter kernel and its host map
# (`kernel_f_scatter`) are a second builder beside `kernel_f`, under the
# same bans (no plan layer, no AO layer, no reference/, no interpreter, no
# backend, no card), reading the lever's slot layout. `walk_f` launches the
# scatter after a `scatter` launch, so it reaches the scatter builder; the
# plan builder restates the lever's name and declares the footprint itself.
# ---------------------------------------------------------------------------

RULES |= {
    "f_scatter": _rule(
        "kernel_f_scatter.py (#358): the atomic-free F write-back's scatter "
        "kernel (class-agnostic: one thread per element of F, summing its "
        "slots of the launch's buffer W in a fixed order) and its host map, "
        "the slot layout read off `f_levers.scatter`",
        ("spec", "=ir", "hgp", "eri.fock.levers"),
        plan=RULES["f_builder"].must_not["plan"],
        ao=RULES["f_builder"].must_not["ao"],
        **{"ir.interp":
            RULES["f_builder"].must_not["ir.interp"]},
        emit=RULES["f_builder"].must_not["emit"],
        **{"performance.device":
            RULES["f_builder"].must_not["performance.device"]},
        **{"eri.fock.launch_f":
            "the map is built from packed AO offsets, as `kernel_f.pack` "
                 "takes records; the plan declares its footprint itself"},
        reference=_GROUND_TRUTH),
}
RULE_OF["eri.fock.kernel_f_scatter"] = "f_scatter"
EDGES["eri.fock.kernel_f_scatter"] = frozenset((
    "eri.fock.levers.scatter", "eri.fock.levers.seams", "hgp.vrr", "ir"))
EDGES["eri.fock.levers"] |= frozenset(("eri.fock.levers.scatter",))
EDGES["eri.fock.levers.scatter"] = frozenset((
    "eri.fock.levers.block_fab", "eri.fock.levers.seams", "hgp.vrr", "ir",
    "spec"))
RULES["f_walk"] = Rule(RULES["f_walk"].why + "; a `scatter` launch's "
                       "scatter kernel and map through `kernel_f_scatter` "
                       "(#358)",
                       RULES["f_walk"].may | frozenset(("eri.fock.kernel_f_scatter",)),
                       RULES["f_walk"].must_not)
EDGES["eri.fock.walk_f"] |= frozenset(("eri.fock.kernel_f_scatter",))


def test_the_scatter_builder_reaches_neither_its_witness_nor_a_machine(
        ) -> None:
    # #358, TRANSITIVELY: from the scatter builder no chain of imports
    # reaches `kernel_f`, the plan layer, the AO layer, reference/, the
    # interpreter, a backend, a card or `launch_f`.
    graph = _graph()
    seen: set[str] = set()
    todo = ["eri.fock.kernel_f_scatter"]
    while todo:
        for e in graph.get(todo.pop(), set()):
            if e not in seen:
                seen.add(e)
                todo.append(e)
    assert "eri.fock.levers.scatter" in seen
    for banned in ("eri.fock.kernel_f", "plan", _REF, "ao", *_LEFT_AO,
                   "ir.interp", "emit", "performance.device",
                   "eri.fock.launch_f"):
        hit = sorted(e for e in seen if _under(e, banned))
        assert not hit, f"kernel_f_scatter reaches {hit}"


# #354 (milestone 13, H11): the ETR as a second VRR. `hgp.etr` is a sibling
# DAG under rule "hgp" (package-wide; it reads `hgp.vrr` only), and
# `hgp.cost` counts it with new functions (`etr_cost`), so it now reaches
# `hgp.etr` too. `f_levers.etr` is the F lever: it moves `vrr`, `ket_prim`
# and `quartet_scalars`, arbitrating per class on `hgp.cost` and the live
# model in `hgp.vrr`, so it reaches the seams, `hgp`, the IR and `Spec`,
# nothing below `f_lever`'s prohibitions.
# ---------------------------------------------------------------------------

EDGES["hgp.etr"] = frozenset(("hgp.vrr",))
EDGES["hgp.cost"] = EDGES["hgp.cost"] | frozenset(("hgp.etr",))
EDGES["eri.fock.levers"] |= frozenset(("eri.fock.levers.etr",))
EDGES["eri.fock.levers.etr"] = frozenset((
    "eri.fock.levers.seams", "hgp.cost", "hgp.etr", "hgp.recurrence", "hgp.vrr",
    "ir", "spec"))


# ---------------------------------------------------------------------------
# #362 (milestone 13, X1): the lever ledger, an ANALYSIS beside batchreport
# and kernelrank -- it reads the store's lever rows against the literal ones
# and feeds nothing. The driver (`measured --remeasure --ledger`) rewrites
# the ledger file through it after recording the rows, as a writer of a
# report, never the reverse: the analysis still may not import the driver.
# ---------------------------------------------------------------------------

RULE_OF["performance.leverledger"] = "analysis"
EDGES["performance.leverledger"] = frozenset(
    ("performance.device", "performance.measured_store", "spec"))
RULES["driver"] = Rule(RULES["driver"].why + ", and rewrites #362's lever "
                       "ledger (`leverledger`) from the rows it recorded",
                       RULES["driver"].may | frozenset(("performance.leverledger",)),
                       RULES["driver"].must_not)
EDGES["performance.measured"] = EDGES["performance.measured"] | frozenset(
    ("performance.leverledger",))


# ---------------------------------------------------------------------------
# The DF Coulomb metric (P|Q) (#412): the host reference and staging
# (`eri.density_fit.metric`, under the `ao` rule, `pq` injected). The single-center `E`
# is
# `mmd.hermite.e_block` at `X_PA = 0`; no `eri.eri` (its dummy-shell route
# normalises to 0) and no `ao.pairs` (`aux_dress` is the aux record's own).
# ---------------------------------------------------------------------------

RULE_OF |= {
    "eri.density_fit.metric": "ao",
}
EDGES |= {k: frozenset(v) for k, v in {
    "eri.density_fit.metric": ("mmd.hermite", "ao.shell"),
}.items()}


# ---------------------------------------------------------------------------
# The three-center integral (mn|P) (#443): the host reference and staging
# (`eri.density_fit.eri3`, under the `ao` rule, `pq` injected). The bra is `ao.pairs`'
# dressed primitive pair, the ket `eri.density_fit.metric`'s aux record unchanged; no
# `eri.eri` (its exponent-0 twin is refused by `ao.shell`).
# ---------------------------------------------------------------------------

RULE_OF |= {
    "eri.density_fit.eri3": "ao",
}
EDGES |= {k: frozenset(v) for k, v in {
    "eri.density_fit.eri3": ("mmd.hermite", "eri.density_fit.metric",
                             "ao.pairs", "ao.shell"),
}.items()}


# ---------------------------------------------------------------------------
# The DF metric kernel (#414): the builder (`kernel_metric`, the Schwarz
# builder's rule restated: the plan layer's DAG for the J quartet
# (lP 0|lQ 0), the recurrence statements, `center_fragment` inlined twice)
# and its interpreted adapter (`eri.density_fit.metric_drive`, the
# `eri/j_coulomb/drive.py` pattern:
# builder + interp + ao, Boys injected). No emission yet (#415), so no
# driver edge.
# ---------------------------------------------------------------------------

RULES |= {
    "metric_builder": _rule(
        "kernel_metric.py: the DF Coulomb metric kernel, `Target.METRIC` -- "
        "key -> IR, with the plan layer's DAG and schedule for the J quartet "
        "(lP 0|lQ 0) (`plan`), the J engine's prelude and recurrence "
        "statements (`recurrence`), the single-center `E` fragment inlined "
        "twice (`e_fragment`) and `kernel_jab`'s scatter rule restated",
        ("spec", "=ir", "mmd.e_fragment", "plan", "mmd.recurrence"),
        ao="`ao.metric` is the witness the kernel is interpreted against: "
           "importing it shares ancestry with it (#20)",
        **{"ir.interp":
            "the builder is checked by the interpreter, never built on it"},
        emit="nothing in the produced `Kernel` may be CUDA- or HIP-specific",
        **{"performance.device":
            "the `Kernel` is arch-neutral; the arch enters at emission"},
        reference=_GROUND_TRUTH),
    "metric_adapter": _rule(
        "ao/metric_drive.py (#414): the metric kernel run in the interpreter "
        "over `ao.metric`'s staging -- builder + interp + ao, producing "
        "numbers, as `ao/drive.py` does for the J chain",
        ("spec", "=ir", "ir.interp", "ao", "mmd.hermite",
         "eri.density_fit.kernel_metric"),
        reference="the kernel's numbers are compared against reference/; "
                  "Boys arrives by injection (`boys=`), so the adapter "
                  "shares no ancestry with its witness (#20)",
        emit="it produces numbers, not text: a backend's spelling is the "
             "kernel tier's to check, not this adapter's",
        plan="the builder asks the plan; the adapter only runs what it built",
        **{"mmd.kernel":
            "the J builder is another kernel's; the metric has its own"}),
}
RULE_OF |= {
    "eri.density_fit.kernel_metric": "metric_builder",
    "eri.density_fit.metric_drive": "metric_adapter",
}
EDGES |= {k: frozenset(v) for k, v in {
    "eri.density_fit.kernel_metric": (
        "mmd.e_fragment", "ir", "plan.dag", "plan.pipeline",
        "plan.schedule", "plan.targets", "mmd.recurrence", "spec"),
    "eri.density_fit.metric_drive": (
        "eri.density_fit.metric", "ao.shell", "ir.interp", "ir",
        "eri.density_fit.kernel_metric"),
}.items()}


def test_the_metric_builder_reaches_neither_its_witness_nor_a_machine(
        ) -> None:
    graph = _graph()
    seen: set[str] = set()
    todo = ["eri.density_fit.kernel_metric"]
    while todo:
        for e in graph.get(todo.pop(), set()):
            if e not in seen:
                seen.add(e)
                todo.append(e)
    assert {"mmd.e_fragment", "mmd.recurrence", "plan.pipeline"} <= seen
    for banned in (_REF, "ao", *_LEFT_AO, "ir.interp", "emit", "performance.device"):
        hit = sorted(e for e in seen if _under(e, banned))
        assert not hit, f"kernel_metric reaches {hit}"


# ---------------------------------------------------------------------------
# The three-center kernel (mn|P) (#444): the builder (`kernel_eri3`, the
# metric builder's rule restated: the plan layer's DAG for the J quartet
# (la lb|lP 0), the recurrence statements, `block_fragment` and
# `center_fragment` inlined) and its interpreted adapter (`eri.density_fit.eri3_drive`,
# the `eri/density_fit/metric_drive.py` pattern, Boys injected). Its emission (#445)
# adds the driver edge at the end of this file.
# ---------------------------------------------------------------------------

RULES |= {
    "eri3_builder": _rule(
        "kernel_eri3.py: the three-center DF integral kernel, `Target.ERI3` "
        "-- key -> IR, with the plan layer's DAG and schedule for the J "
        "quartet (la lb|lP 0) (`plan`), the J engine's prelude and "
        "recurrence statements (`recurrence`), the bra `E` block and the "
        "single-center `E` fragment inlined (`e_fragment`) and `kernel_jab`'s "
        "scatter rule restated; its mixed-precision form reuses #346's FP32 "
        "prelude and narrowing (`j_coulomb.levers.mixed`), as the K lever "
        "(#347) does",
        ("spec", "=ir", "mmd.e_fragment", "plan", "mmd.recurrence",
         "eri.j_coulomb.levers.mixed"),
        ao="`ao.eri3` is the witness the kernel is interpreted against: "
           "importing it shares ancestry with it (#20)",
        **{"ir.interp":
            "the builder is checked by the interpreter, never built on it"},
        emit="nothing in the produced `Kernel` may be CUDA- or HIP-specific",
        **{"performance.device":
            "the `Kernel` is arch-neutral; the arch enters at emission"},
        reference=_GROUND_TRUTH),
    "eri3_adapter": _rule(
        "ao/eri3_drive.py (#444): the three-center kernel run in the "
        "interpreter over `ao.eri3`'s staging -- builder + interp + ao, "
        "producing numbers, as `ao/metric_drive.py` does for the metric; "
        "#754's dynamic precision bounds each cell from the host's Schwarz "
        "diagonal (`eri.schwarz`) and metric diagonal, `pq` injected",
        ("spec", "=ir", "ir.interp", "ao", "mmd.hermite",
         "eri.density_fit.kernel_eri3"),
        reference="the kernel's numbers are compared against reference/; "
                  "Boys arrives by injection (`boys=`), so the adapter "
                  "shares no ancestry with its witness (#20)",
        emit="it produces numbers, not text: a backend's spelling is the "
             "kernel tier's to check, not this adapter's",
        plan="the builder asks the plan; the adapter only runs what it built",
        **{"mmd.kernel":
            "the J builder is another kernel's; ERI3 has its own"}),
}
RULE_OF |= {
    "eri.density_fit.kernel_eri3": "eri3_builder",
    "eri.density_fit.eri3_drive": "eri3_adapter",
}
EDGES |= {k: frozenset(v) for k, v in {
    "eri.density_fit.kernel_eri3": (
        "mmd.e_fragment", "ir", "plan.dag", "plan.pipeline",
        "plan.schedule", "plan.targets", "mmd.recurrence", "spec",
        "eri.j_coulomb.levers.mixed"),
    "eri.density_fit.eri3_drive": (
        "eri.density_fit.eri3", "ao.shell", "ir.interp", "ir",
        "eri.density_fit.kernel_eri3", "eri.density_fit.metric",
        "eri.schwarz"),
}.items()}


def test_the_eri3_builder_reaches_neither_its_witness_nor_a_machine(
        ) -> None:
    graph = _graph()
    seen: set[str] = set()
    todo = ["eri.density_fit.kernel_eri3"]
    while todo:
        for e in graph.get(todo.pop(), set()):
            if e not in seen:
                seen.add(e)
                todo.append(e)
    assert {"mmd.e_fragment", "mmd.recurrence", "plan.pipeline"} <= seen
    for banned in (_REF, "ao", *_LEFT_AO, "ir.interp", "emit", "performance.device"):
        hit = sorted(e for e in seen if _under(e, banned))
        assert not hit, f"kernel_eri3 reaches {hit}"


# ---------------------------------------------------------------------------
# The DF kernels on the HGP engine (`kernel_hgp`): `(P|Q)` and `(mn|P)` by the
# VRR and the bra HRR of `hgp.recurrence`, with exponent-0 partners. It
# restates the MMD kernels' parameters rather than importing their builders
# (which reach `plan/`), so it reaches neither the plan nor the MMD engine;
# the two adapters take `engine=` and so compose both builders.
# ---------------------------------------------------------------------------

RULES |= {
    "hgp_df_builder": _rule(
        "kernel_hgp.py: the DF metric and three-center kernels on the HGP "
        "engine -- key -> IR, with `hgp.vrr` / `hgp.hrr`'s DAGs spelled by "
        "`hgp.recurrence`, the MMD kernels' parameters, staging, thread "
        "mapping and scatter restated",
        ("spec", "=ir", "hgp"),
        plan=RULES["hgp"].must_not["plan"],
        ao="`ao.metric` / `ao.eri3` are the witnesses the kernels are "
           "interpreted against: importing them shares ancestry (#20)",
        mmd="the other engine: the MMD kernels are this builder's "
            "cross-engine witnesses, not its ancestors",
        **{"eri.density_fit.kernel_metric":
            "the MMD metric builder reaches `plan/`; its names are restated",
           "eri.density_fit.kernel_eri3":
            "the MMD three-center builder reaches `plan/`; its names are "
            "restated",
           "ir.interp":
            "the builder is checked by the interpreter, never built on it"},
        emit="nothing in the produced `Kernel` may be CUDA- or HIP-specific",
        **{"performance.device":
            "the `Kernel` is arch-neutral; the arch enters at emission"},
        reference=_GROUND_TRUTH),
}
RULE_OF["eri.density_fit.kernel_hgp"] = "hgp_df_builder"
EDGES["eri.density_fit.kernel_hgp"] = frozenset(
    ("hgp.hrr", "hgp.recurrence", "hgp.vrr", "ir", "spec"))
for _adapter, _drive in (("metric_adapter", "eri.density_fit.metric_drive"),
                         ("eri3_adapter", "eri.density_fit.eri3_drive")):
    RULES[_adapter] = Rule(RULES[_adapter].why + ", and on `engine=HGP` the "
                           "HGP builder `kernel_hgp`",
                           RULES[_adapter].may
                           | frozenset(("eri.density_fit.kernel_hgp",)),
                           RULES[_adapter].must_not)
    EDGES[_drive] = EDGES[_drive] | frozenset(
        ("eri.density_fit.kernel_hgp", "spec"))


def test_the_hgp_df_builder_reaches_neither_the_plan_nor_the_mmd_engine(
        ) -> None:
    graph = _graph()
    seen: set[str] = set()
    todo = ["eri.density_fit.kernel_hgp"]
    while todo:
        for e in graph.get(todo.pop(), set()):
            if e not in seen:
                seen.add(e)
                todo.append(e)
    assert {"hgp.vrr", "hgp.hrr", "hgp.recurrence"} <= seen
    for banned in (_REF, "plan", "mmd", "ao", *_LEFT_AO, "ir.interp", "emit",
                   "performance.device", "eri.density_fit.kernel_metric",
                   "eri.density_fit.kernel_eri3"):
        hit = sorted(e for e in seen if _under(e, banned))
        assert not hit, f"kernel_hgp reaches {hit}"


# The generator CLI writes the HGP DF ladders (`--hgp-metric-l`,
# `--hgp-eri3-l`), so the driver composes `kernel_hgp` too.
RULES["driver"] = Rule(RULES["driver"].why + ", and the HGP DF ladders "
                       "through `kernel_hgp`",
                       RULES["driver"].may
                       | frozenset(("eri.density_fit.kernel_hgp",)),
                       RULES["driver"].must_not)
EDGES["emit.__main__"] = EDGES["emit.__main__"] | frozenset(
    ("eri.density_fit.kernel_hgp",))


# The generator CLI writes the metric ladder (`--metric-l`, #415), so the
# driver composes the builder.
RULES["driver"] = Rule(RULES["driver"].why + ", and the DF metric ladder "
                       "through `kernel_metric`",
                       RULES["driver"].may
                       | frozenset(("eri.density_fit.kernel_metric",)),
                       RULES["driver"].must_not)
EDGES["emit.__main__"] = EDGES["emit.__main__"] | frozenset(
    ("eri.density_fit.kernel_metric",))


# ---------------------------------------------------------------------------
# The cross-basis overlap S_{B1,B2} (`Target.SX`): the host reference
# (`one_electron.overlap.cross_overlap_matrix` over
# `one_electron.one_electron.rectangular`, no
# new edge), the cross launch and its walker (in `launch`, no new edge), and
# the kernel builder (`kernel_sx`, `kernel_s`'s rule plus `kernel_s` itself,
# whose per-record statements it reuses unchanged). The generator CLI writes
# its ladder (`--sx-l`), so the driver composes it.
# ---------------------------------------------------------------------------

RULES |= {
    "sx_builder": _rule(
        "kernel_sx.py: the cross-basis overlap kernel, `Target.SX` -- key -> "
        "IR, `kernel_s.record_values`' per-record statements (the `E` "
        "fragment's `t = 0` column) reused and a rectangular scatter of its "
        "own",
        ("spec", "=ir", "mmd.e_fragment", "one_electron.kernel_s"),
        ao="`ao.overlap.cross_overlap_matrix` is the witness the kernel is "
           "interpreted against: importing it shares ancestry with it (#20)",
        **{"ir.interp":
            "the builder is checked by the interpreter, never built on it"},
        emit="nothing in the produced `Kernel` may be CUDA- or HIP-specific",
        **{"performance.device":
            "the `Kernel` is arch-neutral; the arch enters at emission"},
        reference=_GROUND_TRUTH),
}
RULE_OF |= {
    "one_electron.kernel_sx": "sx_builder",
}
EDGES |= {k: frozenset(v) for k, v in {
    "one_electron.kernel_sx": ("mmd.e_fragment", "ir", "one_electron.kernel_s", "spec"),
}.items()}
RULES["driver"] = Rule(RULES["driver"].why + ", and the cross-basis overlap "
                       "ladder through `kernel_sx`",
                       RULES["driver"].may | frozenset(("one_electron.kernel_sx",)),
                       RULES["driver"].must_not)
EDGES["emit.__main__"] = EDGES["emit.__main__"] | frozenset(("one_electron.kernel_sx",))


def test_the_sx_builder_reaches_neither_its_witness_nor_a_machine() -> None:
    graph = _graph()
    seen: set[str] = set()
    todo = ["one_electron.kernel_sx"]
    while todo:
        for e in graph.get(todo.pop(), set()):
            if e not in seen:
                seen.add(e)
                todo.append(e)
    assert {"mmd.e_fragment", "one_electron.kernel_s"} <= seen
    for banned in (_REF, "ao", *_LEFT_AO, "ir.interp", "emit",
                   "performance.device", "eri.j_coulomb.launch"):
        hit = sorted(e for e in seen if _under(e, banned))
        assert not hit, f"kernel_sx reaches {hit}"


# ---------------------------------------------------------------------------
# #521 (milestone 19): the fused dipole kernel, `Target.DIPOLE`. `kernel_s`'s
# rule plus `kernel_s` itself (the record index and the per-axis parameter
# spelling, imported): the key, IR and `e_fragment.multipole_fragment`
# inlined. It is checked against `one_electron.multipole` in the
# interpreter, so neither that nor `ao`, the interpreter, a backend, a card
# or `reference/` may be its ancestor. The plan's walker rebuilds `MU` with
# the host's own axis pieces (`one_electron.multipole.hermite_moments` /
# `multipole_axis`), so `launch` gains that edge, under its `launch` rule.
# The generator CLI composes it since #522 (below).
# ---------------------------------------------------------------------------

RULES |= {
    "mu_builder": _rule(
        "kernel_mu.py (#521): the fused dipole kernel, `Target.DIPOLE` -- key "
        "-> IR, `e_fragment.multipole_fragment` inlined once, every "
        "component AtomicAdd-ed by `kernel_jab`'s scatter rule as it forms",
        ("spec", "=ir", "mmd.e_fragment", "one_electron.kernel_s"),
        ao="`one_electron.multipole.multipole_block` is the witness the "
           "kernel is interpreted against, and `ao.pairs.dress` the "
           "prefactor it must not form: importing either shares ancestry "
           "with it (#20)",
        **{"ir.interp":
            "the builder is checked by the interpreter, never built on it"},
        emit="nothing in the produced `Kernel` may be CUDA- or HIP-specific",
        **{"performance.device":
            "the `Kernel` is arch-neutral; the arch enters at emission"},
        reference=_GROUND_TRUTH),
}
RULE_OF |= {
    "one_electron.kernel_mu": "mu_builder",
}
EDGES |= {k: frozenset(v) for k, v in {
    "one_electron.kernel_mu": ("mmd.e_fragment", "ir", "one_electron.kernel_s",
                               "spec"),
}.items()}
EDGES["eri.j_coulomb.launch"] = EDGES["eri.j_coulomb.launch"] | frozenset(
    ("one_electron.multipole",))
# #522: the generator CLI writes the dipole ladder (`--mu-l`), so the driver
# composes the builder, as it does `kernel_sx`.
RULES["driver"] = Rule(RULES["driver"].why + ", and the dipole ladder "
                       "through `kernel_mu`",
                       RULES["driver"].may | frozenset(("one_electron.kernel_mu",)),
                       RULES["driver"].must_not)
EDGES["emit.__main__"] = EDGES["emit.__main__"] | frozenset(("one_electron.kernel_mu",))


def test_the_mu_builder_reaches_neither_its_witness_nor_a_machine() -> None:
    graph = _graph()
    seen: set[str] = set()
    todo = ["one_electron.kernel_mu"]
    while todo:
        for e in graph.get(todo.pop(), set()):
            if e not in seen:
                seen.add(e)
                todo.append(e)
    assert {"mmd.e_fragment", "one_electron.kernel_s"} <= seen
    for banned in (_REF, "ao", *_LEFT_AO, "ir.interp", "emit",
                   "performance.device", "eri.j_coulomb.launch",
                   "one_electron.multipole"):
        hit = sorted(e for e in seen if _under(e, banned))
        assert not hit, f"kernel_mu reaches {hit}"


def test_the_launch_builds_no_dipole_kernel() -> None:
    # #521: the walker rebuilds MU from the host's pieces, never the kernel.
    graph = _graph()
    seen: set[str] = set()
    todo = ["eri.j_coulomb.launch"]
    while todo:
        for e in graph.get(todo.pop(), set()):
            if e not in seen:
                seen.add(e)
                todo.append(e)
    assert "one_electron.multipole" in seen
    assert not any(_under(e, "one_electron.kernel_mu") for e in seen)


# ---------------------------------------------------------------------------
# The HGP one-electron kernels, `Target.S`, `T`, `V` and `DIPOLE` on
# `Engine.HGP` (`one_electron.kernel_hgp`): the key, IR and engine #2's
# recurrences (`hgp.vrr`'s eq 25, `hgp.hrr`'s eq 28, spelled by
# `hgp.recurrence`), nothing of MMD's. Checked in the interpreter against the
# MMD host matrices and libcint, so neither `ao`, `one_electron`'s host
# references, the interpreter, a backend, a card nor `reference/` may be its
# ancestor. The generator CLI composes it (`--hgp-one-e-l`).
# ---------------------------------------------------------------------------

RULES |= {
    "hgp1e_builder": _rule(
        "kernel_hgp.py: the HGP one-electron kernels -- key -> IR, a VRR per "
        "primitive pair (`hgp.vrr` eq 25 at f = 0) and the HRR on contracted "
        "values (`hgp.hrr` eq 28), one thread per contracted shell pair",
        ("spec", "=ir", "hgp"),
        ao="the MMD host matrices (`one_electron.overlap` / `kinetic` / "
           "`potential` / `multipole`) and `ao.pairs.dress` are the witnesses "
           "the kernels are interpreted against: importing either shares "
           "ancestry with them (#20)",
        one_electron="the MMD one-electron kernels and host references are "
                     "the other engine's: this builder names engine #2 only",
        mmd="McMurchie-Davidson is the other engine (#292)",
        plan="the plan layer is MMD machinery keyed on a [JEngine] row an HGP "
             "class does not have",
        **{"ir.interp":
            "the builder is checked by the interpreter, never built on it"},
        emit="nothing in the produced `Kernel` may be CUDA- or HIP-specific",
        **{"performance.device":
            "the `Kernel` is arch-neutral; the arch enters at emission"},
        reference=_GROUND_TRUTH),
}
RULE_OF |= {"one_electron.kernel_hgp": "hgp1e_builder"}
EDGES |= {"one_electron.kernel_hgp": frozenset(
    ("hgp.hrr", "hgp.recurrence", "hgp.vrr", "ir", "spec"))}
RULES["driver"] = Rule(RULES["driver"].why + ", and the HGP one-electron "
                       "ladder through `kernel_hgp`",
                       RULES["driver"].may
                       | frozenset(("one_electron.kernel_hgp",)),
                       RULES["driver"].must_not)
EDGES["emit.__main__"] = EDGES["emit.__main__"] | frozenset(
    ("one_electron.kernel_hgp",))


def test_the_hgp1e_builder_reaches_neither_its_witnesses_nor_mmd() -> None:
    graph = _graph()
    seen: set[str] = set()
    todo = ["one_electron.kernel_hgp"]
    while todo:
        for e in graph.get(todo.pop(), set()):
            if e not in seen:
                seen.add(e)
                todo.append(e)
    assert {"hgp.vrr", "hgp.hrr", "hgp.recurrence"} <= seen
    for banned in (_REF, "ao", *_LEFT_AO, "ir.interp", "emit", "plan", "mmd",
                   "performance.device", "eri", "one_electron"):
        hit = sorted(e for e in seen if _under(e, banned))
        assert not hit, f"kernel_hgp reaches {hit}"


# The generator CLI writes the three-center ladder (`--eri3-l`, #445), so the
# driver composes the builder, as it does the metric's.
RULES["driver"] = Rule(RULES["driver"].why + ", and the three-center ladder "
                       "through `kernel_eri3`",
                       RULES["driver"].may
                       | frozenset(("eri.density_fit.kernel_eri3",)),
                       RULES["driver"].must_not)
EDGES["emit.__main__"] = EDGES["emit.__main__"] | frozenset(
    ("eri.density_fit.kernel_eri3",))


# #402 (milestone 14): `hgp.orbits`, the ERI symmetry orbits and their
# cheapest orientation, under rule "hgp" (package-wide): it ranks members on
# `hgp.hrr` / `hgp.vrr`'s DAGs and reaches nothing else.
EDGES["hgp.orbits"] = frozenset(("hgp.hrr", "hgp.vrr"))


# ---------------------------------------------------------------------------
# #403 (milestone 14): the split HGP build's ordered pair stream,
# `launch_hjk`, as a VALUE beside `launch_f`: every ordered shell pair,
# degree-uniform batches, every ordered batch pair launched, routed to its
# own class or its orbit representative's (`hgp.orbits`), and the J and K
# one-block screens. Its bound is injected (`bound=`), so it reaches no
# reference/; it builds no kernel and evaluates no ERI. It restates the
# density / tau checks and the stable sort rather than borrow `launch`'s or
# `eri.j_coulomb.j`'s privates (#328), so it imports neither.
# ---------------------------------------------------------------------------

RULES |= {
    "hjk_launch": _rule(
        "launch_hjk.py (#403): the split HGP build's ordered pair stream as "
        "a VALUE -- ordered contracted pairs, degree-uniform batches, every "
        "ordered batch pair launched and routed to a kernel class (its own, "
        "or its orbit representative's through `hgp.orbits`), and the two "
        "one-block screens. Its records come from the AO layer's basis, the "
        "routing from `hgp.orbits`; the bound arrives injected (`bound=`)",
        ("ao.shell", "hgp.orbits"),
        reference=_GROUND_TRUTH + "; the bound is injected (`bound=`), as "
                  "in launch_f",
        **{"eri.fock.launch_f":
            "the fused build's stream is a sibling, not a base: its "
                 "privates stay its own (#328)"},
        **{"eri.j_coulomb.launch":
            "the J plan's privates are not borrowed (#328); the stable "
               "sort is restated"},
        plan="the plan layer keys on `total_am` and refuses an HGP class "
             "(milestone 12, pin 11)",
        **{"eri.fock.kernel_f":
            "the staging cap is restated, and a test pins it equal; a "
                 "launch plan does not import a kernel builder"},
        emit="the plan is data: no text is emitted",
        **{"performance.dispatch":
            "nothing measured may reach a launch plan by import (#145)"},
        **{"performance.measured":
            "a launch plan is data, never a toolchain's reading"},
        **{"performance.measured_store":
            "nothing measured may reach a launch plan by import "
                       "(#145)"}),
}
RULE_OF |= {
    "eri.hjk.launch_hjk": "hjk_launch",
}
EDGES |= {k: frozenset(v) for k, v in {
    "eri.hjk.launch_hjk": ("ao.shell", "hgp.orbits"),
}.items()}


def test_the_hjk_pair_stream_reaches_neither_reference_nor_a_machine() -> None:
    # #403, TRANSITIVELY: no chain of imports from `launch_hjk` reaches
    # reference/ (its bound is injected), the plan layer, a backend, the
    # measured layer, the dispatch policy, a kernel builder or launch_f.
    graph = _graph()
    seen: set[str] = set()
    todo = ["eri.hjk.launch_hjk"]
    while todo:
        for e in graph.get(todo.pop(), set()):
            if e not in seen:
                seen.add(e)
                todo.append(e)
    assert "hgp.orbits" in seen
    for banned in (_REF, "plan", "ir.interp", "emit", "eri.j_coulomb.drive",
                   "eri.j_coulomb.staged", "performance.dispatch",
                   "performance.measured", "performance.measured_store",
                   "eri.fock.launch_f",
                   "eri.fock.kernel_f"):
        hit = sorted(e for e in seen if _under(e, banned))
        assert not hit, f"launch_hjk reaches {hit}"


# ---------------------------------------------------------------------------
# #404 (milestone 14): `kernel_hj`, the HGP Coulomb kernel, split -- a builder
# beside `kernel_f`, under `f_builder`'s prohibitions: key -> IR, the HGP
# statements of `hgp.recurrence` over `hgp.vrr` / `hgp.hrr`'s DAGs, the
# orientation from `hgp.orbits`, and `kernel_f`'s packed record layout reused
# as it is. It is interpreted against `eri/hgp_drive.py` (bitwise) and
# `eri/j_coulomb/j.py`'s sweep, so neither the AO layer nor reference/ may be its
# ancestor; and it reads #403's pair stream only as packed data.
# ---------------------------------------------------------------------------

RULES |= {
    "hj_builder": _rule(
        "kernel_hj.py (#404): the HGP J kernel, split -- every ordered "
        "quartet, J_ab += D_cd (ab|cd) by atomic add; the in-kernel K^4 "
        "contraction, VRR / HRR statements from `hgp.recurrence`, the "
        "canonical class mode through `hgp.orbits`, `kernel_f`'s staged "
        "record (`REC`, `MAX_PRIM_PAIRS`) reused, keyed on a `Target.J` "
        "`Engine.HGP` `Spec`",
        ("spec", "=ir", "hgp", "eri.fock.kernel_f"),
        plan=RULES["hgp"].must_not["plan"],
        ao="`ao/hgp_drive.py` (the ERIs) and `ao/j.py` (the J sweep) are the "
           "kernel's witnesses: importing either shares ancestry (#20)",
        **{"ir.interp":
            "the builder is checked by the interpreter, never built on it"},
        emit="nothing in the produced `Kernel` may be CUDA- or HIP-specific",
        **{"performance.device":
            "the `Kernel` is arch-neutral; the arch enters at emission"},
        reference=_GROUND_TRUTH),
}
RULE_OF["eri.hjk.kernel_hj"] = "hj_builder"
EDGES["eri.hjk.kernel_hj"] = frozenset(
    ("hgp.hrr", "hgp.orbits", "hgp.recurrence", "hgp.vrr", "ir", "eri.fock.kernel_f",
     "spec"))


def test_the_hj_builder_reaches_neither_its_witnesses_nor_a_machine() -> None:
    # #404, TRANSITIVELY: no chain of imports from `kernel_hj` reaches the
    # plan layer, the AO layer, reference/, the interpreter, a backend, a
    # card, or a pair stream (`launch_f`, #403's `launch_hjk`).
    graph = _graph()
    seen: set[str] = set()
    todo = ["eri.hjk.kernel_hj"]
    while todo:
        for e in graph.get(todo.pop(), set()):
            if e not in seen:
                seen.add(e)
                todo.append(e)
    assert {"hgp.recurrence", "hgp.orbits", "eri.fock.kernel_f"} <= seen
    for banned in ("plan", _REF, "ao", *_LEFT_AO, "ir.interp", "emit",
                   "performance.device", "eri.fock.launch_f", "eri.hjk.launch_hjk"):
        hit = sorted(e for e in seen if _under(e, banned))
        assert not hit, f"kernel_hj reaches {hit}"


# ---------------------------------------------------------------------------
# #405 (milestone 14): `kernel_hk`, the HGP exchange kernel, split -- the
# sibling of `kernel_hj`, under `hj_builder`'s prohibitions. It imports the
# shared pieces (the nest's scalars, the membership chain, the orientation
# record) from `kernel_hj` rather than copying them, so hj and hk stay one
# kernel with two deposits; it is interpreted against `eri/hgp_drive.py`
# (bitwise) and `eri/k_exchange/k.py`, so neither the AO layer nor reference/ may be its
# ancestor.
# ---------------------------------------------------------------------------

RULES |= {
    "hk_builder": _rule(
        "kernel_hk.py (#405): the HGP K kernel, split -- every ordered "
        "quartet, K_ab += D_cd (ac|bd) by atomic add, `am` in K's Hermite "
        "pairing (la, lc | lb, ld); `kernel_hj`'s nest, staging, scalars and "
        "class modes reused, keyed on a `Target.K` `Engine.HGP` `Spec`",
        ("spec", "=ir", "hgp", "eri.fock.kernel_f", "eri.hjk.kernel_hj"),
        plan=RULES["hgp"].must_not["plan"],
        ao="`ao/hgp_drive.py` (the ERIs) and `ao/k.py` (the K sweep) are the "
           "kernel's witnesses: importing either shares ancestry (#20)",
        **{"ir.interp":
            "the builder is checked by the interpreter, never built on it"},
        emit="nothing in the produced `Kernel` may be CUDA- or HIP-specific",
        **{"performance.device":
            "the `Kernel` is arch-neutral; the arch enters at emission"},
        reference=_GROUND_TRUTH),
}
RULE_OF["eri.hjk.kernel_hk"] = "hk_builder"
EDGES["eri.hjk.kernel_hk"] = frozenset(
    ("hgp.hrr", "hgp.orbits", "hgp.recurrence", "hgp.vrr", "ir", "eri.fock.kernel_f",
     "eri.hjk.kernel_hj", "spec"))


def test_the_hk_builder_reaches_neither_its_witnesses_nor_a_machine() -> None:
    # #405, TRANSITIVELY: no chain of imports from `kernel_hk` reaches the
    # plan layer, the AO layer, reference/, the interpreter, a backend, a
    # card, or a pair stream (`launch_f`, #403's `launch_hjk`).
    graph = _graph()
    seen: set[str] = set()
    todo = ["eri.hjk.kernel_hk"]
    while todo:
        for e in graph.get(todo.pop(), set()):
            if e not in seen:
                seen.add(e)
                todo.append(e)
    assert {"hgp.recurrence", "hgp.orbits", "eri.fock.kernel_f",
            "eri.hjk.kernel_hj"} <= seen
    for banned in ("plan", _REF, "ao", *_LEFT_AO, "ir.interp", "emit",
                   "performance.device", "eri.fock.launch_f", "eri.hjk.launch_hjk"):
        hit = sorted(e for e in seen if _under(e, banned))
        assert not hit, f"kernel_hk reaches {hit}"


# #407 (milestone 14): the generator CLI writes the HGP split J / K behind
# `--hgp-j-l` / `--hgp-k-l` / `--hgp-class` [`--ordered`], so the driver
# composes `kernel_hj` and `kernel_hk` with the backends -- by their entry
# points (the builders, `*_class_spec`, `*_name`, `built_class`), never
# `hgp.orbits` behind them (#292's rule).
RULES["driver"] = Rule(RULES["driver"].why + ", and the HGP split J / K "
                       "through `kernel_hj` / `kernel_hk`",
                       RULES["driver"].may | frozenset(("eri.hjk.kernel_hj",
                                                        "eri.hjk.kernel_hk")),
                       RULES["driver"].must_not)
EDGES["emit.__main__"] = EDGES["emit.__main__"] | frozenset(
    ("eri.hjk.kernel_hj", "eri.hjk.kernel_hk"))


def test_the_generator_reaches_the_hgp_jk_by_entry_point_only() -> None:
    graph = _graph()
    assert ({"eri.hjk.kernel_hj", "eri.hjk.kernel_hk"}
            <= graph["emit.__main__"])
    assert not any(_under(e, "hgp") for e in graph["emit.__main__"])


# ---------------------------------------------------------------------------
# #406 (milestone 14): `walk_hjk`, the split HGP build's ordered pair stream
# WALKED -- `walk_f`'s discipline for `launch_hjk`'s plan and the `kernel_hj`
# / `kernel_hk` kernels. It reads the plan by duck type and must not import
# `launch_hjk`; it rebuilds the records from the AO layer's shells, packs
# through `kernel_f`, checks the routing against `hgp.orbits`' GROUP and the
# builders' own `built_class` / `orientations`, and runs each launch through
# an INJECTED executor (`run=`), so it reaches no interpreter and no
# reference/. Nor may it reach the witnesses it is held to (`eri.j_coulomb.j`,
# `eri.k_exchange.k`,
# `eri.fock.fock`, `eri.eri`, `eri.hgp_drive`): it restates the density contract
# rather than borrow `eri.j_coulomb.j`'s private (#328).
# ---------------------------------------------------------------------------

RULES |= {
    "hjk_walk": _rule(
        "walk_hjk.py (#406): `launch_hjk`'s plan walked with `kernel_hj` / "
        "`kernel_hk`'s kernels -- the plan checked against the basis, the "
        "launch's `Spec` formed from its class (#401's bridge), the records "
        "rebuilt from the shells, every launch run through an injected "
        "executor (`run=`), and every ordered quartet's fate recorded",
        ("spec", "=ir", "ao.shell", "eri.fock.kernel_f", "eri.hjk.kernel_hj",
         "eri.hjk.kernel_hk", "hgp.orbits"),
        **{"eri.hjk.launch_hjk":
            "the walker is independent of the plan builder (m6's "
            "discipline, #406): it reads the plan by duck type"},
        **{"eri.fock.launch_f":
            "the fused build's stream is a sibling, not a base"},
        reference=_GROUND_TRUTH + "; the executor (and its Boys) arrives "
                  "injected (`run=`)",
        **{"ir.interp":
            "the kernel runs through the injected `run=`; the walker "
               "evaluates nothing itself"},
        plan=RULES["hgp"].must_not["plan"],
        emit="the walk interprets; no text is emitted",
        **{"performance.device":
            "the walk runs no card"},
        **{"performance.dispatch":
            "nothing measured may reach a launch plan by import (#145)"},
        **{"performance.measured":
            "a walk is not a toolchain's reading"},
        **{"performance.measured_store":
            "nothing measured may reach a walk by import"}),
}
RULE_OF["eri.hjk.walk_hjk"] = "hjk_walk"
EDGES["eri.hjk.walk_hjk"] = frozenset(
    ("ao.shell", "hgp.orbits", "ir", "eri.fock.kernel_f", "eri.hjk.kernel_hj",
     "eri.hjk.kernel_hk", "spec"))


def test_the_hjk_walker_reaches_neither_its_plan_builder_nor_its_witness(
) -> None:
    # #406, TRANSITIVELY: no chain of imports from `walk_hjk` reaches the
    # plan builder, reference/, the interpreter, a backend, the dispatch
    # policy, or the witnesses the walk is held to.
    graph = _graph()
    seen: set[str] = set()
    todo = ["eri.hjk.walk_hjk"]
    while todo:
        for e in graph.get(todo.pop(), set()):
            if e not in seen:
                seen.add(e)
                todo.append(e)
    assert {"eri.hjk.kernel_hj", "eri.hjk.kernel_hk", "eri.fock.kernel_f"} <= seen
    for banned in ("eri.hjk.launch_hjk", "eri.fock.launch_f",
                   "eri.j_coulomb.launch", _REF, "ir.interp", "emit",
                   "performance.device", "performance.dispatch",
                   "performance.measured", "eri.j_coulomb.j", "eri.k_exchange.k",
                   "eri.fock.fock", "eri.eri", "eri.hgp_drive", "engine",
                   "eri.fock.walk_f"):
        hit = sorted(e for e in seen if _under(e, banned))
        assert not hit, f"walk_hjk reaches {hit}"


# #406: the `Engine` protocol widens by `j` and `k` (both engines build a J
# and a K kernel since milestone 14), so `engine` names each engine's split
# builders by their entry points: MMD's `kernel_k`, HGP's `kernel_hj` and
# `kernel_hk` -- never the machinery behind them (`hgp/`, `plan/`).
RULES["engine"] = Rule(RULES["engine"].why + ", and since #406 `j` / `k`: "
                       "the split J / K builders `kernel_k`, `kernel_hj` and "
                       "`kernel_hk`, by their entry points",
                       RULES["engine"].may | frozenset((
                           "eri.k_exchange.kernel_k", "eri.hjk.kernel_hj",
                           "eri.hjk.kernel_hk")),
                       RULES["engine"].must_not)
EDGES["engine"] = EDGES["engine"] | frozenset(("eri.k_exchange.kernel_k",
                                               "eri.hjk.kernel_hj",
                                               "eri.hjk.kernel_hk"))


# ---------------------------------------------------------------------------
# #481: the block exchange kernel (opt-UM's mapping, one block per K_AB) and
# its launch plan, siblings of `kernel_k` and `launch_k`. The builder shares
# `kernel_k`'s per-pair body and the K seams' default hooks by import, and
# keeps `k_builder`'s prohibitions: `eri.k_exchange.k` and the walk are its witnesses.
# The plan is `launch_k.k_launches` regrouped, under `k_launch`'s
# prohibitions; the builder arrives injected (`build=`).
# ---------------------------------------------------------------------------

RULES |= {
    "kblock_builder": _rule(
        "kernel_kblock.py (#481): the exchange kernel on opt-UM's mapping, "
        "one block per contracted K_AB block -- `kernel_k`'s per-pair body "
        "(`kernel_k.ket_body`) and the K seams' default hooks in another "
        "loop nest, keyed on a `Target.K` `Spec`",
        ("spec", "=ir", "mmd.kernel", "eri.k_exchange.kernel_k",
         "eri.k_exchange.levers"),
        **RULES["k_builder"].must_not,
        **{"eri.k_exchange.launch_k":
            "a launch plan is the kernel's consumer, never its ancestor"},
        **{"eri.k_exchange.launch_kblock":
            "a launch plan is the kernel's consumer, never its "
            "ancestor"}),
    "kblock_launch": _rule(
        "launch_kblock.py (#481): the block kernel's launch plan as a VALUE "
        "-- `launch_k.k_launches`' records regrouped by first shell into "
        "one block per (a, b) -- and its walk in Python on ao.k's staged "
        "arithmetic; the bound and the builder arrive injected",
        ("spec", "=ir", "ao", "mmd.hermite", "eri.launch_common",
         "eri.k_exchange.launch_k"),
        **{k: v for k, v in RULES["k_launch"].must_not.items()
           if k not in ("mmd.kernel", "ao")},
        **{"mmd.kernel":
            "the builders arrive injected as `build=`: this plan names a "
               "class's `Spec`, it does not build it"},
        **{"eri.k_exchange.kernel_k":
            "the builders arrive injected as `build=`"},
        **{"eri.k_exchange.kernel_kblock":
            "the builders arrive injected as `build=`"}),
}
RULE_OF |= {
    "eri.k_exchange.kernel_kblock": "kblock_builder",
    "eri.k_exchange.launch_kblock": "kblock_launch",
}
EDGES |= {k: frozenset(v) for k, v in {
    "eri.k_exchange.kernel_kblock": ("ir", "eri.k_exchange.levers.seams",
                                     "mmd.kernel", "eri.k_exchange.kernel_k",
                                     "spec"),
    "eri.k_exchange.launch_kblock": ("ao.density", "eri.k_exchange.k",
                                     "ao.shell", "ir", "eri.launch_common",
                                     "eri.k_exchange.launch_k", "mmd.hermite",
                                     "spec"),
}.items()}

# #548: the block kernel split per column / element with a density stack, a
# sibling of `kernel_kblock` under `kblock_builder`'s prohibitions; it builds
# on the block kernel's parameter list and refusals by import.
RULES |= {
    "kblock_split_builder": _rule(
        "kernel_kblock_split.py (#548): `kernel_kblock`'s kernel with its "
        "K_AB accumulators split per column or per element through "
        "`KHooks.keep`, and a density stack",
        ("spec", "=ir", "mmd.kernel", "eri.k_exchange.kernel_k",
         "eri.k_exchange.kernel_kblock", "eri.k_exchange.levers"),
        **RULES["kblock_builder"].must_not),
}
RULE_OF["eri.k_exchange.kernel_kblock_split"] = "kblock_split_builder"
EDGES["eri.k_exchange.kernel_kblock_split"] = frozenset((
    "ir", "eri.k_exchange.levers.seams", "eri.k_exchange.levers.split",
    "mmd.kernel", "eri.k_exchange.kernel_k", "eri.k_exchange.kernel_kblock",
    "spec"))

# #571: the block kernel with E from global memory and the contraction
# rolled, a sibling of `kernel_kblock` under `kblock_builder`'s prohibitions;
# it shares the block kernel's refusals, `kernel_k`'s per-pair body and the
# K seams' hooks by import, and reads E's structural pattern off
# `e_fragment` and `plan.targets` (the VALUES are the host's,
# `launch_kblock.e_table`).
RULES |= {
    "kblock_rolled_builder": _rule(
        "kernel_kblock_rolled.py (#571): `kernel_kblock`'s mapping with "
        "E^ac, E^bd from global memory and the contraction emitted as "
        "loops over class tables",
        ("spec", "=ir", "ir.passes", "plan", "mmd.kernel", "mmd.recurrence",
         "mmd.e_fragment", "eri.k_exchange.kernel_k",
         "eri.k_exchange.kernel_kblock", "eri.k_exchange.levers"),
        **RULES["kblock_builder"].must_not),
}
RULE_OF["eri.k_exchange.kernel_kblock_rolled"] = "kblock_rolled_builder"
# #576: `ir.passes.transpose`, the opt-in `Ebd` relayout
EDGES["eri.k_exchange.kernel_kblock_rolled"] = frozenset((
    "ir", "ir.passes", "eri.k_exchange.levers.seams", "mmd.e_fragment", "mmd.kernel",
    "mmd.recurrence", "plan.targets", "eri.k_exchange.kernel_k",
    "eri.k_exchange.kernel_kblock", "spec"))


def test_the_block_k_modules_reach_neither_witness_nor_machine() -> None:
    # #481, TRANSITIVELY: the builder reaches no `ao/`, reference/, the
    # interpreter, a backend, a card or a launch plan; the plan reaches no
    # reference/, interpreter, backend, measured layer or kernel builder.
    graph = _graph()

    def reach(m: str) -> set[str]:
        seen: set[str] = set()
        todo = [m]
        while todo:
            for e in graph.get(todo.pop(), set()):
                if e not in seen:
                    seen.add(e)
                    todo.append(e)
        return seen

    for root, banned in (
            ("eri.k_exchange.kernel_kblock",
             (_REF, "ao", *_LEFT_AO, "ir.interp", "emit",
              "performance.device", "eri.j_coulomb.launch", "eri.k_exchange.launch_k",
              "eri.k_exchange.launch_kblock")),
            ("eri.k_exchange.kernel_kblock_rolled",
             (_REF, "ao", *_LEFT_AO, "ir.interp", "emit",
              "performance.device", "eri.j_coulomb.launch", "eri.k_exchange.launch_k",
              "eri.k_exchange.launch_kblock")),
            ("eri.k_exchange.kernel_kblock_split",
             (_REF, "ao", *_LEFT_AO, "ir.interp", "emit",
              "performance.device", "eri.j_coulomb.launch", "eri.k_exchange.launch_k",
              "eri.k_exchange.launch_kblock")),
            ("eri.k_exchange.launch_kblock",
             (_REF, "ir.interp", "emit", "eri.j_coulomb.drive",
              "eri.j_coulomb.staged", "performance.dispatch",
              "performance.measured",
              "performance.measured_store", "eri.k_exchange.kernel_k",
              "eri.k_exchange.kernel_kblock"))):
        seen = reach(root)
        hit = sorted(e for e in seen if any(_under(e, b) for b in banned))
        assert not hit, f"{root} reaches {hit}"


# ---------------------------------------------------------------------------
# #504 (the `launch` half of #328): what the launch plans share -- `PairRec`,
# the stable descending sort, the bound's value check and the batch
# admission -- out of `launch` into `launch_common`, so that `launch_k`,
# `launch_kblock`, `launch_f` and `eri.j_coulomb.staged` import no `_`-prefixed name
# from `launch`. Its rule is NO WIDER than `launch`'s: a subset of its `may`
# (no kernel, no IR, no AO layer) and every one of its prohibitions, plus
# the launch plans themselves, which import it.
# ---------------------------------------------------------------------------

RULES |= {
    "launch_common": _rule(
        "launch_common.py (#504): the pieces the launch plans share. It asks "
        "the plan which batch counts a class admits and names the J class's "
        "`Spec`; nothing else",
        ("spec", "plan"),
        **RULES["launch"].must_not,
        **{"eri.j_coulomb.launch":
            "`launch` imports this module; the reverse is a cycle"},
        **{"eri.k_exchange.launch_k":
            "a launch plan imports this module, never the reverse"},
        **{"eri.k_exchange.launch_kblock":
            "a launch plan imports this module, never the reverse"},
        **{"eri.fock.launch_f":
            "a launch plan imports this module, never the reverse"},
        **{"mmd.kernel":
            "no kernel is built here: the builders are the plans' "
               "business"},
        **{"=ir": "the shared pieces carry no `Kernel`"},
        ao="the records are the plans' to build from the AO layer; the "
           "shared pieces need none of it"),
}


def test_launch_common_is_no_wider_than_launch() -> None:
    # #504's acceptance: the shared module's rule admits nothing `launch`'s
    # does not, over every module of the tree.
    common, launch = RULES["launch_common"], RULES["launch"]
    assert common.may <= launch.may
    assert set(launch.must_not) <= set(common.must_not)
    rel = effective_relation()
    assert set(rel["eri.launch_common"]) <= (
        set(rel["eri.j_coulomb.launch"]) | {"eri.j_coulomb.launch"})
    assert "eri.j_coulomb.launch" not in rel["eri.launch_common"]


# ---------------------------------------------------------------------------
# #508: the one-electron family moved into `one_electron/` (the host
# references from `ao/`, the kernels from the top level), each module keeping
# its rule. The host references keep the `ao` rule, but no longer sit under
# the `ao` prefix: every rule that says `ao` in its `may` or its `must_not`
# names them explicitly too, so no rule's reach changes. The package marker
# is the one new module, and imports nothing.
#
# #509: the DF integrals moved into `eri/density_fit/` the same way; the four
# that left `ao/` (`_DF_HOST`) join the same pass through `_LEFT_AO`, and the
# package marker `eri.density_fit` is the one new module.
#
# #510: the shared ERI layer moved into `eri/`; the three host modules that
# left `ao/` (`_ERI_HOST`) join the same pass through `_LEFT_AO`. No new
# package (`eri/__init__.py` came with #514).
#
# #513: the fused Fock build moved into `eri/fock/` (`eri/fock/fock.py`, kernel_f,
# kernel_f_scatter, launch_f, walk_f, and `eri/fock/levers/` as `eri/fock/levers/`),
# each module keeping its rule; `eri/fock/fock.py` (`_FOCK_HOST`) joins the same
# pass through `_LEFT_AO`, and the package marker `eri.fock` is the one new
# module.
# ---------------------------------------------------------------------------

for _rn, _r in list(RULES.items()):
    _not = dict(_r.must_not)
    if "ao" in _not:
        _not |= {m: _not["ao"] for m in _LEFT_AO if m not in _not}
    _may = _r.may | frozenset(_LEFT_AO) if "ao" in _r.may else _r.may
    RULES[_rn] = Rule(_r.why, _may, _not)
del _rn, _r, _not, _may

RULES |= {
    "one_electron_package": _rule(
        "one_electron/__init__.py (#508): the one-electron family's package "
        "marker, a docstring and no code",
        (),
        reference=_GROUND_TRUTH),
}
RULE_OF["one_electron"] = "one_electron_package"
EDGES["one_electron"] = frozenset()

RULES |= {
    "eri_density_fit_package": _rule(
        "eri/density_fit/__init__.py (#509): the DF integrals' package "
        "marker, a docstring and no code",
        (),
        reference=_GROUND_TRUTH),
}
RULE_OF["eri.density_fit"] = "eri_density_fit_package"
EDGES["eri.density_fit"] = frozenset()

RULES |= {
    "eri_fock_package": _rule(
        "eri/fock/__init__.py (#513): the fused Fock build's package "
        "marker, a docstring and no code",
        (),
        reference=_GROUND_TRUTH),
}
RULE_OF["eri.fock"] = "eri_fock_package"
EDGES["eri.fock"] = frozenset()


# ---------------------------------------------------------------------------
# #502: a module move must leave the allowed-import relation unchanged
# ---------------------------------------------------------------------------
#
# WHY. Every rule above matches by PREFIX (`_under`), so moving a module can
# silently widen one: when `ao/` shrinks to `shell`/`pairs`, a builder's "off
# `ao`" no longer keeps it off the host references that left, and when `ir/__init__.py`
# becomes the `ir/` package, `may=("ir", ...)` starts admitting `ir.interp`.
# `test_no_import_outside_its_rule` stays green through both. What catches it
# is the EFFECTIVE relation: for every ordered pair of modules (importer,
# target) under src/felizjueves -- `reference/` included -- whether the
# importer's rule allows the import (some `may` prefix covers the target and
# no `must_not` prefix does). It is recomputed from RULES / RULE_OF / EDGES
# (EDGES' keys join RULE_OF's to make the module set) and compared with a
# tracked snapshot carried through every rename landed since.
#
# THE TWO FILES.
#
# - test/layering_relation.json, the snapshot (written, never hand-edited):
#     {"renames_applied": N, "allowed": {importer: [target, ...], ...}}
#   One key per module (the root package is `__init__`), each value the
#   sorted list of modules it may import; every pair not listed is forbidden.
#   `renames_applied` is how many maps of the renames file the snapshot was
#   written AFTER, so only the maps past it are replayed.
#
# - test/layering_renames.json, the moves, a JSON list in landing order:
#     [{"old.dotted": "new.dotted", ...}, ...]
#   One object per move PR, mapping each moved module's old name to its new
#   one (names relative to `felizjueves`, EXACT modules, not prefixes: a
#   package move lists every module in it, the package's own `__init__`
#   under the package's name). A codemod appends one object and touches
#   nothing else. Every old name must exist in the relation at that point,
#   and no two modules may land on one name.
#
# WHAT A PR DOES.
#
# - A pure MOVE appends its map to layering_renames.json and edits RULES /
#   RULE_OF / EDGES (with `"=x"` exact prefixes where a prefix would now
#   cover more) until `test_a_move_leaves_the_relation_unchanged` passes.
#   It does NOT regenerate the snapshot: the passing test is the proof that
#   the move changed no permission.
# - A PR that ADDS a module (or removes one, or changes a permission on
#   purpose) regenerates the snapshot, after appending its own map first if
#   it also moves something, and says in its description that the relation
#   changed and why:
#
#       PYTHONPATH=src uv run python test/test_layering.py --write
#
#   That records the relation of the current rules with `renames_applied`
#   set to the length of the renames file. The diff of layering_relation.json
#   is then the change of permissions, and is what review reads.

RELATION = Path(__file__).resolve().parent / "layering_relation.json"
RENAMES = Path(__file__).resolve().parent / "layering_renames.json"
_REGEN = "PYTHONPATH=src uv run python test/test_layering.py --write"


def allowed_by(rule: Rule, target: str) -> bool:
    """Whether `rule` lets its module import `target`, exactly as
    `test_no_import_outside_its_rule` decides it."""
    if any(_under(target, p) for p in rule.must_not):
        return False
    return any(_under(target, p) for p in rule.may)


def effective_relation(rules: dict[str, Rule] | None = None,
                       rule_of: dict[str, str] | None = None,
                       edges: dict[str, frozenset[str]] | None = None
                       ) -> dict[str, list[str]]:
    """Every module's sorted list of the modules its rule allows it to import.

    The module set is RULE_OF's keys with EDGES' (equal on a passing tree,
    `test_every_module_has_a_rule`); a module never allows itself.
    """
    rules = RULES if rules is None else rules
    rule_of = RULE_OF if rule_of is None else rule_of
    edges = EDGES if edges is None else edges
    mods = sorted(set(rule_of) | set(edges))
    return {m: [t for t in mods if t != m and allowed_by(rules[rule_of[m]], t)]
            for m in mods}


def apply_renames(allowed: dict[str, list[str]],
                  maps: list[dict[str, str]]) -> dict[str, list[str]]:
    """`allowed` with each map applied in order to importers and targets."""
    for i, rename in enumerate(maps):
        missing = sorted(set(rename) - set(allowed))
        assert not missing, (f"rename map {i} moves modules the relation does "
                             f"not have: {missing}")

        def new(m: str, rename: dict[str, str] = rename) -> str:
            return rename.get(m, m)

        names = [new(m) for m in allowed]
        clash = sorted({n for n in names if names.count(n) > 1})
        assert not clash, f"rename map {i} lands two modules on {clash}"
        allowed = {new(m): sorted(new(t) for t in ts)
                   for m, ts in allowed.items()}
    return dict(sorted(allowed.items()))


def _load_renames() -> list[dict[str, str]]:
    maps = json.loads(RENAMES.read_text())
    assert isinstance(maps, list) and all(
        isinstance(m, dict) and all(isinstance(k, str) and isinstance(v, str)
                                    for k, v in m.items()) for m in maps), (
        f"{RENAMES.name} must be a JSON list of {{old: new}} objects")
    return maps


def _diff(want: dict[str, list[str]], got: dict[str, list[str]]) -> str:
    lines = []
    for m in sorted(set(want) - set(got)):
        lines.append(f"module gone: {m}")
    for m in sorted(set(got) - set(want)):
        lines.append(f"module new: {m}")
    for m in sorted(set(want) & set(got)):
        w, g = set(want[m]), set(got[m])
        if g - w:
            lines.append(f"{m} now MAY import {sorted(g - w)}")
        if w - g:
            lines.append(f"{m} may no longer import {sorted(w - g)}")
    return "\n".join(lines)


def test_a_move_leaves_the_relation_unchanged() -> None:
    snap = json.loads(RELATION.read_text())
    maps = _load_renames()
    done = snap["renames_applied"]
    assert 0 <= done <= len(maps), (
        f"the snapshot says {done} renames were applied, the file has "
        f"{len(maps)}")
    want = apply_renames(snap["allowed"], maps[done:])
    got = effective_relation()
    assert want == got, (
        "the allowed-import relation changed (snapshot carried through "
        f"{len(maps) - done} rename map(s) vs. the current rules):\n"
        f"{_diff(want, got)}\nA move must not change it: fix the rules "
        "(an exact '=x' prefix where a prefix now covers more). If the change "
        f"is intended, regenerate with `{_REGEN}` and say so in the PR.")


def test_the_relation_check_can_fail() -> None:
    # Widening one rule's `may` by a prefix moves the relation ...
    rules = dict(RULES)
    r = rules[RULE_OF["eri.j_coulomb.kernel_jab"]]
    rules[RULE_OF["eri.j_coulomb.kernel_jab"]] = Rule(r.why, r.may | {"plan"},
                                                      r.must_not)
    base = effective_relation()
    wide = effective_relation(rules=rules)
    assert base != wide and "plan.dag" in set(wide["eri.j_coulomb.kernel_jab"]) - set(
        base["eri.j_coulomb.kernel_jab"])
    # ... a rename carries the snapshot to the moved names ...
    moved = apply_renames(base, [{"ir": "ir.core", "ir.interp": "ir.check"}])
    assert "ir.check" in moved and "ir.interp" not in moved
    assert moved["eri.j_coulomb.kernel_jab"] == sorted(
        {"ir.core" if t == "ir" else t for t in base["eri.j_coulomb.kernel_jab"]})
    # ... and an exact prefix keeps `ir` from covering what moved under it.
    assert _under("ir.interp", "ir") and not _under("ir.interp", "=ir")
    assert _under("ir", "=ir") and not _under("irx", "ir")


def test_a_rename_map_must_name_real_modules() -> None:
    base = effective_relation()
    for bad in ({"no_such_module": "x"}, {"ir": "ir.interp"}):
        try:
            apply_renames(base, [bad])
        except AssertionError:
            continue
        raise AssertionError(f"accepted a bad rename map {bad}")


def write_relation() -> None:
    doc = {"renames_applied": len(_load_renames()),
           "allowed": effective_relation()}
    RELATION.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")


# ---------------------------------------------------------------------------
# The analytic nuclear gradients by MMD (`felizjueves.gradient`): the host
# references on the AO layer, and three builders -- `kernel_g1e` (S, T, V
# at d1), `kernel_gjab` (JAB at d1, the Coulomb energy's bra derivative) and
# `kernel_gk` (K at d1, the exchange energy's) -- each checked against
# `gradient.host` in the interpreter, so none may be its ancestor, nor
# `reference/`. The generator CLI writes their ladders (`--grad-l`,
# `--grad-k-l`).
# ---------------------------------------------------------------------------

_NO_MACHINE = {
    "ir.interp": "the builder is checked by the interpreter, never built on it",
    "emit": "nothing in the produced `Kernel` may be CUDA- or HIP-specific",
    "performance.device":
        "the `Kernel` is arch-neutral; the arch enters at emission",
}
_GRAD_WITNESS = ("`gradient.host` is the witness the kernel is interpreted "
                 "against and `ao` the layer it reads: importing either "
                 "shares ancestry with it (#20)")
RULES |= {
    "gradient_package": _rule(
        "gradient/__init__.py: the gradient package's marker, a docstring "
        "and no code", (), reference=_GROUND_TRUTH),
    "gradient_host": _rule(
        "gradient/host.py: the contracted nuclear gradients of S, T, V, "
        "E_J and E_K on the AO layer -- the d1 kernels' witness -- from the undressed "
        "E (`mmd.hermite`), the kinetic shift and nucleus type of the "
        "one-electron references, the Hermite moments of the multipole "
        "reference (`one_electron.multipole`), and the J chain's kets "
        "(`ao.density`); `[t]^(0)` and `[p|q]` injected",
        ("ao", "mmd.hermite", "one_electron.kinetic",
         "one_electron.potential", "one_electron.multipole"),
        reference=_GROUND_TRUTH,
        **{"=ir": "a host reference is arithmetic, not instructions",
           "plan": "the reference recurses directly; the plan is what the "
                   "kernels it checks are built on",
           "gradient.kernel_g1e": "the kernel is what this module checks",
           "gradient.kernel_gmu": "the kernel is what this module checks",
           "gradient.kernel_gjab": "the kernel is what this module checks",
           "gradient.kernel_gk": "the kernel is what this module checks",
           "gradient.kernel_ghj": "the kernel is what this module checks",
           "gradient.kernel_ghk": "the kernel is what this module checks"}),
    "g1e_builder": _rule(
        "kernel_g1e.py: the S, T and V gradient kernels -- key -> IR, the "
        "per-axis `E` tables inlined (`e_fragment`), `V`'s `[t]^(0)` by the "
        "plan layer one order up (`kernel_v.v_plan`, `recurrence`)",
        ("spec", "=ir", "mmd.e_fragment", "mmd.recurrence", "plan",
         "one_electron.kernel_v"),
        ao=_GRAD_WITNESS, gradient=_GRAD_WITNESS, reference=_GROUND_TRUTH,
        **_NO_MACHINE),
    "gjab_builder": _rule(
        "kernel_gjab.py: the Coulomb-energy gradient kernel -- key -> IR, "
        "`kernel_g1e`'s record head, weights and Hermite densities reused",
        ("spec", "=ir", "plan", "gradient.kernel_g1e"),
        ao=_GRAD_WITNESS, **{"gradient.host": _GRAD_WITNESS},
        reference=_GROUND_TRUTH, **_NO_MACHINE),
    "gk_builder": _rule(
        "kernel_gk.py: the exchange-energy gradient kernel -- key -> IR, "
        "the K class's plan one bra order up (`kernel_k.k_class_spec`, "
        "`mmd.kernel.builder_plan`, `recurrence`), the K seams' fragment "
        "bindings, the per-axis `E` tables (`e_fragment`) and "
        "`kernel_g1e`'s table reader",
        ("spec", "=ir", "plan", "mmd.e_fragment", "mmd.recurrence",
         "mmd.kernel", "eri.k_exchange.kernel_k",
         "eri.k_exchange.levers.seams", "gradient.kernel_g1e"),
        ao=_GRAD_WITNESS, **{"gradient.host": _GRAD_WITNESS},
        reference=_GROUND_TRUTH, **_NO_MACHINE),
    "ghj_builder": _rule(
        "kernel_ghj.py: the Coulomb-energy gradient on the HGP recurrence "
        "-- key -> IR, one VRR into three contractions and up to four HRRs "
        "(`hgp.recurrence` over `hgp.vrr` / `hgp.hrr`), `kernel_hj`'s nest "
        "pieces and `kernel_f`'s staged record reused",
        ("spec", "=ir", "hgp", "eri.fock.kernel_f", "eri.hjk.kernel_hj"),
        plan=RULES["hgp"].must_not["plan"],
        ao=_GRAD_WITNESS, **{"gradient.host": _GRAD_WITNESS},
        reference=_GROUND_TRUTH, **_NO_MACHINE),
    "ghk_builder": _rule(
        "kernel_ghk.py: the exchange-energy gradient on the HGP recurrence "
        "-- key -> IR, `kernel_hj`'s nest, staging and quartet scalars, one "
        "VRR and the raised / lowered bra classes' HRRs (`hgp`)",
        ("spec", "=ir", "hgp", "eri.fock.kernel_f", "eri.hjk.kernel_hj"),
        plan=RULES["hgp"].must_not["plan"],
        ao=_GRAD_WITNESS, **{"gradient.host": _GRAD_WITNESS},
        reference=_GROUND_TRUTH, **_NO_MACHINE),
}
RULE_OF |= {
    "gradient": "gradient_package",
    "gradient.host": "gradient_host",
    "gradient.kernel_ghj": "ghj_builder",
    "gradient.kernel_g1e": "g1e_builder",
    "gradient.kernel_gjab": "gjab_builder",
    "gradient.kernel_gk": "gk_builder",
    "gradient.kernel_ghk": "ghk_builder",
}
EDGES |= {k: frozenset(v) for k, v in {
    "gradient": (),
    "gradient.host": ("ao.density", "ao.pairs", "ao.shell", "mmd.hermite",
                      "one_electron.kinetic", "one_electron.multipole",
                      "one_electron.potential"),
    "gradient.kernel_g1e": ("ir", "mmd.e_fragment", "mmd.recurrence",
                            "one_electron.kernel_v", "plan.targets", "spec"),
    "gradient.kernel_gjab": ("gradient.kernel_g1e", "ir", "plan.targets",
                             "spec"),
    "gradient.kernel_ghj": ("eri.fock.kernel_f", "eri.hjk.kernel_hj",
                            "hgp.hrr", "hgp.recurrence", "hgp.vrr", "ir",
                            "spec"),
    "gradient.kernel_gk": ("eri.k_exchange.kernel_k",
                           "eri.k_exchange.levers.seams",
                           "gradient.kernel_g1e", "ir", "mmd.e_fragment",
                           "mmd.kernel", "mmd.recurrence", "plan.schedule",
                           "plan.targets", "spec"),
    "gradient.kernel_ghk": ("eri.fock.kernel_f", "eri.hjk.kernel_hj",
                            "hgp.hrr", "hgp.recurrence", "hgp.vrr", "ir",
                            "spec"),
}.items()}
_GRAD_BUILDERS = ("gradient.kernel_g1e", "gradient.kernel_gjab",
                  "gradient.kernel_gk")
RULES["driver"] = Rule(RULES["driver"].why + ", and the gradient ladder "
                       "through `kernel_g1e`, `kernel_gjab`, `kernel_gk`, "
                       "`kernel_ghk`",
                       RULES["driver"].may | frozenset(_GRAD_BUILDERS)
                       | {"gradient.kernel_ghk"},
                       RULES["driver"].must_not)
EDGES["emit.__main__"] = (EDGES["emit.__main__"] | frozenset(_GRAD_BUILDERS)
                          | {"gradient.kernel_ghk"})

# #565: the RHF gradient assembled (`gradient.rhf`, its runners injected)
# and the interpreted runners (`gradient.interpreted`, the J chain's
# interpreted `[p|q]` through `eri.j_coulomb.drive`, as that module's own
# chain). Neither emits; the assembly knows no kernel, and no builder
# reaches either (the builders' transitive check, below, bans `ir.interp`).
RULES |= {
    "grad_rhf": _rule(
        "gradient/rhf.py: dE_RHF/dR assembled from injected per-term "
        "runners -- the signs and the half, the fixed-order total, `V_nn^x` "
        "and the host references as one set of runners (`gradient.host`)",
        ("ao.pairs", "ao.shell", "gradient.host", "one_electron.potential"),
        reference=_GROUND_TRUTH,
        **{"=ir": "the assembly adds terms; it builds no instructions",
           "gradient.kernel_g1e": "the kernels arrive as injected runners",
           "gradient.kernel_gjab": "the kernels arrive as injected runners",
           "gradient.kernel_gk": "the kernels arrive as injected runners"},
        **_NO_MACHINE),
    "grad_interpreted": _rule(
        "gradient/interpreted.py: the d1 kernels as `gradient.rhf` runners, "
        "run in `ir.interp` -- the builders, `gradient.host`'s records and "
        "kets, the J chain's interpreted `[p|q]` (`eri.j_coulomb.drive`), "
        "the HGP J gradient's packed records (`eri.hjk.walk_hjk`, "
        "`eri.fock.kernel_f`); Boys injected",
        ("ao.shell", "spec", "ir", "mmd.hermite", "one_electron.potential",
         "eri.j_coulomb.drive", "eri.hjk.walk_hjk", "eri.fock.kernel_f",
         "gradient"),
        reference=_GROUND_TRUTH,
        emit="interpreted, never emitted: no card, no compiler",
        **{"performance.device": "no card is reached"}),
}
RULE_OF |= {
    "gradient.rhf": "grad_rhf",
    "gradient.interpreted": "grad_interpreted",
}
EDGES |= {k: frozenset(v) for k, v in {
    "gradient.rhf": ("ao.pairs", "ao.shell", "gradient.host",
                     "one_electron.potential"),
    "gradient.interpreted": ("ao.shell", "eri.fock.kernel_f",
                             "eri.hjk.walk_hjk", "eri.j_coulomb.drive",
                             "gradient.host", "gradient.kernel_g1e",
                             "gradient.kernel_ghj",
                             "gradient.kernel_gjab", "gradient.kernel_gk",
                             "gradient.rhf", "ir", "ir.interp",
                             "mmd.hermite", "one_electron.potential", "spec"),
}.items()}


# The nuclear-attraction gradient on the HGP engine (`gradient.kernel_ghv`,
# `V` at d1 on `Engine.HGP`): `kernel_hgp`'s VRR, tables and HRR, nothing of
# MMD's. Checked in the interpreter against `gradient.host` and PySCF, so
# neither `ao`, the host references, the interpreter, a backend, a card,
# MMD nor `reference/` may be its ancestor. The generator CLI composes it
# (`--grad-hgp-l`).
RULES |= {
    "ghv_builder": _rule(
        "kernel_ghv.py: the HGP V gradient kernel -- key -> IR, a VRR per "
        "primitive pair per nucleus (`hgp.vrr` eq 25 at f = 0), three "
        "contracted tables and their HRRs (`hgp.hrr` eq 28) through "
        "`kernel_hgp`'s table builders",
        ("spec", "=ir", "hgp", "=one_electron.kernel_hgp"),
        ao=_GRAD_WITNESS, gradient=_GRAD_WITNESS,
        mmd="McMurchie-Davidson is the other engine (#292); the weight rule "
            "of `kernel_g1e` is restated, not imported",
        plan="the plan layer is MMD machinery keyed on a [JEngine] row an "
             "HGP class does not have",
        reference=_GROUND_TRUTH, **_NO_MACHINE),
}
RULE_OF["gradient.kernel_ghv"] = "ghv_builder"
EDGES["gradient.kernel_ghv"] = frozenset(
    ("hgp.hrr", "hgp.recurrence", "hgp.vrr", "ir",
     "one_electron.kernel_hgp", "spec"))
RULES["driver"] = Rule(RULES["driver"].why + ", and the HGP V gradient "
                       "ladder through `kernel_ghv`",
                       RULES["driver"].may
                       | frozenset(("gradient.kernel_ghv",)),
                       RULES["driver"].must_not)
EDGES["emit.__main__"] = EDGES["emit.__main__"] | frozenset(
    ("gradient.kernel_ghv",))


def test_the_ghv_builder_reaches_neither_its_witnesses_nor_mmd() -> None:
    graph = _graph()
    seen: set[str] = set()
    todo = ["gradient.kernel_ghv"]
    while todo:
        for e in graph.get(todo.pop(), set()):
            if e not in seen:
                seen.add(e)
                todo.append(e)
    assert {"hgp.vrr", "hgp.hrr", "one_electron.kernel_hgp"} <= seen
    for banned in (_REF, "ao", *_LEFT_AO, "ir.interp", "emit", "plan", "mmd",
                   "performance.device", "eri", "gradient.host"):
        hit = sorted(e for e in seen if _under(e, banned))
        assert not hit, f"kernel_ghv reaches {hit}"


# The one-electron gradients on the Rys engine (`gradient.kernel_rys_grad`,
# `S`, `T` and `V` at d1 on `Engine.RYS`): `kernel_rys`'s Rys factorisation
# per primitive pair (its 1D tables, `rys.roots`' rule, `rys.recurrence`'s
# root loop) filling the HGP twins' skeletons (`kernel_hgs` / `kernel_hgt` /
# `kernel_ghv`'s `assemble`). Checked in the interpreter against
# `gradient.host`, the HGP twins and PySCF, so neither `ao`, the host
# references, the interpreter, a backend, a card nor `reference/` may be its
# ancestor. The generator CLI composes it (`--rys-grad-l`).
RULES |= {
    "rys_grad_builder": _rule(
        "kernel_rys_grad.py: the Rys one-electron gradient kernels -- key -> "
        "IR, the Rys factorisation per primitive pair into the HGP twins' "
        "weighted contracted tables, HRRs and scatter",
        ("spec", "=ir", "hgp.vrr", "=rys.roots", "=rys.recurrence",
         "=one_electron.kernel_hgp", "=one_electron.kernel_rys",
         "=gradient.kernel_hgs",
         "=gradient.kernel_hgt", "=gradient.kernel_ghv"),
        ao=_GRAD_WITNESS, **{"gradient.host": _GRAD_WITNESS},
        **{m: "the one-electron host references are the witnesses"
           for m in _ONE_E_HOST},
        plan="the plan layer is MMD machinery keyed on a [JEngine] row a Rys "
             "class does not have",
        reference=_GROUND_TRUTH, **_NO_MACHINE),
}
RULE_OF["gradient.kernel_rys_grad"] = "rys_grad_builder"
EDGES["gradient.kernel_rys_grad"] = frozenset(
    ("gradient.kernel_ghv", "gradient.kernel_hgs", "gradient.kernel_hgt",
     "hgp.vrr", "ir", "one_electron.kernel_hgp", "one_electron.kernel_rys",
     "rys.recurrence", "rys.roots", "spec"))
RULES["driver"] = Rule(RULES["driver"].why + ", and the Rys one-electron "
                       "gradient ladder through `kernel_rys_grad`",
                       RULES["driver"].may
                       | frozenset(("gradient.kernel_rys_grad",)),
                       RULES["driver"].must_not)
EDGES["emit.__main__"] = EDGES["emit.__main__"] | frozenset(
    ("gradient.kernel_rys_grad",))


def test_the_rys_grad_builder_reaches_neither_its_witnesses_nor_a_machine(
) -> None:
    graph = _graph()
    seen: set[str] = set()
    todo = ["gradient.kernel_rys_grad"]
    while todo:
        for e in graph.get(todo.pop(), set()):
            if e not in seen:
                seen.add(e)
                todo.append(e)
    assert {"rys.roots", "rys.recurrence", "gradient.kernel_hgs",
            "gradient.kernel_ghv", "one_electron.kernel_rys"} <= seen
    # not `plan`: `kernel_hgs` reaches it through `kernel_g1e`'s weights
    for banned in (_REF, "ao", *_LEFT_AO, "ir.interp", "emit",
                   "performance.device", "eri", "gradient.host"):
        hit = sorted(e for e in seen if _under(e, banned))
        assert not hit, f"kernel_rys_grad reaches {hit}"


# The fused Fock gradient on HGP (`gradient.kernel_gf`, `Target.F` at d1):
# `kernel_f`'s record, cap and orbit group and the HGP recurrences, checked
# against `gradient.host` in the interpreter, so neither it nor `ao` nor
# `reference/` may be an ancestor; the plan layer refuses an HGP class and
# MMD is the other engine. `gradient.interpreted` runs it, and the
# generator CLI writes its ladder (`--grad-f-l`).
RULES |= {
    "gf_builder": _rule(
        "kernel_gf.py: the fused Fock gradient kernel -- key -> IR, one VRR "
        "over the derivative classes' boundaries and one HRR per class "
        "(`hgp.recurrence`), `kernel_f`'s record, staging cap and orbit "
        "group",
        ("spec", "=ir", "hgp", "eri.fock.kernel_f"),
        ao=_GRAD_WITNESS, **{"gradient.host": _GRAD_WITNESS},
        plan="the plan layer is MMD machinery keyed on a [JEngine] row an "
             "HGP class does not have",
        mmd="McMurchie-Davidson is another engine (#292)",
        reference=_GROUND_TRUTH, **_NO_MACHINE),
}
RULE_OF["gradient.kernel_gf"] = "gf_builder"
EDGES["gradient.kernel_gf"] = frozenset(
    ("eri.fock.kernel_f", "hgp.hrr", "hgp.recurrence", "hgp.vrr", "ir",
     "spec"))
EDGES["gradient.interpreted"] = EDGES["gradient.interpreted"] | frozenset(
    ("gradient.kernel_gf",))
RULES["driver"] = Rule(RULES["driver"].why + ", and the fused Fock "
                       "gradient ladder through `kernel_gf`",
                       RULES["driver"].may
                       | frozenset(("gradient.kernel_gf",)),
                       RULES["driver"].must_not)
EDGES["emit.__main__"] = EDGES["emit.__main__"] | frozenset(
    ("gradient.kernel_gf",))


def test_the_gf_builder_reaches_neither_its_witness_nor_a_machine() -> None:
    graph = _graph()
    seen: set[str] = set()
    todo = ["gradient.kernel_gf"]
    while todo:
        for e in graph.get(todo.pop(), set()):
            if e not in seen:
                seen.add(e)
                todo.append(e)
    assert {"eri.fock.kernel_f", "hgp.recurrence", "hgp.hrr"} <= seen
    for banned in (_REF, "ao", "gradient.host", "ir.interp", "emit", "plan",
                   "mmd", "performance.device"):
        hit = sorted(e for e in seen if _under(e, banned))
        assert not hit, f"kernel_gf reaches {hit}"


# ---------------------------------------------------------------------------
# The Coulomb and exchange energies' analytic nuclear Hessians by MMD
# (`felizjueves.hessian`): the host reference on the AO layer and the
# gradient's host helpers, and three builders -- `kernel_hdq` (DQ at d1, the
# ket derivative densities), `kernel_hjab` (JAB at d2) on `kernel_g1e`'s
# record head, readers and densities, and `kernel_hkx` (K at d2) on the K
# class's plan two bra orders up -- each checked against `hessian.host` in
# the interpreter, so none may be its ancestor, nor `reference/`. The
# generator CLI writes their ladders (`--hess-l`, `--hess-k-l`).
# ---------------------------------------------------------------------------

_HESS_WITNESS = ("`hessian.host` is the witness the kernel is interpreted "
                 "against and `ao` the layer it reads: importing either "
                 "shares ancestry with it (#20)")
RULES |= {
    "hessian_package": _rule(
        "hessian/__init__.py: the Hessian package's marker, a docstring "
        "and no code", (), reference=_GROUND_TRUTH),
    "hessian_host": _rule(
        "hessian/host.py: the Coulomb and exchange energies' nuclear "
        "Hessians on the AO layer -- the d2 kernels' witness -- from the "
        "undressed E "
        "(`mmd.hermite`), the gradient reference's kets, weights and J_p "
        "(`gradient.host`) and the nucleus type; `[t]^(0)` injected",
        ("ao", "mmd.hermite", "gradient.host", "one_electron.potential"),
        reference=_GROUND_TRUTH,
        **{"=ir": "a host reference is arithmetic, not instructions",
           "plan": "the reference recurses directly; the plan is what the "
                   "kernels it checks are built on",
           "hessian.kernel_hdq": "the kernel is what this module checks",
           "hessian.kernel_hjab": "the kernel is what this module checks",
           "hessian.kernel_hkx": "the kernel is what this module checks"}),
    "hdq_builder": _rule(
        "kernel_hdq.py: the ket derivative-density kernel -- key -> IR, "
        "`kernel_g1e`'s record head, weights and Hermite densities reused; "
        "the rolled form (#690) `kernel_h1e`'s operated factors and "
        "`e_fragment`'s Hermite index",
        ("spec", "=ir", "plan", "mmd.e_fragment", "gradient.kernel_g1e",
         "hessian.kernel_h1e"),
        ao=_HESS_WITNESS, **{"hessian.host": _HESS_WITNESS,
                             "gradient.host": _HESS_WITNESS},
        reference=_GROUND_TRUTH, **_NO_MACHINE),
    "hjab_builder": _rule(
        "kernel_hjab.py: the Coulomb-energy Hessian kernel -- key -> IR, "
        "`kernel_g1e`'s record head, readers, weights and Hermite densities "
        "reused, the block rows of `e_fragment`; the rolled form (#690) "
        "`kernel_h1e`'s operated factors and `kernel_hdq`'s rolled densities",
        ("spec", "=ir", "plan", "mmd.e_fragment", "gradient.kernel_g1e",
         "hessian.kernel_h1e", "hessian.kernel_hdq"),
        ao=_HESS_WITNESS, **{"hessian.host": _HESS_WITNESS,
                             "gradient.host": _HESS_WITNESS},
        reference=_GROUND_TRUTH, **_NO_MACHINE),
    "hkx_builder": _rule(
        "kernel_hkx.py: the exchange-energy Hessian kernel -- key -> IR, "
        "the K class's plan two bra orders up (`kernel_k.k_class_spec`, "
        "`mmd.kernel.builder_plan`, `recurrence`), the K seams' fragment "
        "bindings, the per-axis `E` tables (`e_fragment`) and "
        "`kernel_hjab`'s precondition note, and (#691, the rolled form) "
        "`kernel_gk`'s compact tables and rolled sums",
        ("spec", "=ir", "plan", "mmd.e_fragment", "mmd.recurrence",
         "mmd.kernel", "eri.k_exchange.kernel_k",
         "eri.k_exchange.levers.seams", "hessian.kernel_hjab",
         "gradient.kernel_gk"),
        ao=_HESS_WITNESS, **{"hessian.host": _HESS_WITNESS,
                             "gradient.host": _HESS_WITNESS},
        reference=_GROUND_TRUTH, **_NO_MACHINE),
}
RULE_OF |= {
    "hessian": "hessian_package",
    "hessian.host": "hessian_host",
    "hessian.kernel_hdq": "hdq_builder",
    "hessian.kernel_hjab": "hjab_builder",
    "hessian.kernel_hkx": "hkx_builder",
}
EDGES |= {k: frozenset(v) for k, v in {
    "hessian": (),
    "hessian.host": ("ao.density", "ao.pairs", "ao.shell", "gradient.host",
                     "mmd.hermite", "one_electron.potential"),
    "hessian.kernel_hdq": ("gradient.kernel_g1e", "hessian.kernel_h1e",
                           "ir", "mmd.e_fragment", "plan.targets", "spec"),
    "hessian.kernel_hjab": ("gradient.kernel_g1e", "hessian.kernel_h1e",
                            "hessian.kernel_hdq", "ir", "mmd.e_fragment",
                            "plan.targets", "spec"),
    # #691: the rolled form reuses kernel_gk's compact tables and rolled sums
    "hessian.kernel_hkx": ("eri.k_exchange.kernel_k",
                           "eri.k_exchange.levers.seams",
                           "gradient.kernel_gk",
                           "hessian.kernel_hjab", "ir", "mmd.e_fragment",
                           "mmd.kernel", "mmd.recurrence", "plan.schedule",
                           "plan.targets", "spec"),
}.items()}
_HESS_BUILDERS = ("hessian.kernel_hdq", "hessian.kernel_hjab",
                  "hessian.kernel_hkx")
RULES["driver"] = Rule(RULES["driver"].why + ", and the Hessian ladders "
                       "through `kernel_hdq`, `kernel_hjab`, `kernel_hkx`",
                       RULES["driver"].may | frozenset(_HESS_BUILDERS),
                       RULES["driver"].must_not)
EDGES["emit.__main__"] = EDGES["emit.__main__"] | frozenset(_HESS_BUILDERS)

# The exchange derivative matrix (#689): `hessian.kernel_kx` (kx1_ / kxc_,
# `gk`'s rolled form with a matrix scatter) and its host reference.
RULES |= {
    "kx_host": _rule(
        "hessian/host_kx.py: the exchange derivative matrix K^X on the AO "
        "layer -- kernel_kx's witness -- from the gradient reference's "
        "records, per-axis E and Hermite products (`gradient.host`), the "
        "undressed E's Hermite order and the nucleus type; `[t]^(0)` "
        "injected",
        ("ao", "mmd.hermite", "gradient.host", "one_electron.potential"),
        reference=_GROUND_TRUTH,
        **{"=ir": "a host reference is arithmetic, not instructions",
           "plan": "the reference recurses directly; the plan is what the "
                   "kernels it checks are built on",
           "hessian.kernel_kx": "the kernel is what this module checks"}),
    "kx_builder": _rule(
        "kernel_kx.py: the exchange derivative matrix kernels -- key -> "
        "IR, `kernel_gk`'s plan, compact tables, rolled sums and ket signs, "
        "the K seams' fragment bindings and the per-axis `E` tables "
        "(`e_fragment`)",
        ("spec", "=ir", "plan", "mmd.e_fragment", "mmd.recurrence",
         "mmd.kernel", "gradient.kernel_gk", "eri.k_exchange.levers.seams"),
        ao=_HESS_WITNESS, **{"hessian.host": _HESS_WITNESS,
                             "hessian.host_kx": _HESS_WITNESS,
                             "gradient.host": _HESS_WITNESS},
        reference=_GROUND_TRUTH, **_NO_MACHINE),
}
RULE_OF |= {
    "hessian.host_kx": "kx_host",
    "hessian.kernel_kx": "kx_builder",
}
EDGES |= {k: frozenset(v) for k, v in {
    "hessian.host_kx": ("ao.density", "ao.pairs", "ao.shell",
                        "gradient.host", "mmd.hermite",
                        "one_electron.potential"),
    "hessian.kernel_kx": ("eri.k_exchange.levers.seams",
                          "gradient.kernel_gk", "ir", "mmd.e_fragment",
                          "mmd.kernel", "mmd.recurrence", "plan.schedule",
                          "plan.targets", "spec"),
}.items()}
RULES["driver"] = Rule(RULES["driver"].why + ", and the exchange derivative "
                       "matrix ladder through `kernel_kx`",
                       RULES["driver"].may | {"hessian.kernel_kx"},
                       RULES["driver"].must_not)
EDGES["emit.__main__"] = EDGES["emit.__main__"] | {"hessian.kernel_kx"}

# The one-electron Hessians (`hessian.kernel_h1e`: S, T, V at d2) and their
# host reference (`hessian.host_1e`), the same way: the builder on
# `kernel_g1e`'s record head and `kernel_v`'s plan, checked against
# `hessian.host_1e` in the interpreter (`--hess-one-e-l`).
_HESS_1E_WITNESS = ("`hessian.host_1e` is the witness the kernel is "
                    "interpreted against and `ao` the layer it reads: "
                    "importing either shares ancestry with it (#20)")
RULES |= {
    "hessian_host_1e": _rule(
        "hessian/host_1e.py: the contracted one-electron nuclear Hessians "
        "of S, T, V and the multipole moments on the AO layer -- "
        "kernel_h1e's and kernel_d2mu's witness -- from the undressed E "
        "(`mmd.hermite`), the nucleus type, the Hermite moments "
        "(`one_electron.multipole`), and the gradient host's sweep "
        "(`shell_atoms`, `pair_weights`); `[t]^(0)` injected",
        ("ao", "mmd.hermite", "one_electron.potential",
         "one_electron.multipole", "gradient.host"),
        reference=_GROUND_TRUTH,
        **{"=ir": "a host reference is arithmetic, not instructions",
           "plan": "the reference recurses directly; the plan is what the "
                   "kernels it checks are built on",
           "hessian.kernel_h1e": "the kernel is what this module checks",
           "hessian.kernel_d2mu": "the kernel is what this module checks"}),
    "h1e_builder": _rule(
        "kernel_h1e.py: the S, T and V Hessian kernels -- key -> IR, "
        "`kernel_g1e`'s record head, weights and table reader, `V`'s "
        "`[t]^(0)` by the plan layer two orders up (`kernel_v.v_plan`, "
        "`recurrence`)",
        ("spec", "=ir", "mmd.e_fragment", "mmd.recurrence", "plan",
         "one_electron.kernel_v", "gradient.kernel_g1e"),
        ao=_HESS_1E_WITNESS, **{"hessian.host_1e": _HESS_1E_WITNESS,
                                "hessian.host": _HESS_WITNESS,
                                "gradient.host": _HESS_1E_WITNESS},
        reference=_GROUND_TRUTH, **_NO_MACHINE),
}
RULE_OF |= {
    "hessian.host_1e": "hessian_host_1e",
    "hessian.kernel_h1e": "h1e_builder",
}
EDGES |= {k: frozenset(v) for k, v in {
    "hessian.host_1e": ("ao.pairs", "ao.shell", "gradient.host",
                        "mmd.hermite", "one_electron.multipole",
                        "one_electron.potential"),
    "hessian.kernel_h1e": ("gradient.kernel_g1e", "ir", "mmd.e_fragment",
                           "mmd.recurrence", "one_electron.kernel_v",
                           "plan.targets", "spec"),
}.items()}
_HESS_BUILDERS = (*_HESS_BUILDERS, "hessian.kernel_h1e")
RULES["driver"] = Rule(RULES["driver"].why + ", and the one-electron "
                       "Hessian ladder through `kernel_h1e`",
                       RULES["driver"].may | {"hessian.kernel_h1e"},
                       RULES["driver"].must_not)
EDGES["emit.__main__"] = EDGES["emit.__main__"] | {"hessian.kernel_h1e"}

def test_the_gradient_builders_reach_neither_their_witness_nor_a_machine(
        ) -> None:
    graph = _graph()
    for start in _GRAD_BUILDERS:
        seen: set[str] = set()
        todo = [start]
        while todo:
            for e in graph.get(todo.pop(), set()):
                if e not in seen:
                    seen.add(e)
                    todo.append(e)
        assert {"mmd.e_fragment", "mmd.recurrence"} <= seen
        for banned in (_REF, "ao", *_LEFT_AO, "gradient.host", "ir.interp",
                       "emit", "performance.device"):
            hit = sorted(e for e in seen if _under(e, banned))
            assert not hit, f"{start} reaches {hit}"


def test_the_hgp_exchange_gradient_builder_reaches_no_witness_nor_machine(
        ) -> None:
    # `kernel_ghk` is built on HGP (`kernel_hj`'s nest), not on the MMD
    # fragments the other gradient builders share; it is interpreted
    # against `gradient.host`, so neither that nor the AO layer may be its
    # ancestor, nor the HGP pair stream.
    graph = _graph()
    seen: set[str] = set()
    todo = ["gradient.kernel_ghk"]
    while todo:
        for e in graph.get(todo.pop(), set()):
            if e not in seen:
                seen.add(e)
                todo.append(e)
    assert {"hgp.recurrence", "eri.hjk.kernel_hj"} <= seen
    for banned in ("plan", _REF, "ao", *_LEFT_AO, "gradient.host",
                   "ir.interp", "emit", "performance.device",
                   "eri.fock.launch_f", "eri.hjk.launch_hjk"):
        hit = sorted(e for e in seen if _under(e, banned))
        assert not hit, f"kernel_ghk reaches {hit}"


# ---------------------------------------------------------------------------
# The density-fitting gradients (`gradient.host_df`, `kernel_gmetric`,
# `kernel_geri3`): the host reference reads the AO layer, the DF staging and
# `gradient.host`'s weight rule; the builders reuse `kernel_g1e`'s readers,
# the d0 metric kernel's `s_aux` name, and the plan -- never their witness.
# ---------------------------------------------------------------------------

_DF_GRAD_BUILDERS = ("gradient.kernel_gmetric", "gradient.kernel_geri3")
RULES |= {
    "gradient_host_df": _rule(
        "gradient/host_df.py: the contracted nuclear gradients of (P|Q) and "
        "(mn|P) -- the DF d1 kernels' witness -- on the AO layer and the DF "
        "staging, `[t|tau]` injected",
        ("ao", "mmd.hermite", "eri.density_fit.eri3",
         "eri.density_fit.metric", "gradient.host",
         "one_electron.potential"),
        reference=_GROUND_TRUTH,
        **{"=ir": "a host reference is arithmetic, not instructions",
           "gradient.kernel_gmetric": "the kernel is what this module checks",
           "gradient.kernel_geri3": "the kernel is what this module checks"}),
    "gmetric_builder": _rule(
        "kernel_gmetric.py: the DF metric gradient kernel -- key -> IR, the "
        "single-center `E` inlined, the tower one order up by the plan",
        ("spec", "=ir", "mmd.e_fragment", "mmd.recurrence", "plan",
         "gradient.kernel_g1e", "eri.density_fit.kernel_metric"),
        ao=_GRAD_WITNESS, **{"gradient.host_df": _GRAD_WITNESS},
        reference=_GROUND_TRUTH, **_NO_MACHINE),
    "geri3_builder": _rule(
        "kernel_geri3.py: the three-center DF gradient kernel -- key -> IR, "
        "`kernel_g1e`'s per-axis readers, `kernel_gmetric`'s tower and "
        "single-center pieces, and `kernel_eri3`'s `aux_harmonics` for the "
        "spherical-Gamma input (the `ssperi3_` convention, one table)",
        ("spec", "=ir", "mmd.e_fragment", "mmd.recurrence", "plan",
         "gradient.kernel_g1e", "gradient.kernel_gmetric",
         "eri.density_fit.kernel_metric", "eri.density_fit.kernel_eri3"),
        ao=_GRAD_WITNESS, **{"gradient.host_df": _GRAD_WITNESS},
        reference=_GROUND_TRUTH, **_NO_MACHINE),
}
RULE_OF |= {
    "gradient.host_df": "gradient_host_df",
    "gradient.kernel_gmetric": "gmetric_builder",
    "gradient.kernel_geri3": "geri3_builder",
}
EDGES |= {k: frozenset(v) for k, v in {
    "gradient.host_df": ("ao.pairs", "ao.shell", "eri.density_fit.eri3",
                         "eri.density_fit.metric", "gradient.host",
                         "mmd.hermite", "one_electron.potential"),
    "gradient.kernel_gmetric": ("eri.density_fit.kernel_metric",
                                "gradient.kernel_g1e", "ir", "mmd.e_fragment",
                                "mmd.recurrence", "plan.dag", "plan.pipeline",
                                "plan.schedule", "plan.targets", "spec"),
    "gradient.kernel_geri3": ("eri.density_fit.kernel_eri3",
                              "eri.density_fit.kernel_metric",
                              "gradient.kernel_g1e", "gradient.kernel_gmetric",
                              "ir", "mmd.e_fragment", "mmd.recurrence",
                              "plan.dag", "plan.pipeline", "plan.schedule",
                              "plan.targets", "spec"),
}.items()}
# The spin-orbit host reference (#817, `gradient.host_so`): shifted-l
# classes of the host ERI and three-center integral, `[p|q]` injected --
# the witness milestone 22's soeri3_ / soj_ / sok_ kernels are held to, so
# it reaches no kernel builder and no IR.
RULES["gradient_host_so"] = _rule(
    "gradient/host_so.py: the spin-orbit two-electron integrals W_k(ab|cd), "
    "J_k, K_k and W_k(mn|P) -- the spin-orbit kernels' witness -- as "
    "shifted-l classes of the host ERI and (mn|P), `[p|q]` injected",
    ("ao", "eri.eri", "eri.density_fit.eri3"),
    reference=_GROUND_TRUTH,
    **{"=ir": "a host reference is arithmetic, not instructions"})
RULE_OF["gradient.host_so"] = "gradient_host_so"
EDGES["gradient.host_so"] = frozenset(
    ("ao.shell", "eri.density_fit.eri3", "eri.eri"))
# The spin-orbit exchange matrix kernel (#820, `gradient.kernel_sok`):
# `kernel_kx`'s rolled form with the curl, on `kernel_gk`'s tables and K's
# plan two bra orders up; `gradient.host_so` is its witness.
_SO_WITNESS = ("`gradient.host_so` is the witness the kernel is held to; "
               "the builder must not reach it")
RULES["sok_builder"] = _rule(
    "kernel_sok.py: the spin-orbit exchange matrix kernel -- key -> IR, K's "
    "plan two bra orders up, `kernel_gk`'s compact tables, rolled sums and "
    "ket signs, the K seams' fragment bindings and the per-axis `E` tables "
    "(`e_fragment`)",
    ("spec", "=ir", "plan", "mmd.e_fragment", "mmd.recurrence",
     "mmd.kernel", "gradient.kernel_gk", "eri.k_exchange.kernel_k",
     "eri.k_exchange.levers.seams"),
    ao=_SO_WITNESS, **{"gradient.host_so": _SO_WITNESS,
                       "gradient.host": _SO_WITNESS},
    reference=_GROUND_TRUTH, **_NO_MACHINE)
RULE_OF["gradient.kernel_sok"] = "sok_builder"
EDGES["gradient.kernel_sok"] = frozenset(
    ("eri.k_exchange.kernel_k", "eri.k_exchange.levers.seams",
     "gradient.kernel_gk", "ir", "mmd.e_fragment", "mmd.kernel",
     "mmd.recurrence", "plan.schedule", "plan.targets", "spec"))
RULES["driver"] = Rule(RULES["driver"].why + ", and the spin-orbit "
                       "exchange ladder through `kernel_sok`",
                       RULES["driver"].may | {"gradient.kernel_sok"},
                       RULES["driver"].must_not)
EDGES["emit.__main__"] = EDGES["emit.__main__"] | {"gradient.kernel_sok"}
RULES["driver"] = Rule(RULES["driver"].why + ", and the DF gradient ladder "
                       "through `kernel_gmetric`, `kernel_geri3`",
                       RULES["driver"].may | frozenset(_DF_GRAD_BUILDERS),
                       RULES["driver"].must_not)
EDGES["emit.__main__"] = EDGES["emit.__main__"] | frozenset(_DF_GRAD_BUILDERS)


# The three-center DF gradient on the HGP engine (`gradient.kernel_hgeri3`):
# `kernel_hgp`'s VRR pieces and `hgp.recurrence`'s VRR and HRR, the MMD
# sibling's parameters and `kernel_g1e`'s notes restated -- so it reaches
# neither the plan nor the MMD engine, as `kernel_hgp` does not.
RULES["hgeri3_builder"] = _rule(
    "kernel_hgeri3.py: the three-center DF gradient kernel on the HGP "
    "engine -- key -> IR, the raised and lowered classes by one VRR and "
    "their bra HRRs, `kernel_geri3`'s parameters and mapping restated",
    ("spec", "=ir", "hgp", "eri.density_fit.kernel_hgp"),
    plan=RULES["hgp"].must_not["plan"],
    mmd="the other engine: the MMD kernels are this builder's "
        "cross-engine witnesses, not its ancestors",
    ao=_GRAD_WITNESS, **{"gradient.host_df": _GRAD_WITNESS},
    **{"gradient.kernel_geri3":
       "the MMD sibling reaches `plan/`; its names are restated",
       "gradient.kernel_g1e":
       "reaches the MMD engine; its notes are restated"},
    reference=_GROUND_TRUTH, **_NO_MACHINE)
RULE_OF["gradient.kernel_hgeri3"] = "hgeri3_builder"
EDGES["gradient.kernel_hgeri3"] = frozenset(
    ("eri.density_fit.kernel_hgp", "hgp.hrr", "hgp.recurrence", "hgp.vrr",
     "ir", "spec"))
RULES["driver"] = Rule(RULES["driver"].why + ", and the HGP DF gradient "
                       "ladder through `kernel_hgeri3`",
                       RULES["driver"].may
                       | frozenset(("gradient.kernel_hgeri3",)),
                       RULES["driver"].must_not)
EDGES["emit.__main__"] = EDGES["emit.__main__"] | frozenset(
    ("gradient.kernel_hgeri3",))


def test_the_hgp_gradient_builder_reaches_neither_the_plan_nor_mmd() -> None:
    graph = _graph()
    seen: set[str] = set()
    todo = ["gradient.kernel_hgeri3"]
    while todo:
        for e in graph.get(todo.pop(), set()):
            if e not in seen:
                seen.add(e)
                todo.append(e)
    assert {"hgp.vrr", "hgp.hrr", "eri.density_fit.kernel_hgp"} <= seen
    for banned in (_REF, "plan", "mmd", "ao", *_LEFT_AO, "ir.interp", "emit",
                   "gradient.kernel_geri3", "gradient.kernel_g1e"):
        hit = sorted(e for e in seen if _under(e, banned))
        assert not hit, f"kernel_hgeri3 reaches {hit}"


# The UNCONTRACTED three-center d1 kernel (`gradient.kernel_xeri3`, #692):
# `kernel_geri3`'s low-stack route -- its plan, its R / U / aux-table names --
# and `kernel_gmetric`'s tower, with a raw scatter in place of the weights.
# Its witness is `gradient.host_df.eri3_ip1`, which it never reaches.
RULES["xeri3_builder"] = _rule(
    "kernel_xeri3.py: the uncontracted three-center d1 kernel -- key -> IR, "
    "`kernel_geri3`'s low-stack route and `kernel_gmetric`'s tower, the "
    "derivative integrals stored raw",
    ("spec", "=ir", "mmd.e_fragment", "mmd.recurrence", "plan",
     "gradient.kernel_geri3", "gradient.kernel_gmetric",
     "eri.density_fit.kernel_metric"),
    ao=_GRAD_WITNESS, **{"gradient.host_df": _GRAD_WITNESS},
    reference=_GROUND_TRUTH, **_NO_MACHINE)
RULE_OF["gradient.kernel_xeri3"] = "xeri3_builder"
EDGES["gradient.kernel_xeri3"] = frozenset(
    ("eri.density_fit.kernel_metric", "gradient.kernel_geri3",
     "gradient.kernel_gmetric", "ir", "mmd.e_fragment", "mmd.recurrence",
     "plan.targets", "spec"))
_DF_GRAD_BUILDERS = (*_DF_GRAD_BUILDERS, "gradient.kernel_xeri3")
RULES["driver"] = Rule(RULES["driver"].why + ", and the uncontracted DF "
                       "ladder through `kernel_xeri3`",
                       RULES["driver"].may
                       | frozenset(("gradient.kernel_xeri3",)),
                       RULES["driver"].must_not)
EDGES["emit.__main__"] = EDGES["emit.__main__"] | frozenset(
    ("gradient.kernel_xeri3",))


# The three-center DF Hessian (`hessian.kernel_d2eri3`: ERI3 at d2) and its
# host reference (`hessian.host_eri3`): the builder on `kernel_geri3`'s
# mapping and weights, `kernel_h1e`'s per-axis operators and
# `kernel_gmetric`'s tower, checked against `hessian.host_eri3` in the
# interpreter (`--hess-eri3-l`).
_HESS_ERI3_WITNESS = ("`hessian.host_eri3` is the witness the kernel is "
                    "interpreted against and `ao` the layer it reads: "
                    "importing either shares ancestry with it (#20)")
RULES |= {
    "hessian_host_eri3": _rule(
        "hessian/host_eri3.py: the contracted nuclear Hessian of (mn|P) on the "
        "AO layer and the DF staging -- kernel_d2eri3's witness -- from the "
        "undressed E (`mmd.hermite`), `hessian.host_1e`'s moved Cartesians "
        "and the gradient host's atoms; `[t|tau]` injected",
        ("ao", "mmd.hermite", "eri.density_fit.metric", "gradient.host",
         "hessian.host_1e", "one_electron.potential"),
        reference=_GROUND_TRUTH,
        **{"=ir": "a host reference is arithmetic, not instructions",
           "plan": "the reference recurses directly; the plan is what the "
                   "kernel it checks is built on",
           "hessian.kernel_d2eri3": "the kernel is what this module checks"}),
    "d2eri3_builder": _rule(
        "kernel_d2eri3.py: the three-center DF Hessian kernel -- key -> IR, "
        "one warp per cell (#632), `kernel_geri3`'s weights, `kernel_h1e`'s per-axis "
        "operators, `kernel_gmetric`'s tower two orders up",
        ("spec", "=ir", "mmd.e_fragment", "mmd.recurrence", "plan",
         "gradient.kernel_g1e", "gradient.kernel_gmetric",
         "gradient.kernel_geri3", "hessian.kernel_h1e",
         "eri.density_fit.kernel_metric"),
        ao=_HESS_ERI3_WITNESS, **{"hessian.host_eri3": _HESS_ERI3_WITNESS,
                                "gradient.host_df": _HESS_ERI3_WITNESS},
        reference=_GROUND_TRUTH, **_NO_MACHINE),
}
RULE_OF |= {
    "hessian.host_eri3": "hessian_host_eri3",
    "hessian.kernel_d2eri3": "d2eri3_builder",
}
EDGES |= {k: frozenset(v) for k, v in {
    "hessian.host_eri3": ("ao.pairs", "ao.shell", "eri.density_fit.metric",
                        "gradient.host", "hessian.host_1e", "mmd.hermite",
                        "one_electron.potential"),
    "hessian.kernel_d2eri3": ("eri.density_fit.kernel_metric",
                              "gradient.kernel_g1e", "gradient.kernel_geri3",
                              "gradient.kernel_gmetric", "hessian.kernel_h1e",
                              "ir", "mmd.e_fragment", "mmd.recurrence",
                              "plan.dag", "plan.pipeline", "plan.schedule",
                              "plan.targets", "spec"),
}.items()}
_HESS_BUILDERS = (*_HESS_BUILDERS, "hessian.kernel_d2eri3")
RULES["driver"] = Rule(RULES["driver"].why + ", and the DF Hessian ladder "
                       "through `kernel_d2eri3`",
                       RULES["driver"].may | {"hessian.kernel_d2eri3"},
                       RULES["driver"].must_not)
EDGES["emit.__main__"] = EDGES["emit.__main__"] | {"hessian.kernel_d2eri3"}
# #1263: the low-stack form's opt-in compact bra tables are `kernel_gk`'s
# (`tables_fragment`, `compact_extent`, `compact_index`), as `kernel_hkx`'s are.
RULES["d2eri3_builder"] = Rule(
    RULES["d2eri3_builder"].why + ", `kernel_gk`'s compact tables (#1263)",
    RULES["d2eri3_builder"].may | {"gradient.kernel_gk"},
    RULES["d2eri3_builder"].must_not)
EDGES["hessian.kernel_d2eri3"] = (EDGES["hessian.kernel_d2eri3"]
                                  | {"gradient.kernel_gk"})
# #1265: the low-stack `geri3` (and through it `xeri3`) and the low-stack
# `d2v` take the same opt-in compact tables from `kernel_gk`.
for _rule_name, _module in (("geri3_builder", "gradient.kernel_geri3"),
                            ("h1e_builder", "hessian.kernel_h1e")):
    RULES[_rule_name] = Rule(
        RULES[_rule_name].why + ", `kernel_gk`'s compact tables (#1265)",
        RULES[_rule_name].may | {"gradient.kernel_gk"},
        RULES[_rule_name].must_not)
    EDGES[_module] = EDGES[_module] | {"gradient.kernel_gk"}


# The three-center DF third- and fourth-derivative kernels
# (`hessian.kernel_dneri3`: ERI3 at d3 and d4, low-stack only) and their
# host reference (`hessian.host_dneri3`, any order): the builder on
# `kernel_d2eri3`'s mapping and helpers, `kernel_gk`'s compact tables and
# `kernel_gmetric`'s tower n orders up, checked against
# `hessian.host_dneri3` in the interpreter (`--d3-eri3-l`, `--d4-eri3-l`).
_DN_ERI3_WITNESS = ("`hessian.host_dneri3` is the witness the kernel is "
                    "interpreted against and `ao` the layer it reads: "
                    "importing either shares ancestry with it (#20)")
RULES |= {
    "hessian_host_dneri3": _rule(
        "hessian/host_dneri3.py: the contracted order-n nuclear derivative "
        "of (mn|P) -- kernel_dneri3's witness -- on host_eri3's weights, "
        "sweep and moved Cartesians, n times; `[t|tau]` injected",
        ("ao", "mmd.hermite", "eri.density_fit.metric", "hessian.host_1e",
         "hessian.host_eri3", "one_electron.potential"),
        reference=_GROUND_TRUTH,
        **{"=ir": "a host reference is arithmetic, not instructions",
           "plan": "the reference recurses directly; the plan is what the "
                   "kernel it checks is built on",
           "hessian.kernel_dneri3": "the kernel is what this module checks"}),
    "dneri3_builder": _rule(
        "kernel_dneri3.py: the three-center DF third- and fourth-derivative "
        "kernels -- key -> IR, kernel_d2eri3's mapping (#632) and low-stack "
        "form with the order raised, kernel_gk's compact tables, "
        "kernel_gmetric's tower n orders up, kernel_geri3's "
        "SphericalGamma for the spherical-Gamma input",
        ("spec", "=ir", "mmd.e_fragment", "mmd.recurrence", "plan",
         "gradient.kernel_gk", "gradient.kernel_gmetric",
         "gradient.kernel_geri3",
         "hessian.kernel_d2eri3", "hessian.kernel_h1e",
         "eri.density_fit.kernel_metric"),
        ao=_DN_ERI3_WITNESS, **{"hessian.host_dneri3": _DN_ERI3_WITNESS,
                                "hessian.host_eri3": _DN_ERI3_WITNESS,
                                "gradient.host_df": _DN_ERI3_WITNESS},
        reference=_GROUND_TRUTH, **_NO_MACHINE),
}
RULE_OF |= {
    "hessian.host_dneri3": "hessian_host_dneri3",
    "hessian.kernel_dneri3": "dneri3_builder",
}
EDGES |= {k: frozenset(v) for k, v in {
    "hessian.host_dneri3": ("ao.pairs", "ao.shell", "eri.density_fit.metric",
                            "hessian.host_1e", "hessian.host_eri3",
                            "mmd.hermite", "one_electron.potential"),
    "hessian.kernel_dneri3": ("eri.density_fit.kernel_metric",
                              "gradient.kernel_geri3",
                              "gradient.kernel_gk", "gradient.kernel_gmetric",
                              "hessian.kernel_d2eri3", "hessian.kernel_h1e",
                              "ir", "mmd.e_fragment", "mmd.recurrence",
                              "plan.dag", "plan.pipeline", "plan.schedule",
                              "plan.targets", "spec"),
}.items()}
_HESS_BUILDERS = (*_HESS_BUILDERS, "hessian.kernel_dneri3")
RULES["driver"] = Rule(RULES["driver"].why + ", and the DF derivative "
                       "ladders through `kernel_dneri3`",
                       RULES["driver"].may | {"hessian.kernel_dneri3"},
                       RULES["driver"].must_not)
EDGES["emit.__main__"] = EDGES["emit.__main__"] | {"hessian.kernel_dneri3"}

# The Coulomb and exchange energies' third derivatives (#809): the host
# reference `hessian.host_d3` on `hessian.host`'s records and kets, and
# three builders -- `kernel_d2dq` (DQ at d2), `kernel_d3jab` (JAB at d3)
# and `kernel_d3kx` (K at d3) -- each `kernel_hdq` / `kernel_hjab` /
# `kernel_hkx` one order up, checked against `host_d3` in the interpreter.
_D3_WITNESS = ("`hessian.host_d3` is the witness the kernel is "
               "interpreted against and `ao` the layer it reads: importing "
               "either shares ancestry with it (#20)")
RULES |= {
    "hessian_host_d3": _rule(
        "hessian/host_d3.py: the Coulomb and exchange energies' third "
        "nuclear derivatives -- the d3 kernels' witness -- on "
        "`hessian.host`'s records, kets and weights, the gradient "
        "reference's J_p and the nucleus type; `[t]^(0)` injected",
        ("ao", "mmd.hermite", "gradient.host", "hessian.host",
         "one_electron.potential"),
        reference=_GROUND_TRUTH,
        **{"=ir": "a host reference is arithmetic, not instructions",
           "plan": "the reference recurses directly; the plan is what the "
                   "kernels it checks are built on",
           "hessian.kernel_d2dq": "the kernel is what this module checks",
           "hessian.kernel_d3jab": "the kernel is what this module checks",
           "hessian.kernel_d3kx": "the kernel is what this module checks"}),
    "d2dq_builder": _rule(
        "kernel_d2dq.py: the ket second-derivative-density kernel -- key "
        "-> IR, `kernel_hdq`'s rolled form one order up on `kernel_g1e`'s "
        "record head and `kernel_h1e`'s operated factors",
        ("spec", "=ir", "plan", "mmd.e_fragment", "gradient.kernel_g1e",
         "hessian.kernel_h1e", "hessian.kernel_hdq"),
        ao=_D3_WITNESS, **{"hessian.host": _D3_WITNESS,
                           "hessian.host_d3": _D3_WITNESS,
                           "gradient.host": _D3_WITNESS},
        reference=_GROUND_TRUTH, **_NO_MACHINE),
    "d3jab_builder": _rule(
        "kernel_d3jab.py: the Coulomb-energy third-derivative kernel -- key "
        "-> IR, `kernel_hjab`'s rolled form one order up, `kernel_d2dq`'s "
        "slots and accumulation",
        ("spec", "=ir", "plan", "mmd.e_fragment", "gradient.kernel_g1e",
         "hessian.kernel_h1e", "hessian.kernel_hdq", "hessian.kernel_d2dq"),
        ao=_D3_WITNESS, **{"hessian.host": _D3_WITNESS,
                           "hessian.host_d3": _D3_WITNESS,
                           "gradient.host": _D3_WITNESS},
        reference=_GROUND_TRUTH, **_NO_MACHINE),
    "d3kx_builder": _rule(
        "kernel_d3kx.py: the exchange-energy third-derivative kernel -- key "
        "-> IR, `kernel_hkx`'s rolled form with the K class's plan three "
        "bra orders up, `kernel_gk`'s compact tables, `kernel_d3jab`'s "
        "precondition note",
        ("spec", "=ir", "plan", "mmd.e_fragment", "mmd.recurrence",
         "mmd.kernel", "eri.k_exchange.kernel_k",
         "eri.k_exchange.levers.seams", "hessian.kernel_hkx",
         "hessian.kernel_d3jab", "gradient.kernel_gk"),
        ao=_D3_WITNESS, **{"hessian.host": _D3_WITNESS,
                           "hessian.host_d3": _D3_WITNESS,
                           "gradient.host": _D3_WITNESS},
        reference=_GROUND_TRUTH, **_NO_MACHINE),
}
RULE_OF |= {
    "hessian.host_d3": "hessian_host_d3",
    "hessian.kernel_d2dq": "d2dq_builder",
    "hessian.kernel_d3jab": "d3jab_builder",
    "hessian.kernel_d3kx": "d3kx_builder",
}
EDGES |= {k: frozenset(v) for k, v in {
    "hessian.host_d3": ("ao.density", "ao.pairs", "ao.shell",
                        "gradient.host", "hessian.host", "mmd.hermite",
                        "one_electron.potential"),
    "hessian.kernel_d2dq": ("gradient.kernel_g1e", "hessian.kernel_h1e",
                            "hessian.kernel_hdq", "ir", "mmd.e_fragment",
                            "plan.targets", "spec"),
    "hessian.kernel_d3jab": ("gradient.kernel_g1e", "hessian.kernel_d2dq",
                             "hessian.kernel_h1e", "hessian.kernel_hdq",
                             "ir", "mmd.e_fragment", "plan.targets", "spec"),
    "hessian.kernel_d3kx": ("eri.k_exchange.kernel_k",
                            "eri.k_exchange.levers.seams",
                            "gradient.kernel_gk", "hessian.kernel_d3jab",
                            "hessian.kernel_hkx", "ir", "mmd.e_fragment",
                            "mmd.kernel", "mmd.recurrence", "plan.schedule",
                            "plan.targets", "spec"),
}.items()}
_D3_BUILDERS = ("hessian.kernel_d2dq", "hessian.kernel_d3jab",
                "hessian.kernel_d3kx")
_HESS_BUILDERS = (*_HESS_BUILDERS, *_D3_BUILDERS)
RULES["driver"] = Rule(RULES["driver"].why + ", and the d3 J and K ladders "
                       "through `kernel_d2dq`, `kernel_d3jab`, `kernel_d3kx`",
                       RULES["driver"].may | frozenset(_D3_BUILDERS),
                       RULES["driver"].must_not)
EDGES["emit.__main__"] = EDGES["emit.__main__"] | frozenset(_D3_BUILDERS)


def test_the_df_gradient_builders_reach_neither_their_witness_nor_a_machine(
        ) -> None:
    graph = _graph()
    for start in _DF_GRAD_BUILDERS:
        seen: set[str] = set()
        todo = [start]
        while todo:
            for e in graph.get(todo.pop(), set()):
                if e not in seen:
                    seen.add(e)
                    todo.append(e)
        assert {"mmd.e_fragment", "mmd.recurrence"} <= seen
        for banned in (_REF, "ao", *_LEFT_AO, "gradient.host",
                       "gradient.host_df", "ir.interp", "emit",
                       "performance.device"):
            hit = sorted(e for e in seen if _under(e, banned))
            assert not hit, f"{start} reaches {hit}"


def test_the_hessian_builders_reach_neither_their_witness_nor_a_machine(
        ) -> None:
    graph = _graph()
    for start in _HESS_BUILDERS:
        seen: set[str] = set()
        todo = [start]
        while todo:
            for e in graph.get(todo.pop(), set()):
                if e not in seen:
                    seen.add(e)
                    todo.append(e)
        assert "mmd.e_fragment" in seen
        for banned in (_REF, "ao", *_LEFT_AO, "gradient.host", "hessian.host",
                       "hessian.host_1e", "hessian.host_df",
                       "hessian.host_eri3", "gradient.host_df", "ir.interp",
                       "emit",
                       "performance.device"):
            hit = sorted(e for e in seen if _under(e, banned))
            assert not hit, f"{start} reaches {hit}"

# ---------------------------------------------------------------------------
# The DF metric Hessian (`hessian.host_df`, `kernel_d2metric`): the host
# reference reads the AO layer, the metric's aux records, `gradient.host`'s
# weight rule and `hessian.host_1e`'s Cartesian derivative rule; the builder
# reuses `kernel_gmetric`'s tower and single-center pieces two orders up --
# never its witness. The generator CLI writes its ladder
# (`--hess-metric-l`).
# ---------------------------------------------------------------------------

_HESS_DF_WITNESS = ("`hessian.host_df` is the witness the kernel is "
                    "interpreted against and `ao` the layer it reads: "
                    "importing either shares ancestry with it (#20)")
RULES |= {
    "hessian_host_df": _rule(
        "hessian/host_df.py: the contracted nuclear Hessian of (P|Q) -- "
        "kernel_d2metric's witness -- on the AO layer and the metric's aux "
        "records, the gradient host's weights and `host_1e`'s Cartesian "
        "derivative rule; `[t|tau]` injected",
        ("ao", "mmd.hermite", "eri.density_fit.metric", "gradient.host",
         "hessian.host_1e", "one_electron.potential"),
        reference=_GROUND_TRUTH,
        **{"=ir": "a host reference is arithmetic, not instructions",
           "plan": "the reference recurses directly; the plan is what the "
                   "kernels it checks are built on",
           "hessian.kernel_d2metric": "the kernel is what this module "
                                      "checks"}),
    "d2metric_builder": _rule(
        "kernel_d2metric.py: the DF metric Hessian kernel -- key -> IR, "
        "the single-center `E` inlined, `kernel_gmetric`'s tower two orders "
        "up by the plan",
        ("spec", "=ir", "mmd.e_fragment", "mmd.recurrence", "plan",
         "gradient.kernel_g1e", "gradient.kernel_gmetric",
         "eri.density_fit.kernel_metric"),
        ao=_HESS_DF_WITNESS, **{"hessian.host_df": _HESS_DF_WITNESS,
                                "hessian.host_1e": _HESS_DF_WITNESS,
                                "gradient.host_df": _HESS_DF_WITNESS,
                                "gradient.host": _HESS_DF_WITNESS},
        reference=_GROUND_TRUTH, **_NO_MACHINE),
}
RULE_OF |= {
    "hessian.host_df": "hessian_host_df",
    "hessian.kernel_d2metric": "d2metric_builder",
}
EDGES |= {k: frozenset(v) for k, v in {
    "hessian.host_df": ("ao.shell", "eri.density_fit.metric",
                        "gradient.host", "hessian.host_1e", "mmd.hermite",
                        "one_electron.potential"),
    "hessian.kernel_d2metric": ("eri.density_fit.kernel_metric",
                                "gradient.kernel_g1e",
                                "gradient.kernel_gmetric", "ir",
                                "mmd.e_fragment", "mmd.recurrence",
                                "plan.dag", "plan.pipeline", "plan.schedule",
                                "plan.targets", "spec"),
}.items()}
_HESS_BUILDERS = (*_HESS_BUILDERS, "hessian.kernel_d2metric")
RULES["driver"] = Rule(RULES["driver"].why + ", and the DF metric Hessian "
                       "ladder through `kernel_d2metric`",
                       RULES["driver"].may | {"hessian.kernel_d2metric"},
                       RULES["driver"].must_not)
EDGES["emit.__main__"] = (EDGES["emit.__main__"]
                          | {"hessian.kernel_d2metric"})


def test_the_d2metric_builder_reaches_neither_its_witness_nor_a_machine(
        ) -> None:
    graph = _graph()
    seen: set[str] = set()
    todo = ["hessian.kernel_d2metric"]
    while todo:
        for e in graph.get(todo.pop(), set()):
            if e not in seen:
                seen.add(e)
                todo.append(e)
    assert {"mmd.e_fragment", "mmd.recurrence"} <= seen
    for banned in (_REF, "ao", *_LEFT_AO, "gradient.host",
                   "gradient.host_df", "hessian.host", "hessian.host_1e",
                   "hessian.host_df", "ir.interp", "emit",
                   "performance.device"):
        hit = sorted(e for e in seen if _under(e, banned))
        assert not hit, f"hessian.kernel_d2metric reaches {hit}"



# ---------------------------------------------------------------------------
# Engine #3, Rys quadrature (`rys/`), and the fused F on it
# (`eri/fock/kernel_frys.py`). `rys/` is the rule and the 2D VRR: off `plan`
# (no [JEngine] row), `ao` and `reference/` (the witnesses), the interpreter
# and every backend. The builder is `kernel_f`'s skeleton with four hooks
# moved, so it may read `kernel_f` and its seams; the writers read the
# rule's device text, a constant of `rys.roots`, and nothing else of it.
# ---------------------------------------------------------------------------

RULES |= {
    "rys": _rule(
        "rys/: engine #3, the Rys rule (host fp64, its device text, a "
        "decimal ground truth) and the 2D VRR as IR into the HGP boundary",
        ("=ir", "rys", "hgp.vrr", "hgp.recurrence"),
        plan="the plan layer keys on a [JEngine] row a Rys class does not have",
        ao="the AO layer is the witness the kernel is interpreted against",
        reference=_GROUND_TRUTH,
        **{"ir.interp": "the rule is injected into the interpreter, never "
                        "built on it"},
        emit="the rule's text is a constant the writers read, not one of them"),
    "frys_builder": _rule(
        "kernel_frys.py: the fused F on Rys, `Target.F` on `Engine.RYS` -- "
        "`kernel_f`'s skeleton and seams with the Rys hooks",
        ("spec", "=ir", "hgp", "rys", "eri.fock.kernel_f",
         "eri.fock.levers.seams"),
        plan="the plan layer refuses Target.F (pin 11)",
        ao="the AO layer is the witness the kernel is interpreted against",
        reference=_GROUND_TRUTH,
        **{"ir.interp":
            "the builder is checked by the interpreter, never built on it"},
        emit="nothing in the produced `Kernel` may be CUDA- or HIP-specific",
        **{"performance.device":
            "the `Kernel` is arch-neutral; the arch enters at emission"}),
}
RULE_OF |= {m: "rys" for m in _modules() if _under(m, "rys")}
RULE_OF["eri.fock.kernel_frys"] = "frys_builder"
EDGES |= {k: frozenset(v) for k, v in {
    "rys": (),
    "rys.roots": (),
    "rys.exact": ("rys.roots",),
    "rys.recurrence": ("hgp.recurrence", "hgp.vrr", "ir", "rys.roots"),
    "eri.fock.kernel_frys": ("eri.fock.kernel_f", "eri.fock.levers.seams",
                             "hgp.recurrence", "hgp.vrr", "ir",
                             "rys.recurrence", "rys.roots", "spec"),
}.items()}
RULES["emit"] = Rule(RULES["emit"].why + ", and the Rys rule's device text "
                     "(`rys.roots.device_text`)",
                     RULES["emit"].may | frozenset(("rys.roots",)),
                     RULES["emit"].must_not)
EDGES["emit._c"] = EDGES["emit._c"] | frozenset(("rys.roots",))
# The F12 fundamental G_m(T, U) (#816): `rys.yukawa` is its fp64 route and
# device text, `rys.yukawa_exact` its decimal ground truth, beside
# `rys.roots` / `rys.exact`. The writers read the device text, as they read
# the Rys rule's; the reference's F12 fundamental reads the decimal truth,
# exactly (`=`), and nothing else of `rys/`, as `rys.exact` is the rule's.
EDGES |= {"rys.yukawa": frozenset(), "rys.yukawa_exact": frozenset()}
RULES["emit"] = Rule(RULES["emit"].why + ", and the F12 fundamental's "
                     "(`rys.yukawa.device_text`, #816)",
                     RULES["emit"].may | frozenset(("=rys.yukawa",)),
                     RULES["emit"].must_not)
EDGES["emit._c"] = EDGES["emit._c"] | frozenset(("rys.yukawa",))
RULES["reference"] = Rule(RULES["reference"].why + ", and the F12 "
                          "fundamental's decimal ground truth "
                          "(`rys.yukawa_exact`, #816), which shares no "
                          "arithmetic with the fp64 route it checks",
                          RULES["reference"].may
                          | frozenset(("=rys.yukawa_exact",)),
                          RULES["reference"].must_not)
EDGES["reference.pq"] = EDGES["reference.pq"] | frozenset(("rys.yukawa_exact",))
RULES["driver"] = Rule(RULES["driver"].why + ", and the fused F on Rys "
                       "through `kernel_frys`, by its entry point only",
                       RULES["driver"].may
                       | frozenset(("eri.fock.kernel_frys",)),
                       RULES["driver"].must_not)
EDGES["emit.__main__"] = (EDGES["emit.__main__"]
                          | frozenset(("eri.fock.kernel_frys",)))


# The split J on Rys (`eri/hjk/kernel_rj.py`): `kernel_hj`'s skeleton through
# its seam (`Nest`, `split_j_kernel`) with the Rys nest, under `hj_builder`'s
# prohibitions; the emit driver names it by its entry point.
RULES |= {
    "rj_builder": _rule(
        "kernel_rj.py: the split J on Rys, `Target.J` on `Engine.RYS` -- "
        "`kernel_hj`'s skeleton through its seam with the Rys nest",
        ("spec", "=ir", "hgp", "rys", "eri.hjk.kernel_hj"),
        plan="the plan layer keys on a [JEngine] row a Rys class does not have",
        ao="the AO layer is the witness the kernel is interpreted against",
        reference=_GROUND_TRUTH,
        **{"ir.interp":
            "the builder is checked by the interpreter, never built on it"},
        emit="nothing in the produced `Kernel` may be CUDA- or HIP-specific",
        **{"performance.device":
            "the `Kernel` is arch-neutral; the arch enters at emission"}),
}
RULE_OF["eri.hjk.kernel_rj"] = "rj_builder"
EDGES["eri.hjk.kernel_rj"] = frozenset(
    ("eri.hjk.kernel_hj", "hgp.vrr", "ir", "rys.recurrence", "rys.roots",
     "spec"))
RULES["driver"] = Rule(RULES["driver"].why + ", and the split J on Rys "
                       "through `kernel_rj`, by its entry point only",
                       RULES["driver"].may
                       | frozenset(("eri.hjk.kernel_rj",)),
                       RULES["driver"].must_not)
EDGES["emit.__main__"] = (EDGES["emit.__main__"]
                          | frozenset(("eri.hjk.kernel_rj",)))


# The split K on Rys (`eri/hjk/kernel_rk.py`): `kernel_hk`'s skeleton through
# its seam (`split_k_kernel`) with `kernel_rj`'s Rys nest, under
# `hk_builder`'s prohibitions; the emit driver names it by its entry point.
RULES |= {
    "rk_builder": _rule(
        "kernel_rk.py: the split K on Rys, `Target.K` on `Engine.RYS` -- "
        "`kernel_hk`'s skeleton through its seam with `kernel_rj`'s Rys nest",
        ("spec", "=ir", "hgp", "rys", "eri.hjk.kernel_hj", "eri.hjk.kernel_hk",
         "eri.hjk.kernel_rj"),
        plan="the plan layer keys on a [JEngine] row a Rys class does not have",
        ao="the AO layer is the witness the kernel is interpreted against",
        reference=_GROUND_TRUTH,
        **{"ir.interp":
            "the builder is checked by the interpreter, never built on it"},
        emit="nothing in the produced `Kernel` may be CUDA- or HIP-specific",
        **{"performance.device":
            "the `Kernel` is arch-neutral; the arch enters at emission"}),
}
RULE_OF["eri.hjk.kernel_rk"] = "rk_builder"
EDGES["eri.hjk.kernel_rk"] = frozenset(
    ("eri.hjk.kernel_hj", "eri.hjk.kernel_hk", "eri.hjk.kernel_rj", "hgp.vrr",
     "ir", "rys.roots", "spec"))
RULES["driver"] = Rule(RULES["driver"].why + ", and the split K on Rys "
                       "through `kernel_rk`, by its entry point only",
                       RULES["driver"].may
                       | frozenset(("eri.hjk.kernel_rk",)),
                       RULES["driver"].must_not)
EDGES["emit.__main__"] = (EDGES["emit.__main__"]
                          | frozenset(("eri.hjk.kernel_rk",)))


# The J, K and fused F nuclear gradients on Rys (`gradient/kernel_grys.py`):
# the HGP gradient builders (`kernel_ghj`, `kernel_ghk`, `kernel_gf`) through
# their seams with the Rys rule and 2D VRR (`rys`, `kernel_rj`'s nest), under
# the HGP gradient builders' prohibitions: checked against `gradient.host`
# and PySCF in the interpreter (`gradient.interpreted`, which runs it).
RULES |= {
    "grys_builder": _rule(
        "kernel_grys.py: the J, K and F gradients on Rys, `Target.J` / `K` / "
        "`F` on `Engine.RYS` at d1 -- `kernel_ghj` / `kernel_ghk` / "
        "`kernel_gf` through their seams with the Rys rule and 2D VRR",
        ("spec", "=ir", "hgp", "rys", "eri.hjk.kernel_hj", "eri.hjk.kernel_rj",
         "gradient.kernel_ghj", "gradient.kernel_ghk", "gradient.kernel_gf"),
        ao=_GRAD_WITNESS, **{"gradient.host": _GRAD_WITNESS},
        plan="the plan layer keys on a [JEngine] row a Rys class does not have",
        mmd="McMurchie-Davidson is another engine (#292)",
        reference=_GROUND_TRUTH, **_NO_MACHINE),
}
RULE_OF["gradient.kernel_grys"] = "grys_builder"
EDGES["gradient.kernel_grys"] = frozenset(
    ("eri.hjk.kernel_hj", "eri.hjk.kernel_rj", "gradient.kernel_gf",
     "gradient.kernel_ghj", "gradient.kernel_ghk", "hgp.recurrence",
     "hgp.vrr", "ir", "rys.recurrence", "rys.roots", "spec"))
RULES["grad_interpreted"] = Rule(
    RULES["grad_interpreted"].why + "; the HGP K gradient and the Rys twins "
    "(`gradient.kernel_grys`), the Rys rule injected from `rys.roots` (the "
    "rule the device's `fj_rys<N>` is bitwise)",
    RULES["grad_interpreted"].may | frozenset(("rys.roots",)),
    RULES["grad_interpreted"].must_not)
EDGES["gradient.interpreted"] = EDGES["gradient.interpreted"] | frozenset(
    ("gradient.kernel_ghk", "gradient.kernel_grys", "rys.roots"))
RULES["driver"] = Rule(RULES["driver"].why + ", and the Rys J, K and F "
                       "gradient ladder through `kernel_grys` "
                       "(`--grad-rys-l`)",
                       RULES["driver"].may
                       | frozenset(("gradient.kernel_grys",)),
                       RULES["driver"].must_not)
EDGES["emit.__main__"] = EDGES["emit.__main__"] | frozenset(
    ("gradient.kernel_grys",))


def test_the_rys_engine_reaches_neither_its_witness_nor_a_machine() -> None:
    graph = _graph()
    for root in ("eri.fock.kernel_frys", "eri.hjk.kernel_rj",
                 "eri.hjk.kernel_rk", "rys.roots", "rys.recurrence",
                 "gradient.kernel_grys"):
        seen: set[str] = set()
        todo = [root]
        while todo:
            for e in graph.get(todo.pop(), set()):
                if e not in seen:
                    seen.add(e)
                    todo.append(e)
        for banned in (_REF, "ao", *_LEFT_AO, "plan", "ir.interp", "emit",
                       "performance.device"):
            hit = sorted(e for e in seen if _under(e, banned))
            assert not hit, f"{root} reaches {hit}"


# ---------------------------------------------------------------------------
# The Rys one-electron kernels, `Target.S`, `T` and `V` on `Engine.RYS`
# (`one_electron.kernel_rys`): the Rys factorisation per primitive pair (the
# rule, `rys.roots`, and the 2D VRR's bra half, `rys.recurrence`) filling
# `kernel_hgp`'s skeleton (its contracted boundary, HRR and scatter). Checked
# in the interpreter against the MMD host matrices, the HGP kernels and
# libcint, so neither `ao`, `one_electron`'s host references, the MMD
# one-electron kernels, the interpreter, a backend, a card nor `reference/`
# may be its ancestor. The generator CLI composes it (`--rys-one-e-l`).
# ---------------------------------------------------------------------------

_MMD_ONE_E_KERNELS = ("one_electron.kernel_s", "one_electron.kernel_t",
                      "one_electron.kernel_v", "one_electron.kernel_mu",
                      "one_electron.kernel_sx")
RULES |= {
    "rys1e_builder": _rule(
        "kernel_rys.py: the Rys one-electron kernels -- key -> IR, the Rys "
        "factorisation per primitive pair into `kernel_hgp`'s contracted "
        "boundary, HRR and scatter, one thread per contracted shell pair",
        ("spec", "=ir", "hgp.vrr", "rys", "=one_electron.kernel_hgp"),
        ao="the MMD host matrices and `ao.pairs.dress` are the witnesses the "
           "kernels are interpreted against: importing either shares "
           "ancestry with them (#20)",
        **{m: "the one-electron host references are the witnesses"
           for m in _ONE_E_HOST},
        **{m: "the MMD one-electron kernels are another engine's"
           for m in _MMD_ONE_E_KERNELS},
        mmd="McMurchie-Davidson is another engine (#292)",
        plan="the plan layer is MMD machinery keyed on a [JEngine] row a Rys "
             "class does not have",
        **{"ir.interp":
            "the builder is checked by the interpreter, never built on it"},
        emit="nothing in the produced `Kernel` may be CUDA- or HIP-specific",
        **{"performance.device":
            "the `Kernel` is arch-neutral; the arch enters at emission"},
        reference=_GROUND_TRUTH),
}
RULE_OF["one_electron.kernel_rys"] = "rys1e_builder"
EDGES["one_electron.kernel_rys"] = frozenset(
    ("hgp.vrr", "ir", "one_electron.kernel_hgp", "rys.recurrence",
     "rys.roots", "spec"))
RULES["driver"] = Rule(RULES["driver"].why + ", and the Rys one-electron "
                       "ladder through `kernel_rys`",
                       RULES["driver"].may
                       | frozenset(("one_electron.kernel_rys",)),
                       RULES["driver"].must_not)
EDGES["emit.__main__"] = EDGES["emit.__main__"] | frozenset(
    ("one_electron.kernel_rys",))


# ---------------------------------------------------------------------------
# The overlap gradient on HGP (`gradient.kernel_hgs`): `kernel_hgp`'s VRR /
# HRR machinery (`table_dags`, `vrr_dag`) and `kernel_g1e`'s weights, checked
# against `gradient.host` (and `gs_`) in the interpreter. The generator CLI
# writes its ladder (`--hgp-grad-l`).
# ---------------------------------------------------------------------------

RULES |= {
    "hgs_builder": _rule(
        "kernel_hgs.py: the HGP overlap-gradient kernel -- key -> IR, "
        "`kernel_hgp`'s overlap VRR and contracted HRR over three tables, "
        "`kernel_g1e`'s weights from M",
        ("spec", "=ir", "hgp.hrr", "hgp.recurrence", "hgp.vrr",
         "=one_electron.kernel_hgp", "gradient.kernel_g1e"),
        ao=_GRAD_WITNESS, **{"gradient.host": _GRAD_WITNESS},
        reference=_GROUND_TRUTH, **_NO_MACHINE),
}
RULE_OF["gradient.kernel_hgs"] = "hgs_builder"
EDGES["gradient.kernel_hgs"] = frozenset(
    ("gradient.kernel_g1e", "hgp.hrr", "hgp.recurrence", "hgp.vrr", "ir",
     "one_electron.kernel_hgp", "spec"))
RULES["driver"] = Rule(RULES["driver"].why + ", and the HGP overlap-"
                       "gradient ladder through `kernel_hgs`",
                       RULES["driver"].may
                       | frozenset(("gradient.kernel_hgs",)),
                       RULES["driver"].must_not)
EDGES["emit.__main__"] = EDGES["emit.__main__"] | frozenset(
    ("gradient.kernel_hgs",))


# ---------------------------------------------------------------------------
# The dipole gradient on HGP (`gradient.kernel_hgmu`): `kernel_hgs`'s three
# tables with `hmu_`'s operator moved onto the ket -- `kernel_hgp`'s VRR /
# HRR machinery and `kernel_g1e`'s weights, checked against `gradient.host`
# (and `gmu_`) in the interpreter. The generator CLI writes its ladder
# (`--hgp-grad-l`).
# ---------------------------------------------------------------------------

RULES |= {
    "hgmu_builder": _rule(
        "kernel_hgmu.py: the HGP dipole-gradient kernel -- key -> IR, "
        "`kernel_hgp`'s overlap VRR and contracted HRR over three tables, "
        "the operator moved onto the ket, `kernel_g1e`'s weights from M",
        ("spec", "=ir", "hgp.hrr", "hgp.recurrence", "hgp.vrr",
         "=one_electron.kernel_hgp", "gradient.kernel_g1e"),
        ao=_GRAD_WITNESS, **{"gradient.host": _GRAD_WITNESS},
        reference=_GROUND_TRUTH, **_NO_MACHINE),
}
RULE_OF["gradient.kernel_hgmu"] = "hgmu_builder"
EDGES["gradient.kernel_hgmu"] = frozenset(
    ("gradient.kernel_g1e", "hgp.hrr", "hgp.recurrence", "hgp.vrr", "ir",
     "one_electron.kernel_hgp", "spec"))
RULES["driver"] = Rule(RULES["driver"].why + ", and the HGP dipole-"
                       "gradient ladder through `kernel_hgmu`",
                       RULES["driver"].may
                       | frozenset(("gradient.kernel_hgmu",)),
                       RULES["driver"].must_not)
EDGES["emit.__main__"] = EDGES["emit.__main__"] | frozenset(
    ("gradient.kernel_hgmu",))


# ---------------------------------------------------------------------------
# The quadrupole gradient on HGP (`gradient.kernel_hgquad`): `kernel_hgmu`'s
# shape with `hquad_`'s operator -- `kernel_hgp`'s VRR / HRR machinery and
# `kernel_g1e`'s weights and locals pool, checked against `gradient.host`
# (and `gquad_`) in the interpreter. The generator CLI writes it on
# `--hgp-grad-l`.
# ---------------------------------------------------------------------------

RULES |= {
    "hgquad_builder": _rule(
        "kernel_hgquad.py: the HGP quadrupole-gradient kernel -- key -> IR, "
        "`kernel_hgp`'s overlap VRR and contracted HRR over three tables, "
        "the operator moved onto the ket, `kernel_g1e`'s weights from M",
        ("spec", "=ir", "hgp.hrr", "hgp.recurrence", "hgp.vrr",
         "=one_electron.kernel_hgp", "gradient.kernel_g1e"),
        ao=_GRAD_WITNESS, **{"gradient.host": _GRAD_WITNESS},
        reference=_GROUND_TRUTH, **_NO_MACHINE),
}
RULE_OF["gradient.kernel_hgquad"] = "hgquad_builder"
EDGES["gradient.kernel_hgquad"] = frozenset(
    ("gradient.kernel_g1e", "hgp.hrr", "hgp.recurrence", "hgp.vrr", "ir",
     "one_electron.kernel_hgp", "spec"))
RULES["driver"] = Rule(RULES["driver"].why + ", and the HGP quadrupole-"
                       "gradient ladder through `kernel_hgquad`",
                       RULES["driver"].may
                       | frozenset(("gradient.kernel_hgquad",)),
                       RULES["driver"].must_not)
EDGES["emit.__main__"] = EDGES["emit.__main__"] | frozenset(
    ("gradient.kernel_hgquad",))


def test_the_rys1e_builder_reaches_neither_its_witnesses_nor_mmd() -> None:
    graph = _graph()
    seen: set[str] = set()
    todo = ["one_electron.kernel_rys"]
    while todo:
        for e in graph.get(todo.pop(), set()):
            if e not in seen:
                seen.add(e)
                todo.append(e)
    assert {"one_electron.kernel_hgp", "rys.recurrence", "rys.roots",
            "hgp.hrr"} <= seen
    for banned in (_REF, "ao", *_LEFT_AO, "ir.interp", "emit", "plan", "mmd",
                   "performance.device", "eri", *_MMD_ONE_E_KERNELS):
        hit = sorted(e for e in seen if _under(e, banned))
        assert not hit, f"kernel_rys reaches {hit}"


# ---------------------------------------------------------------------------
# The kinetic gradient on HGP, `Target.T` at d1 on `Engine.HGP`
# (`gradient.kernel_hgt`): `kernel_hgp`'s VRR, HRR and kinetic combination
# on six weighted contracted tables, `kernel_g1e`'s weight rule and atomics.
# Checked in the interpreter against `gradient.host` and libcint, so neither
# `gradient.host`, `ao`, the interpreter, a backend, a card nor `reference/`
# may be its ancestor. The generator CLI writes its ladder (`--hgp-grad-l`).
# ---------------------------------------------------------------------------

RULES |= {
    "hgt_builder": _rule(
        "kernel_hgt.py: the kinetic-energy gradient on HGP -- key -> IR, "
        "`kernel_hgp`'s VRR / HRR DAGs and kinetic combination on weighted "
        "contracted tables, `kernel_g1e`'s weights and atomics",
        ("spec", "=ir", "hgp.hrr", "hgp.vrr", "hgp.recurrence",
         "=one_electron.kernel_hgp", "gradient.kernel_g1e"),
        ao=_GRAD_WITNESS, **{"gradient.host": _GRAD_WITNESS},
        reference=_GROUND_TRUTH, **_NO_MACHINE),
}
RULE_OF["gradient.kernel_hgt"] = "hgt_builder"
EDGES["gradient.kernel_hgt"] = frozenset(
    ("gradient.kernel_g1e", "hgp.hrr", "hgp.recurrence", "hgp.vrr", "ir",
     "one_electron.kernel_hgp", "spec"))
RULES["driver"] = Rule(RULES["driver"].why + ", and the HGP kinetic-gradient "
                       "ladder through `kernel_hgt`",
                       RULES["driver"].may
                       | frozenset(("gradient.kernel_hgt",)),
                       RULES["driver"].must_not)
EDGES["emit.__main__"] = EDGES["emit.__main__"] | frozenset(
    ("gradient.kernel_hgt",))


def test_the_hgt_builder_reaches_neither_its_witnesses_nor_a_machine() -> None:
    graph = _graph()
    seen: set[str] = set()
    todo = ["gradient.kernel_hgt"]
    while todo:
        for e in graph.get(todo.pop(), set()):
            if e not in seen:
                seen.add(e)
                todo.append(e)
    assert {"one_electron.kernel_hgp", "gradient.kernel_g1e", "hgp.hrr",
            "hgp.vrr"} <= seen
    for banned in (_REF, "ao", "gradient.host", "ir.interp", "emit",
                   "performance.device"):
        hit = sorted(e for e in seen if _under(e, banned))
        assert not hit, f"kernel_hgt reaches {hit}"


# The DF metric on Rys (`eri/density_fit/kernel_rmetric.py`): `kernel_hgp`'s
# metric skeleton (`metric_kernel`) with the Rys rule and 2D VRR of
# `rys.recurrence` as the record-pair body, under `hgp_df_builder`'s
# prohibitions; the metric adapter takes it on `engine=RYS` and the emit
# driver names it by its entry point.
RULES |= {
    "rys_metric_builder": _rule(
        "kernel_rmetric.py: the DF metric on Rys, `Target.METRIC` on "
        "`Engine.RYS` -- `kernel_hgp`'s metric skeleton with the Rys nest",
        ("spec", "=ir", "hgp", "rys", "eri.density_fit.kernel_hgp"),
        plan="the plan layer keys on a [JEngine] row a Rys class does not have",
        ao="`ao.metric` is the witness the kernel is interpreted against: "
           "importing it shares ancestry (#20)",
        mmd="the other engine: the MMD kernel is this builder's "
            "cross-engine witness, not its ancestor",
        **{"eri.density_fit.kernel_metric":
            "the MMD metric builder reaches `plan/`",
           "ir.interp":
            "the builder is checked by the interpreter, never built on it"},
        emit="nothing in the produced `Kernel` may be CUDA- or HIP-specific",
        **{"performance.device":
            "the `Kernel` is arch-neutral; the arch enters at emission"},
        reference=_GROUND_TRUTH),
}
RULE_OF["eri.density_fit.kernel_rmetric"] = "rys_metric_builder"
EDGES["eri.density_fit.kernel_rmetric"] = frozenset(
    ("eri.density_fit.kernel_hgp", "hgp.vrr", "ir", "rys.recurrence",
     "rys.roots", "spec"))
RULES["metric_adapter"] = Rule(RULES["metric_adapter"].why + ", and on "
                               "`engine=RYS` the Rys builder `kernel_rmetric`",
                               RULES["metric_adapter"].may
                               | frozenset(("eri.density_fit.kernel_rmetric",)),
                               RULES["metric_adapter"].must_not)
EDGES["eri.density_fit.metric_drive"] = (
    EDGES["eri.density_fit.metric_drive"]
    | frozenset(("eri.density_fit.kernel_rmetric",)))
RULES["driver"] = Rule(RULES["driver"].why + ", and the DF metric on Rys "
                       "through `kernel_rmetric`, by its entry point only",
                       RULES["driver"].may
                       | frozenset(("eri.density_fit.kernel_rmetric",)),
                       RULES["driver"].must_not)
EDGES["emit.__main__"] = (EDGES["emit.__main__"]
                          | frozenset(("eri.density_fit.kernel_rmetric",)))


def test_the_rys_metric_builder_reaches_neither_the_plan_nor_the_mmd_engine(
        ) -> None:
    graph = _graph()
    seen: set[str] = set()
    todo = ["eri.density_fit.kernel_rmetric"]
    while todo:
        for e in graph.get(todo.pop(), set()):
            if e not in seen:
                seen.add(e)
                todo.append(e)
    assert {"rys.recurrence", "rys.roots", "eri.density_fit.kernel_hgp"} <= seen
    for banned in (_REF, "plan", "mmd", "ao", *_LEFT_AO, "ir.interp", "emit",
                   "performance.device", "eri.density_fit.kernel_metric"):
        hit = sorted(e for e in seen if _under(e, banned))
        assert not hit, f"kernel_rmetric reaches {hit}"



# ---------------------------------------------------------------------------
# The three-center DF integral on Rys quadrature, `Target.ERI3` on
# `Engine.RYS` (`eri.density_fit.kernel_reri3`): the Rys rule and its 2D VRR
# (`rys.recurrence`, a single-centre ket) filling `kernel_hgp`'s `(mn|P)`
# skeleton (`three_center_kernel`: the bra record, the HRR and the scatter).
# Checked in the interpreter against the MMD host, the MMD and HGP kernels
# and libcint, so neither `ao`, the hosts, the MMD builders, the plan, the
# interpreter, a backend, a card nor `reference/` may be its ancestor. The
# adapter (`eri3_drive`, `engine=RYS`) and the generator CLI
# (`--rys-eri3-l`) compose it.
# ---------------------------------------------------------------------------

RULES |= {
    "rys_df_builder": _rule(
        "kernel_reri3.py: the three-center DF integral by Rys quadrature -- "
        "key -> IR, the Rys rule and 2D VRR of `rys.recurrence` into "
        "`kernel_hgp`'s `(mn|P)` skeleton (bra record, HRR, scatter)",
        ("spec", "=ir", "hgp.vrr", "rys", "=eri.density_fit.kernel_hgp"),
        plan=RULES["hgp"].must_not["plan"],
        ao="`ao.eri3` is the witness the kernel is interpreted against: "
           "importing it shares ancestry (#20)",
        mmd="McMurchie-Davidson is another engine, a cross-engine witness",
        **{"eri.density_fit.kernel_metric":
            "the MMD metric builder reaches `plan/`",
           "eri.density_fit.kernel_eri3":
            "the MMD three-center builder is a witness, not an ancestor",
           "eri.density_fit.eri3": "the host is the witness",
           "ir.interp":
            "the builder is checked by the interpreter, never built on it"},
        emit="nothing in the produced `Kernel` may be CUDA- or HIP-specific",
        **{"performance.device":
            "the `Kernel` is arch-neutral; the arch enters at emission"},
        reference=_GROUND_TRUTH),
}
RULE_OF["eri.density_fit.kernel_reri3"] = "rys_df_builder"
EDGES["eri.density_fit.kernel_reri3"] = frozenset(
    ("eri.density_fit.kernel_hgp", "hgp.vrr", "ir", "rys.recurrence",
     "rys.roots", "spec"))
RULES["eri3_adapter"] = Rule(RULES["eri3_adapter"].why + ", and on "
                             "`engine=RYS` the Rys builder `kernel_reri3`",
                             RULES["eri3_adapter"].may
                             | frozenset(("eri.density_fit.kernel_reri3",)),
                             RULES["eri3_adapter"].must_not)
EDGES["eri.density_fit.eri3_drive"] = EDGES["eri.density_fit.eri3_drive"] | (
    frozenset(("eri.density_fit.kernel_reri3",)))
RULES["driver"] = Rule(RULES["driver"].why + ", and the Rys three-center "
                       "ladder through `eri.density_fit.kernel_reri3`",
                       RULES["driver"].may
                       | frozenset(("eri.density_fit.kernel_reri3",)),
                       RULES["driver"].must_not)
EDGES["emit.__main__"] = EDGES["emit.__main__"] | frozenset(
    ("eri.density_fit.kernel_reri3",))


def test_the_rys_df_builder_reaches_neither_its_witnesses_nor_mmd() -> None:
    graph = _graph()
    seen: set[str] = set()
    todo = ["eri.density_fit.kernel_reri3"]
    while todo:
        for e in graph.get(todo.pop(), set()):
            if e not in seen:
                seen.add(e)
                todo.append(e)
    assert {"eri.density_fit.kernel_hgp", "rys.recurrence", "rys.roots",
            "hgp.hrr"} <= seen
    for banned in (_REF, "ao", *_LEFT_AO, "ir.interp", "emit", "plan", "mmd",
                   "performance.device", "eri.density_fit.kernel_eri3",
                   "eri.density_fit.kernel_metric", "eri.density_fit.eri3"):
        hit = sorted(e for e in seen if _under(e, banned))
        assert not hit, f"kernel_reri3 reaches {hit}"


# ---------------------------------------------------------------------------
# The DF metric gradient on the HGP engine (`gradient.kernel_hgmetric`): the
# Cartesian rule on the bra by `kernel_hgp`'s VRR ket body, `kernel_gmetric`'s
# parameters, weights and notes restated -- so, like `kernel_hgp`, it reaches
# neither the plan nor the MMD engine, nor its witnesses.
# ---------------------------------------------------------------------------

RULES |= {
    "hgmetric_builder": _rule(
        "kernel_hgmetric.py: the DF metric gradient kernel on the HGP engine "
        "-- key -> IR, `kernel_hgp`'s VRR ket body on `hgp.vrr`'s DAG of the "
        "bra one up and one down, `kernel_gmetric`'s parameters, weights and "
        "scatter restated",
        ("spec", "=ir", "hgp", "eri.density_fit.kernel_hgp"),
        plan=RULES["hgp"].must_not["plan"],
        ao=_GRAD_WITNESS, **{"gradient.host_df": _GRAD_WITNESS},
        mmd="the other engine: the MMD gradient kernel is this builder's "
            "cross-engine witness, not its ancestor",
        **{"gradient.kernel_gmetric":
            "the MMD metric gradient builder reaches `plan/`; its parameters "
            "are restated",
           "gradient.kernel_g1e":
            "it reaches `mmd/` and `plan/`; its weights and notes are "
            "restated"},
        reference=_GROUND_TRUTH, **_NO_MACHINE),
}
RULE_OF["gradient.kernel_hgmetric"] = "hgmetric_builder"
EDGES["gradient.kernel_hgmetric"] = frozenset(
    ("eri.density_fit.kernel_hgp", "hgp.recurrence", "hgp.vrr", "ir",
     "spec"))
# The generator CLI writes its ladder (`--hgp-grad-metric-l`).
RULES["driver"] = Rule(RULES["driver"].why + ", and the HGP metric gradient "
                       "ladder through `kernel_hgmetric`",
                       RULES["driver"].may
                       | frozenset(("gradient.kernel_hgmetric",)),
                       RULES["driver"].must_not)
EDGES["emit.__main__"] = EDGES["emit.__main__"] | frozenset(
    ("gradient.kernel_hgmetric",))


def test_the_hgmetric_builder_reaches_neither_the_plan_nor_the_mmd_engine(
        ) -> None:
    graph = _graph()
    seen: set[str] = set()
    todo = ["gradient.kernel_hgmetric"]
    while todo:
        for e in graph.get(todo.pop(), set()):
            if e not in seen:
                seen.add(e)
                todo.append(e)
    assert {"eri.density_fit.kernel_hgp", "hgp.vrr"} <= seen
    for banned in (_REF, "plan", "mmd", "ao", *_LEFT_AO, "ir.interp", "emit",
                   "performance.device", "gradient.host_df",
                   "gradient.kernel_gmetric", "gradient.kernel_g1e"):
        hit = sorted(e for e in seen if _under(e, banned))
        assert not hit, f"kernel_hgmetric reaches {hit}"


# The DF gradients on Rys quadrature (`gradient.kernel_rgmetric`,
# `gradient.kernel_rgeri3`): the HGP twins' seams
# (`kernel_hgmetric.metric_gradient_kernel`,
# `kernel_hgeri3.three_center_gradient_kernel`) with `rys.recurrence`'s rule
# and root loop as the values -- so, like the HGP twins and `kernel_reri3`,
# they reach neither the plan nor the MMD engine, nor their witnesses.
# ---------------------------------------------------------------------------

for _mod, _twin, _what in (
        ("gradient.kernel_rgmetric", "gradient.kernel_hgmetric",
         "the DF metric gradient"),
        ("gradient.kernel_rgeri3", "gradient.kernel_hgeri3",
         "the three-center DF gradient")):
    _key = _mod.rpartition(".kernel_")[2] + "_builder"
    RULES[_key] = _rule(
        f"{_mod.rpartition('.')[2]}.py: {_what} kernel on Rys quadrature -- "
        f"key -> IR, the HGP twin's seam (`{_twin}`) with the Rys rule and "
        "2D VRR as its per-record values",
        ("spec", "=ir", "hgp", "rys", "eri.density_fit.kernel_hgp", _twin),
        plan=RULES["hgp"].must_not["plan"],
        ao=_GRAD_WITNESS, **{"gradient.host_df": _GRAD_WITNESS},
        mmd="the other engine: the MMD gradient kernels are this builder's "
            "cross-engine witnesses, not its ancestors",
        **{"gradient.kernel_gmetric": "reaches `plan/`; a witness",
           "gradient.kernel_geri3": "reaches `plan/`; a witness",
           "gradient.kernel_g1e": "reaches the MMD engine"},
        reference=_GROUND_TRUTH, **_NO_MACHINE)
    RULE_OF[_mod] = _key
RULES["driver"] = Rule(RULES["driver"].why + ", and the Rys DF gradient "
                       "ladders through `kernel_rgmetric`, `kernel_rgeri3`",
                       RULES["driver"].may
                       | frozenset(("gradient.kernel_rgmetric",
                                    "gradient.kernel_rgeri3")),
                       RULES["driver"].must_not)
EDGES["gradient.kernel_rgmetric"] = frozenset(
    ("eri.density_fit.kernel_hgp", "gradient.kernel_hgmetric",
     "hgp.recurrence", "ir", "rys.recurrence", "rys.roots", "spec"))
EDGES["gradient.kernel_rgeri3"] = frozenset(
    ("eri.density_fit.kernel_hgp", "gradient.kernel_hgeri3", "hgp.recurrence",
     "hgp.vrr", "ir", "rys.recurrence", "rys.roots", "spec"))
EDGES["emit.__main__"] = EDGES["emit.__main__"] | frozenset(
    ("gradient.kernel_rgmetric", "gradient.kernel_rgeri3"))


def _rys_df_gradient_reach(mod: str) -> None:
    graph = _graph()
    seen: set[str] = set()
    todo = [mod]
    while todo:
        for e in graph.get(todo.pop(), set()):
            if e not in seen:
                seen.add(e)
                todo.append(e)
    assert {"rys.recurrence", "rys.roots", "hgp.vrr"} <= seen
    for banned in (_REF, "plan", "mmd", "ao", *_LEFT_AO, "ir.interp", "emit",
                   "performance.device", "gradient.host_df",
                   "gradient.kernel_gmetric", "gradient.kernel_geri3",
                   "gradient.kernel_g1e"):
        hit = sorted(e for e in seen if _under(e, banned))
        assert not hit, f"{mod} reaches {hit}"


def test_the_rys_metric_gradient_builder_reaches_neither_plan_nor_mmd(
        ) -> None:
    _rys_df_gradient_reach("gradient.kernel_rgmetric")


def test_the_rys_eri3_gradient_builder_reaches_neither_plan_nor_mmd(
        ) -> None:
    _rys_df_gradient_reach("gradient.kernel_rgeri3")


# ---------------------------------------------------------------------------
# The uncontracted DF metric derivative (`gradient.kernel_ipmetric`, #693):
# `kernel_gmetric`'s tower and launch, `kernel_metric`'s `s_aux`, and the
# single-center tables -- its witness `gradient.host_df` never. The generator
# CLI writes its ladder (`--ip-metric-l`).
# ---------------------------------------------------------------------------

RULES["ipmetric_builder"] = _rule(
    "kernel_ipmetric.py: the uncontracted DF metric derivative -- key -> IR, "
    "`kernel_gmetric`'s tower one order up and its rolled per-axis form, "
    "the elements stored in place of their contraction",
    ("spec", "=ir", "mmd.e_fragment", "mmd.recurrence", "plan",
     "gradient.kernel_gmetric", "eri.density_fit.kernel_metric"),
    ao=_GRAD_WITNESS, **{"gradient.host_df": _GRAD_WITNESS},
    reference=_GROUND_TRUTH, **_NO_MACHINE)
RULE_OF["gradient.kernel_ipmetric"] = "ipmetric_builder"
EDGES["gradient.kernel_ipmetric"] = frozenset(
    ("eri.density_fit.kernel_metric", "gradient.kernel_gmetric", "ir",
     "mmd.e_fragment", "mmd.recurrence", "plan.targets", "spec"))
RULES["driver"] = Rule(RULES["driver"].why + ", and the uncontracted DF "
                       "metric derivative ladder through `kernel_ipmetric`",
                       RULES["driver"].may
                       | frozenset(("gradient.kernel_ipmetric",)),
                       RULES["driver"].must_not)
EDGES["emit.__main__"] = EDGES["emit.__main__"] | frozenset(
    ("gradient.kernel_ipmetric",))


def test_the_ipmetric_builder_reaches_neither_its_witness_nor_a_machine(
        ) -> None:
    graph = _graph()
    seen: set[str] = set()
    todo = ["gradient.kernel_ipmetric"]
    while todo:
        for e in graph.get(todo.pop(), set()):
            if e not in seen:
                seen.add(e)
                todo.append(e)
    assert {"mmd.e_fragment", "mmd.recurrence", "plan.pipeline"} <= seen
    for banned in (_REF, "ao", *_LEFT_AO, "gradient.host", "gradient.host_df",
                   "ir.interp", "emit", "performance.device"):
        hit = sorted(e for e in seen if _under(e, banned))
        assert not hit, f"gradient.kernel_ipmetric reaches {hit}"


# ---------------------------------------------------------------------------
# The one-electron derivative matrices (`hessian.kernel_ip1e`, #687): S, T,
# V at d1 in matrix form, on `kernel_g1e`'s record head, rules and rolled
# sums and `kernel_v`'s plan, checked against `gradient.host`'s `*_ip1` /
# `potential_rinv` in the interpreter. The generator CLI writes its ladder
# (`--ip-one-e-l`).
# ---------------------------------------------------------------------------

RULES |= {
    "ip1e_builder": _rule(
        "kernel_ip1e.py: the one-electron derivative-matrix kernels -- key "
        "-> IR, `kernel_g1e`'s record head, rules and rolled sums, `V`'s "
        "`[t]^(0)` by the plan layer one order up (`kernel_v.v_plan`, "
        "`recurrence`)",
        ("spec", "=ir", "mmd.e_fragment", "mmd.recurrence", "plan",
         "one_electron.kernel_v", "gradient.kernel_g1e"),
        ao=_GRAD_WITNESS, **{"gradient.host": _GRAD_WITNESS},
        reference=_GROUND_TRUTH, **_NO_MACHINE),
}
RULE_OF["hessian.kernel_ip1e"] = "ip1e_builder"
EDGES["hessian.kernel_ip1e"] = frozenset(
    ("gradient.kernel_g1e", "ir", "mmd.e_fragment", "mmd.recurrence",
     "one_electron.kernel_v", "plan.targets", "spec"))
RULES["driver"] = Rule(RULES["driver"].why + ", and the one-electron "
                       "derivative-matrix ladder through `kernel_ip1e`",
                       RULES["driver"].may
                       | frozenset(("hessian.kernel_ip1e",)),
                       RULES["driver"].must_not)
EDGES["emit.__main__"] = EDGES["emit.__main__"] | frozenset(
    ("hessian.kernel_ip1e",))


def test_the_ip1e_builder_reaches_neither_its_witness_nor_a_machine(
        ) -> None:
    graph = _graph()
    seen: set[str] = set()
    todo = ["hessian.kernel_ip1e"]
    while todo:
        for e in graph.get(todo.pop(), set()):
            if e not in seen:
                seen.add(e)
                todo.append(e)
    assert {"gradient.kernel_g1e", "one_electron.kernel_v"} <= seen
    for banned in (_REF, "ao", *_LEFT_AO, "ir.interp", "emit",
                   "performance.device", "gradient.host"):
        hit = sorted(e for e in seen if _under(e, banned))
        assert not hit, f"kernel_ip1e reaches {hit}"


# ---------------------------------------------------------------------------
# The dipole and quadrupole gradients: `gradient.kernel_gmu` (DIPOLE /
# QUADRUPOLE at d1) on `kernel_g1e`'s record head, weights and axis tables,
# checked against `gradient.host.multipole_gradient` in the interpreter.
# The generator CLI writes its ladder (`--grad-mu-l`).
# ---------------------------------------------------------------------------

RULES |= {
    "gmu_builder": _rule(
        "kernel_gmu.py: the dipole and quadrupole gradient kernels -- key -> "
        "IR, `kernel_g1e`'s record head, weights and per-axis tables, the "
        "Hermite moments about the origin spelled inline",
        ("spec", "=ir", "mmd.e_fragment", "gradient.kernel_g1e"),
        ao=_GRAD_WITNESS, **{"gradient.host": _GRAD_WITNESS},
        reference=_GROUND_TRUTH, **_NO_MACHINE),
}
RULE_OF["gradient.kernel_gmu"] = "gmu_builder"
EDGES["gradient.kernel_gmu"] = frozenset(
    ("gradient.kernel_g1e", "ir", "mmd.e_fragment", "spec"))
RULES["driver"] = Rule(RULES["driver"].why + ", and the moment-gradient "
                       "ladder through `kernel_gmu`",
                       RULES["driver"].may
                       | frozenset(("gradient.kernel_gmu",)),
                       RULES["driver"].must_not)
EDGES["emit.__main__"] = EDGES["emit.__main__"] | frozenset(
    ("gradient.kernel_gmu",))


# The dipole and quadrupole Hessians: `hessian.kernel_d2mu` (DIPOLE /
# QUADRUPOLE at d2), `kernel_h1e`'s operated factors on `kernel_gmu`'s
# moments and `kernel_g1e`'s record head, checked against
# `hessian.host_1e.multipole_hessian` in the interpreter. The generator CLI
# writes its ladder (`--hess-mu-l`).
RULES |= {
    "d2mu_builder": _rule(
        "kernel_d2mu.py: the dipole and quadrupole Hessian kernels -- key "
        "-> IR, `kernel_g1e`'s record head, weights and per-axis tables, "
        "`kernel_gmu`'s Hermite moments and `kernel_h1e`'s per-axis "
        "operators",
        ("spec", "=ir", "mmd.e_fragment", "gradient.kernel_g1e",
         "gradient.kernel_gmu", "hessian.kernel_h1e"),
        ao=_HESS_1E_WITNESS, **{"hessian.host_1e": _HESS_1E_WITNESS,
                                "gradient.host": _HESS_1E_WITNESS},
        reference=_GROUND_TRUTH, **_NO_MACHINE),
}
RULE_OF["hessian.kernel_d2mu"] = "d2mu_builder"
EDGES["hessian.kernel_d2mu"] = frozenset(
    ("gradient.kernel_g1e", "gradient.kernel_gmu", "hessian.kernel_h1e",
     "ir", "mmd.e_fragment", "spec"))
RULES["driver"] = Rule(RULES["driver"].why + ", and the moment-Hessian "
                       "ladder through `kernel_d2mu`",
                       RULES["driver"].may
                       | frozenset(("hessian.kernel_d2mu",)),
                       RULES["driver"].must_not)
EDGES["emit.__main__"] = EDGES["emit.__main__"] | frozenset(
    ("hessian.kernel_d2mu",))


# The one-electron Hessians on HGP: `hessian.kernel_hgd2` (S, T, V at d2 on
# Engine.HGP), the rule applied twice on `kernel_hgp`'s VRR / contracted HRR
# machinery, `kernel_g1e`'s weights and locals pool and `kernel_h1e`'s
# precondition note, checked against `hessian.host_1e` (and `d2s_`, `d2t_`,
# `d2v_`) in the interpreter. The generator CLI writes its ladder
# (`--hgp-hess-l`).
RULES |= {
    "hgd2_builder": _rule(
        "kernel_hgd2.py: the HGP one-electron Hessian kernels -- key -> IR, "
        "`kernel_hgp`'s VRR and contracted HRR over one table per weight, "
        "`kernel_g1e`'s weights from M",
        ("spec", "=ir", "hgp.hrr", "hgp.recurrence", "hgp.vrr",
         "=one_electron.kernel_hgp", "gradient.kernel_g1e",
         "hessian.kernel_h1e"),
        ao=_HESS_1E_WITNESS, **{"hessian.host_1e": _HESS_1E_WITNESS,
                                "gradient.host": _HESS_1E_WITNESS},
        reference=_GROUND_TRUTH, **_NO_MACHINE),
}
RULE_OF["hessian.kernel_hgd2"] = "hgd2_builder"
EDGES["hessian.kernel_hgd2"] = frozenset(
    ("gradient.kernel_g1e", "hessian.kernel_h1e", "hgp.hrr",
     "hgp.recurrence", "hgp.vrr", "ir", "one_electron.kernel_hgp", "spec"))
RULES["driver"] = Rule(RULES["driver"].why + ", and the HGP one-electron "
                       "Hessian ladder through `kernel_hgd2`",
                       RULES["driver"].may
                       | frozenset(("hessian.kernel_hgd2",)),
                       RULES["driver"].must_not)
EDGES["emit.__main__"] = EDGES["emit.__main__"] | frozenset(
    ("hessian.kernel_hgd2",))


def test_the_hgd2_builder_reaches_neither_its_witness_nor_a_machine(
        ) -> None:
    graph = _graph()
    seen: set[str] = set()
    todo = ["hessian.kernel_hgd2"]
    while todo:
        for e in graph.get(todo.pop(), set()):
            if e not in seen:
                seen.add(e)
                todo.append(e)
    assert {"one_electron.kernel_hgp", "hgp.recurrence"} <= seen
    for banned in (_REF, "ao", *_LEFT_AO, "ir.interp", "emit",
                   "performance.device", "gradient.host", "hessian.host_1e"):
        hit = sorted(e for e in seen if _under(e, banned))
        assert not hit, f"kernel_hgd2 reaches {hit}"


def test_the_d2mu_builder_reaches_neither_its_witness_nor_a_machine(
        ) -> None:
    graph = _graph()
    seen: set[str] = set()
    todo = ["hessian.kernel_d2mu"]
    while todo:
        for e in graph.get(todo.pop(), set()):
            if e not in seen:
                seen.add(e)
                todo.append(e)
    assert {"gradient.kernel_gmu", "hessian.kernel_h1e"} <= seen
    for banned in (_REF, "ao", *_LEFT_AO, "ir.interp", "emit",
                   "performance.device", "gradient.host", "hessian.host_1e"):
        hit = sorted(e for e in seen if _under(e, banned))
        assert not hit, f"kernel_d2mu reaches {hit}"


def test_the_gmu_builder_reaches_neither_its_witness_nor_a_machine() -> None:
    graph = _graph()
    seen: set[str] = set()
    todo = ["gradient.kernel_gmu"]
    while todo:
        for e in graph.get(todo.pop(), set()):
            if e not in seen:
                seen.add(e)
                todo.append(e)
    assert "gradient.kernel_g1e" in seen
    for banned in (_REF, "ao", *_LEFT_AO, "ir.interp", "emit",
                   "performance.device", "gradient.host"):
        hit = sorted(e for e in seen if _under(e, banned))
        assert not hit, f"kernel_gmu reaches {hit}"



# ---------------------------------------------------------------------------
# The Coulomb derivative matrix (#688): `hessian.kernel_jx` (JX at d1, the
# ip1 bra half) on `kernel_g1e`'s record head and rolled derivative sums and
# `kernel_gjab`'s raised [p|q] class, checked against `hessian.host_jx` in
# the interpreter; `host_jx` on the AO layer and the Coulomb references'
# kets and derivative kets. The generator CLI writes the ladder (`--jx-l`).
# ---------------------------------------------------------------------------

_JX_WITNESS = ("`hessian.host_jx` is the witness the kernel is interpreted "
               "against and `ao` the layer it reads: importing either shares "
               "ancestry with it (#20)")
RULES |= {
    "hessian_host_jx": _rule(
        "hessian/host_jx.py: the Coulomb derivative matrix J^X and its ip1 "
        "bra half J1 on the AO layer -- kernel_jx's witness -- from the "
        "undressed E (`mmd.hermite`), the gradient reference's kets and J_p "
        "(`gradient.host`), the Hessian reference's derivative kets "
        "(`hessian.host`) and the nucleus type; `[t]^(0)` injected",
        ("ao", "mmd.hermite", "gradient.host", "hessian.host",
         "one_electron.potential"),
        reference=_GROUND_TRUTH,
        **{"=ir": "a host reference is arithmetic, not instructions",
           "plan": "the reference recurses directly; the plan is what the "
                   "kernels it checks are built on",
           "hessian.kernel_jx": "the kernel is what this module checks"}),
    "jx_builder": _rule(
        "kernel_jx.py: the ip1 bra half of the Coulomb derivative matrix -- "
        "key -> IR, `kernel_g1e`'s record head and rolled derivative sums, "
        "`kernel_gjab`'s raised [p|q] class, `e_fragment`'s row index",
        ("spec", "=ir", "plan", "mmd.e_fragment", "gradient.kernel_g1e",
         "gradient.kernel_gjab"),
        ao=_JX_WITNESS, **{"hessian.host_jx": _JX_WITNESS,
                           "hessian.host": _JX_WITNESS,
                           "gradient.host": _JX_WITNESS},
        reference=_GROUND_TRUTH, **_NO_MACHINE),
}
RULE_OF |= {
    "hessian.host_jx": "hessian_host_jx",
    "hessian.kernel_jx": "jx_builder",
}
EDGES |= {k: frozenset(v) for k, v in {
    "hessian.host_jx": ("ao.density", "ao.pairs", "ao.shell", "gradient.host",
                        "hessian.host", "mmd.hermite",
                        "one_electron.potential"),
    "hessian.kernel_jx": ("gradient.kernel_g1e", "gradient.kernel_gjab", "ir",
                          "mmd.e_fragment", "spec"),
}.items()}
RULES["driver"] = Rule(RULES["driver"].why + ", and the Coulomb derivative "
                       "matrix ladder through `kernel_jx`",
                       RULES["driver"].may | {"hessian.kernel_jx"},
                       RULES["driver"].must_not)
EDGES["emit.__main__"] = EDGES["emit.__main__"] | {"hessian.kernel_jx"}


def test_the_jx_builder_reaches_neither_its_witness_nor_a_machine() -> None:
    graph = _graph()
    seen: set[str] = set()
    todo = ["hessian.kernel_jx"]
    while todo:
        for e in graph.get(todo.pop(), set()):
            if e not in seen:
                seen.add(e)
                todo.append(e)
    assert {"gradient.kernel_g1e", "gradient.kernel_gjab"} <= seen
    for banned in (_REF, "ao", "gradient.host", "hessian.host",
                   "hessian.host_jx", "ir.interp", "emit",
                   "performance.device"):
        hit = sorted(e for e in seen if _under(e, banned))
        assert not hit, f"kernel_jx reaches {hit}"


# The dipole and quadrupole Hessians on HGP: `hessian.kernel_hd2mu`
# (DIPOLE / QUADRUPOLE at d2 on `Engine.HGP`), `kernel_hgquad`'s route --
# `kernel_hgp`'s VRR / HRR machinery over six contracted tables and
# `kernel_g1e`'s weights and locals pool -- with `kernel_h1e`'s block
# components, checked against `hessian.host_1e.multipole_hessian` (and
# `d2mu_`) in the interpreter. The generator CLI writes its ladder
# (`--hgp-hess-mu-l`).
_HD2MU_MMD = ("the MMD moment Hessian is the twin the kernel is "
              "interpreted against, not a part of it")
RULES |= {
    "hd2mu_builder": _rule(
        "kernel_hd2mu.py: the HGP dipole and quadrupole Hessian kernels -- "
        "key -> IR, `kernel_hgp`'s overlap VRR and contracted HRR over six "
        "tables, the operator moved onto the ket, `kernel_g1e`'s weights "
        "from M and `kernel_h1e`'s block components",
        ("spec", "=ir", "hgp.hrr", "hgp.recurrence", "hgp.vrr",
         "=one_electron.kernel_hgp", "gradient.kernel_g1e",
         "hessian.kernel_h1e"),
        ao=_HESS_1E_WITNESS, **{"hessian.host_1e": _HESS_1E_WITNESS,
                                "gradient.host": _HESS_1E_WITNESS,
                                "hessian.kernel_d2mu": _HD2MU_MMD},
        reference=_GROUND_TRUTH, **_NO_MACHINE),
}
RULE_OF["hessian.kernel_hd2mu"] = "hd2mu_builder"
EDGES["hessian.kernel_hd2mu"] = frozenset(
    ("gradient.kernel_g1e", "hessian.kernel_h1e", "hgp.hrr",
     "hgp.recurrence", "hgp.vrr", "ir", "one_electron.kernel_hgp", "spec"))
RULES["hessian_host_1e"].must_not["hessian.kernel_hd2mu"] = (
    "the kernel is what this module checks")
RULES["driver"] = Rule(RULES["driver"].why + ", and the HGP moment-Hessian "
                       "ladder through `kernel_hd2mu`",
                       RULES["driver"].may
                       | frozenset(("hessian.kernel_hd2mu",)),
                       RULES["driver"].must_not)
EDGES["emit.__main__"] = EDGES["emit.__main__"] | frozenset(
    ("hessian.kernel_hd2mu",))


def test_the_hd2mu_builder_reaches_neither_its_witnesses_nor_a_machine(
        ) -> None:
    graph = _graph()
    seen: set[str] = set()
    todo = ["hessian.kernel_hd2mu"]
    while todo:
        for e in graph.get(todo.pop(), set()):
            if e not in seen:
                seen.add(e)
                todo.append(e)
    assert {"one_electron.kernel_hgp", "hessian.kernel_h1e"} <= seen
    for banned in (_REF, "ao", *_LEFT_AO, "ir.interp", "emit",
                   "performance.device", "gradient.host", "hessian.host_1e",
                   "hessian.kernel_d2mu"):
        hit = sorted(e for e in seen if _under(e, banned))
        assert not hit, f"kernel_hd2mu reaches {hit}"

# ---------------------------------------------------------------------------
# The DF Hessians on the HGP engine (`hessian.kernel_hgd2metric`,
# `hessian.kernel_hgd2eri3`): the Cartesian rule applied twice by the HGP
# VRR (and bra HRR), the d1 HGP twins' VRR pieces, weights and tables, the
# MMD siblings' parameters and notes restated -- so, like `kernel_hgp`, they
# reach neither the plan nor the MMD engine, nor their witnesses.
# ---------------------------------------------------------------------------

_HGP_HESS_WITNESS = ("`hessian.host_df` / `hessian.host_eri3` are the "
                     "witnesses the kernels are interpreted against and `ao` "
                     "the layer they read: importing either shares ancestry "
                     "with them (#20)")
RULES |= {
    "hgd2metric_builder": _rule(
        "kernel_hgd2metric.py: the DF metric Hessian kernel on the HGP engine "
        "-- key -> IR, `kernel_hgp`'s VRR ket body on `hgp.vrr`'s DAG of the "
        "bra two up, level and two down, `kernel_hgmetric`'s weights, "
        "`kernel_d2metric`'s parameters and scatter restated",
        ("spec", "=ir", "hgp", "eri.density_fit.kernel_hgp",
         "gradient.kernel_hgmetric"),
        plan=RULES["hgp"].must_not["plan"],
        mmd="the other engine: the MMD Hessian kernel is this builder's "
            "cross-engine witness, not its ancestor",
        ao=_HGP_HESS_WITNESS,
        **{"hessian.host_df": _HGP_HESS_WITNESS,
           "hessian.kernel_d2metric":
            "the MMD metric Hessian builder reaches `plan/`; its parameters "
            "are restated"},
        reference=_GROUND_TRUTH, **_NO_MACHINE),
    "hgd2eri3_builder": _rule(
        "kernel_hgd2eri3.py: the three-center DF Hessian kernel on the HGP "
        "engine -- key -> IR, one VRR over every second-derivative class's "
        "boundary and their bra HRRs, `kernel_hgeri3`'s tables and weights, "
        "`kernel_d2eri3`'s parameters restated",
        ("spec", "=ir", "hgp", "eri.density_fit.kernel_hgp",
         "gradient.kernel_hgeri3"),
        plan=RULES["hgp"].must_not["plan"],
        mmd="the other engine: the MMD kernels are this builder's "
            "cross-engine witnesses, not its ancestors",
        ao=_HGP_HESS_WITNESS,
        **{"hessian.host_eri3": _HGP_HESS_WITNESS,
           "hessian.kernel_d2eri3":
            "the MMD sibling reaches `plan/`; its parameters are restated",
           "hessian.kernel_h1e":
            "reaches the MMD engine; its notes are restated"},
        reference=_GROUND_TRUTH, **_NO_MACHINE),
}
RULE_OF |= {
    "hessian.kernel_hgd2metric": "hgd2metric_builder",
    "hessian.kernel_hgd2eri3": "hgd2eri3_builder",
}
EDGES |= {k: frozenset(v) for k, v in {
    "hessian.kernel_hgd2metric": ("eri.density_fit.kernel_hgp",
                                  "gradient.kernel_hgmetric",
                                  "hgp.recurrence", "hgp.vrr", "ir", "spec"),
    "hessian.kernel_hgd2eri3": ("eri.density_fit.kernel_hgp",
                                "gradient.kernel_hgeri3", "hgp.hrr",
                                "hgp.recurrence", "hgp.vrr", "ir", "spec"),
}.items()}
# The generator CLI writes their ladders (`--hgp-hess-metric-l`,
# `--hgp-hess-eri3-l`).
RULES["driver"] = Rule(RULES["driver"].why + ", and the HGP DF Hessian "
                       "ladders through `kernel_hgd2metric`, "
                       "`kernel_hgd2eri3`",
                       RULES["driver"].may
                       | frozenset(("hessian.kernel_hgd2metric",
                                    "hessian.kernel_hgd2eri3")),
                       RULES["driver"].must_not)
EDGES["emit.__main__"] = EDGES["emit.__main__"] | frozenset(
    ("hessian.kernel_hgd2metric", "hessian.kernel_hgd2eri3"))


def test_the_hgp_hessian_builders_reach_neither_the_plan_nor_mmd() -> None:
    graph = _graph()
    for mod in ("hessian.kernel_hgd2metric", "hessian.kernel_hgd2eri3"):
        _reaches_neither(graph, mod)


def _reaches_neither(graph, mod: str) -> None:
    seen: set[str] = set()
    todo = [mod]
    while todo:
        for e in graph.get(todo.pop(), set()):
            if e not in seen:
                seen.add(e)
                todo.append(e)
    assert {"hgp.vrr", "eri.density_fit.kernel_hgp"} <= seen
    for banned in (_REF, "plan", "mmd", "ao", *_LEFT_AO, "ir.interp", "emit",
                   "performance.device", "hessian.host_df",
                   "hessian.host_eri3", "hessian.kernel_d2metric",
                   "hessian.kernel_d2eri3", "hessian.kernel_h1e",
                   "gradient.kernel_g1e"):
        hit = sorted(e for e in seen if _under(e, banned))
        assert not hit, f"{mod} reaches {hit}"


# ---------------------------------------------------------------------------
# The two-electron Hessians on HGP (`hessian.kernel_hgp2`: `d2f_`, `d2hj_`,
# `d2hk_`): `kernel_gf`'s mapping, record, nest and scalars differentiated
# twice on `hgp.recurrence`'s VRR / HRR, checked against `hessian.host` in
# the interpreter (`hessian.interpreted`, which runs `gf_launches`' stream).
# The generator CLI writes them on `--hess-hgp-l`.
# ---------------------------------------------------------------------------

RULES |= {
    "hgp2_builder": _rule(
        "kernel_hgp2.py: the HGP two-electron Hessian kernel -- key -> IR, "
        "one VRR over every weight family's boundary and one HRR per "
        "(family, shifted class) (`hgp.recurrence`), `kernel_gf`'s record, "
        "staging, nest, scalars and orbit-derived weights",
        ("spec", "=ir", "hgp.hrr", "hgp.recurrence", "hgp.vrr",
         "gradient.kernel_gf"),
        ao=_HESS_WITNESS, **{"hessian.host": _HESS_WITNESS,
                             "gradient.host": _HESS_WITNESS},
        plan="the plan layer is MMD machinery keyed on a [JEngine] row an "
             "HGP class does not have",
        mmd="McMurchie-Davidson is another engine (#292)",
        reference=_GROUND_TRUTH, **_NO_MACHINE),
    "hess_interpreted": _rule(
        "hessian/interpreted.py: the HGP Hessian kernels run in `ir.interp` "
        "over `gradient.interpreted.gf_launches`' stream; Boys injected",
        ("ao.shell", "spec", "ir", "one_electron.potential",
         "gradient.interpreted", "gradient.kernel_gf",
         "hessian.kernel_hgp2"),
        reference=_GROUND_TRUTH,
        emit="interpreted, never emitted: no card, no compiler",
        **{"performance.device": "no card is reached",
           "hessian.host": "the host is the witness the runs are checked "
                           "against"}),
}
RULE_OF |= {
    "hessian.kernel_hgp2": "hgp2_builder",
    "hessian.interpreted": "hess_interpreted",
}
EDGES |= {k: frozenset(v) for k, v in {
    "hessian.kernel_hgp2": ("gradient.kernel_gf", "hgp.hrr",
                            "hgp.recurrence", "hgp.vrr", "ir", "spec"),
    "hessian.interpreted": ("ao.shell", "gradient.interpreted",
                            "gradient.kernel_gf", "hessian.kernel_hgp2", "ir",
                            "ir.interp", "one_electron.potential", "spec"),
}.items()}
RULES["driver"] = Rule(RULES["driver"].why + ", and the HGP two-electron "
                       "Hessian ladder through `kernel_hgp2`",
                       RULES["driver"].may | {"hessian.kernel_hgp2"},
                       RULES["driver"].must_not)
EDGES["emit.__main__"] = EDGES["emit.__main__"] | {"hessian.kernel_hgp2"}


def test_the_hgp2_builder_reaches_neither_its_witness_nor_a_machine() -> None:
    graph = _graph()
    seen: set[str] = set()
    todo = ["hessian.kernel_hgp2"]
    while todo:
        for e in graph.get(todo.pop(), set()):
            if e not in seen:
                seen.add(e)
                todo.append(e)
    assert {"gradient.kernel_gf", "hgp.recurrence", "hgp.hrr"} <= seen
    for banned in (_REF, "ao", "gradient.host", "hessian.host", "ir.interp",
                   "emit", "plan", "mmd", "performance.device"):
        hit = sorted(e for e in seen if _under(e, banned))
        assert not hit, f"kernel_hgp2 reaches {hit}"


# ---------------------------------------------------------------------------
# The packed full ERI, J and K by GEMV (`eri/full_eri/`): the host staging
# and reference (`packed`, under the `ao` rule, `pq` injected, reusing
# `eri.schwarz`'s pair classes) and the three builders (`kernel_eri`, the
# Schwarz builder's skeleton -- its liveness helpers imported, not copied --
# widened to a quartet; `kernel_kperm` and `kernel_gemv`, IR only). The
# generator CLI writes their ladder (`--eri-l`), so the driver composes them.
# The dense J- and K-layout ERI (`Target.ERI_DENSE`) adds a host staging and
# reference (`dense`, under the `ao` rule, reusing `packed`'s launch record)
# and a fourth builder (`kernel_dense`, `kernel_eri`'s contraction imported,
# not copied, under a scatter of its own), written by `--dense-eri-l`.
# ---------------------------------------------------------------------------

RULES |= {
    "eri_full_eri_package": _rule(
        "eri/full_eri/__init__.py: the packed full ERI's package marker, a "
        "docstring and no code",
        (),
        reference=_GROUND_TRUTH),
    "full_eri_builder": _rule(
        "kernel_eri.py / kernel_kperm.py / kernel_gemv.py: the full-ERI "
        "kernel, `Target.ERI` "
        "-- key -> IR, with the plan layer's DAG and schedule for the J "
        "quartet (`plan`), the J engine's prelude and recurrence statements "
        "(`recurrence`), the `E` block fragment inlined twice "
        "(`e_fragment`) and `kernel_schwarz`'s liveness pass -- the "
        "exchange-ordered gather from its output, and the GEMV over either; "
        "and kernel_dense.py, `Target.ERI_DENSE`, the same contraction "
        "(`kernel_eri`'s) under a dense J- or K-layout scatter. The "
        "spherical output (`seri_`, FreeBreakfast#2320) reads "
        "`kernel_eri3.aux_harmonics`, the one solid-harmonic convention",
        ("spec", "=ir", "mmd.e_fragment", "plan", "mmd.recurrence",
         "eri.kernel_schwarz", "eri.full_eri.kernel_eri",
         "eri.density_fit.kernel_eri3"),
        ao="`eri.full_eri.packed` (through `eri.eri`) is the witness the "
           "kernel is interpreted against: importing it shares ancestry "
           "with it (#20)",
        **{"ir.interp":
            "the builder is checked by the interpreter, never built on it"},
        emit="nothing in the produced `Kernel` may be CUDA- or HIP-specific",
        **{"performance.device":
            "the `Kernel` is arch-neutral; the arch enters at emission"},
        reference=_GROUND_TRUTH),
}
RULES["full_eri_dense_host"] = Rule(
    "dense.py: the dense ERI's host staging and reference -- the `ao` rule, "
    "plus `packed`'s launch record (`EriClass`), which the dense launches "
    "share with `kernel_eri`'s",
    RULES["ao"].may | frozenset({"eri.full_eri.packed"}),
    RULES["ao"].must_not)
RULE_OF |= {
    "eri.full_eri": "eri_full_eri_package",
    "eri.full_eri.packed": "ao",
    "eri.full_eri.kernel_eri": "full_eri_builder",
    "eri.full_eri.kernel_gemv": "full_eri_builder",
    "eri.full_eri.kernel_kperm": "full_eri_builder",
    "eri.full_eri.dense": "full_eri_dense_host",
    "eri.full_eri.kernel_dense": "full_eri_builder",
}
EDGES |= {k: frozenset(v) for k, v in {
    "eri.full_eri": (),
    "eri.full_eri.packed": ("ao.shell", "eri.eri", "eri.schwarz"),
    "eri.full_eri.kernel_eri": ("eri.density_fit.kernel_eri3",
                                "eri.kernel_schwarz", "ir", "mmd.e_fragment",
                                "mmd.recurrence", "plan.dag", "plan.pipeline",
                                "plan.schedule", "plan.targets", "spec"),
    "eri.full_eri.kernel_gemv": ("ir",),
    "eri.full_eri.kernel_kperm": ("ir",),
    "eri.full_eri.dense": ("ao.density", "ao.shell", "eri.eri",
                           "eri.full_eri.packed", "eri.schwarz"),
    "eri.full_eri.kernel_dense": ("eri.full_eri.kernel_eri", "ir",
                                  "mmd.e_fragment", "spec"),
}.items()}
_FULL_ERI_BUILDERS = ("eri.full_eri.kernel_eri", "eri.full_eri.kernel_gemv",
                      "eri.full_eri.kernel_kperm",
                      "eri.full_eri.kernel_dense")
RULES["driver"] = Rule(RULES["driver"].why + ", and the full-ERI ladder "
                       "through `kernel_eri`, `kernel_kperm` and `kernel_gemv`, "
                       "and the dense-ERI ladder through `kernel_dense`",
                       RULES["driver"].may | frozenset(_FULL_ERI_BUILDERS),
                       RULES["driver"].must_not)
EDGES["emit.__main__"] = EDGES["emit.__main__"] | frozenset(_FULL_ERI_BUILDERS)


def test_the_full_eri_builders_reach_neither_their_witness_nor_a_machine(
        ) -> None:
    graph = _graph()
    for start in _FULL_ERI_BUILDERS:
        seen: set[str] = set()
        todo = [start]
        while todo:
            for e in graph.get(todo.pop(), set()):
                if e not in seen:
                    seen.add(e)
                    todo.append(e)
        for banned in (_REF, "ao", *_LEFT_AO, "eri.full_eri.packed",
                       "ir.interp", "emit", "performance.device"):
            hit = sorted(e for e in seen if _under(e, banned))
            assert not hit, f"{start} reaches {hit}"


# ---------------------------------------------------------------------------
# #795: the spherical J gradient. `kernel_dq`'s spherical density and
# `kernel_gjab`'s spherical input read the solid-harmonic CSR tables
# (`kernel_eri3.ToSpherical`, which moved there from `kernel_geri3` so the J
# chain's builder need not import the gradient package), and `kernel_gjab`
# rolls its several-density sums over `e_fragment`'s per-axis tables.
# ---------------------------------------------------------------------------

for _rule_name, _mod in (("dq_builder", "eri.density_fit.kernel_eri3"),
                         ("gjab_builder", "eri.density_fit.kernel_eri3"),
                         ("gjab_builder", "mmd.e_fragment")):
    RULES[_rule_name] = Rule(RULES[_rule_name].why + f", and `{_mod}` "
                             "(#795: the spherical tables / the rolled sums)",
                             RULES[_rule_name].may | frozenset((_mod,)),
                             RULES[_rule_name].must_not)
EDGES["eri.j_coulomb.kernel_dq"] = EDGES["eri.j_coulomb.kernel_dq"] | {
    "eri.density_fit.kernel_eri3"}
EDGES["gradient.kernel_gjab"] = EDGES["gradient.kernel_gjab"] | {
    "eri.density_fit.kernel_eri3", "mmd.e_fragment"}


# #797: the spherical K gradient. `kernel_gk`'s spherical input carries each
# ket record's two straddling density blocks to Cartesians over the same
# solid-harmonic CSR tables (`kernel_eri3.ToSpherical`).
RULES["gk_builder"] = Rule(RULES["gk_builder"].why + ", and `eri.density_"
                           "fit.kernel_eri3` (#797: the spherical tables)",
                           RULES["gk_builder"].may
                           | frozenset(("eri.density_fit.kernel_eri3",)),
                           RULES["gk_builder"].must_not)
EDGES["gradient.kernel_gk"] = EDGES["gradient.kernel_gk"] | {
    "eri.density_fit.kernel_eri3"}

# ---------------------------------------------------------------------------
# #798: the Gamma-gather. `kernel_ggather` is `kernel_gk`'s rolled form
# (its tables, signs and sums reused) over a packed spherical slab, so it
# reads the solid-harmonic tables (`kernel_eri3`); `host_gather`, its
# witness, reads the slab's layout from `eri.full_eri.packed` and
# `gradient.host`'s shell-to-atom map. Neither reads the other.
# ---------------------------------------------------------------------------

RULES["ggather_builder"] = _rule(
    "kernel_ggather.py: the Gamma-gather -- `d/dR SUM Gam . G` straight "
    "from the packed spherical slab, `kernel_gk`'s rolled tables and sums, "
    "the K class's plan one bra order up, the solid-harmonic tables",
    ("spec", "=ir", "plan", "mmd.e_fragment", "mmd.recurrence",
     "mmd.kernel", "eri.k_exchange.kernel_k", "eri.k_exchange.levers.seams",
     "eri.density_fit.kernel_eri3", "gradient.kernel_g1e",
     "gradient.kernel_gk"),
    ao=_GRAD_WITNESS, **{"gradient.host": _GRAD_WITNESS,
                         "gradient.host_gather": _GRAD_WITNESS},
    reference=_GROUND_TRUTH, **_NO_MACHINE)
RULES["gradient_host_gather"] = _rule(
    "host_gather.py: the gather's host -- the slab's weight carried to "
    "four indices (`eri.full_eri.packed`'s layout), all four centres "
    "differentiated analytically (`mmd.hermite`)",
    ("ao", "mmd.hermite", "one_electron.potential", "eri.full_eri.packed",
     "gradient.host"),
    **{"=ir": "a host reference is arithmetic, not instructions",
       "gradient.kernel_ggather": "the kernel is what this module checks"})
RULE_OF |= {"gradient.kernel_ggather": "ggather_builder",
            "gradient.host_gather": "gradient_host_gather"}
RULES["driver"] = Rule(RULES["driver"].why + ", and the Gamma-gather "
                       "ladder (#798)",
                       RULES["driver"].may
                       | frozenset(("gradient.kernel_ggather",)),
                       RULES["driver"].must_not)
EDGES["emit.__main__"] = EDGES["emit.__main__"] | {"gradient.kernel_ggather"}
EDGES |= {k: frozenset(v) for k, v in {
    "gradient.kernel_ggather": (
        "eri.density_fit.kernel_eri3", "eri.k_exchange.kernel_k",
        "eri.k_exchange.levers.seams", "gradient.kernel_g1e",
        "gradient.kernel_gk", "ir", "mmd.e_fragment", "mmd.kernel",
        "mmd.recurrence", "plan.schedule", "plan.targets", "spec"),
    "gradient.host_gather": (
        "ao.pairs", "ao.shell", "eri.full_eri.packed", "gradient.host",
        "mmd.hermite", "one_electron.potential"),
}.items()}



# #802: the spherical K Hessian. `kernel_hkx`'s spherical input carries each
# ket record's two straddling density blocks to Cartesians over the same
# solid-harmonic CSR tables (`kernel_eri3.ToSpherical`), by `kernel_gk`'s
# `_sph_blocks`.
RULES["hkx_builder"] = Rule(RULES["hkx_builder"].why + ", and `eri.density_"
                            "fit.kernel_eri3` (#802: the spherical tables)",
                            RULES["hkx_builder"].may
                            | frozenset(("eri.density_fit.kernel_eri3",)),
                            RULES["hkx_builder"].must_not)
EDGES["hessian.kernel_hkx"] = EDGES["hessian.kernel_hkx"] | {
    "eri.density_fit.kernel_eri3"}

# ---------------------------------------------------------------------------
# #811: the scatter kernel at first derivative. `kernel_xsxeri` is the
# gather's machinery run the other way (its harmonic tables, decode and the
# d0 plan one bra order up; `kernel_gk`'s compact tables and sums), writing
# twelve uncontracted rectangles; `host_xsxeri`, its witness, reads the
# square's layout from `eri.full_eri.packed` and the four centres'
# derivatives from `gradient.host_gather`. Neither reads the other.
# ---------------------------------------------------------------------------

RULES["xsxeri_builder"] = _rule(
    "kernel_xsxeri.py: the d1 scatter -- each pass's spherical quartet "
    "blocks differentiated by their four centres into a row and column "
    "window, the gather's tables and plan, `kernel_gk`'s rolled sums",
    ("spec", "=ir", "plan", "mmd.e_fragment", "mmd.recurrence",
     "mmd.kernel", "eri.k_exchange.levers.seams", "gradient.kernel_ggather",
     "gradient.kernel_gk"),
    ao=_GRAD_WITNESS, **{"gradient.host": _GRAD_WITNESS,
                         "gradient.host_gather": _GRAD_WITNESS,
                         "gradient.host_xsxeri": _GRAD_WITNESS},
    reference=_GROUND_TRUTH, **_NO_MACHINE)
RULES["gradient_host_xsxeri"] = _rule(
    "host_xsxeri.py: the d1 scatter's host -- the window defined from the "
    "square (`eri.full_eri.packed`'s layout), every centre's derivative "
    "from `gradient.host_gather`'s quartets in solid harmonics",
    ("ao", "eri.full_eri.packed", "gradient.host_gather"),
    **{"=ir": "a host reference is arithmetic, not instructions",
       "gradient.kernel_xsxeri": "the kernel is what this module checks"})
RULE_OF |= {"gradient.kernel_xsxeri": "xsxeri_builder",
            "gradient.host_xsxeri": "gradient_host_xsxeri"}
EDGES |= {k: frozenset(v) for k, v in {
    "gradient.kernel_xsxeri": (
        "eri.k_exchange.levers.seams", "gradient.kernel_ggather",
        "gradient.kernel_gk", "ir", "mmd.e_fragment", "mmd.kernel",
        "mmd.recurrence", "plan.schedule", "plan.targets", "spec"),
    "gradient.host_xsxeri": (
        "ao.pairs", "ao.shell", "eri.full_eri.packed",
        "gradient.host_gather"),
}.items()}

# ---------------------------------------------------------------------------
# #818: the three-center spin-orbit tensor on MMD (`gradient.kernel_soeri3`),
# `kernel_xeri3`'s route one raise up: `kernel_geri3`'s tables and names,
# `kernel_gmetric`'s tower, its own plan of the quartet one order up on each
# bra side. Its witness is `gradient.host_so`, which it never reaches.
# ---------------------------------------------------------------------------

RULES["soeri3_builder"] = _rule(
    "kernel_soeri3.py: the three-center spin-orbit tensor W_k(mn|P) -- key "
    "-> IR, `kernel_geri3`'s low-stack tables and `kernel_gmetric`'s tower, "
    "one centre derivative and one Hermite raise",
    ("spec", "=ir", "mmd.e_fragment", "mmd.recurrence", "plan",
     "gradient.kernel_geri3", "gradient.kernel_gmetric",
     "eri.density_fit.kernel_metric"),
    ao=_GRAD_WITNESS, **{"gradient.host_so": _GRAD_WITNESS,
                         "gradient.host_df": _GRAD_WITNESS},
    reference=_GROUND_TRUTH, **_NO_MACHINE)
RULE_OF["gradient.kernel_soeri3"] = "soeri3_builder"
EDGES["gradient.kernel_soeri3"] = frozenset(
    ("eri.density_fit.kernel_metric", "gradient.kernel_geri3",
     "gradient.kernel_gmetric", "ir", "mmd.e_fragment", "mmd.recurrence",
     "plan.dag", "plan.pipeline", "plan.schedule", "plan.targets", "spec"))
RULES["driver"] = Rule(RULES["driver"].why + ", and the spin-orbit "
                       "three-center ladder through `kernel_soeri3`",
                       RULES["driver"].may
                       | frozenset(("gradient.kernel_soeri3",)),
                       RULES["driver"].must_not)
EDGES["emit.__main__"] = EDGES["emit.__main__"] | frozenset(
    ("gradient.kernel_soeri3",))

# ---------------------------------------------------------------------------
# The spin-orbit Coulomb matrix on MMD (#819): `gradient.kernel_soj` (SOJ at
# d0) on `kernel_g1e`'s record head and block-row nest and `e_fragment`'s
# rolled sums, checked against `gradient.host_so` in the interpreter. The
# generator CLI writes the ladder (`--soj-l`).
# ---------------------------------------------------------------------------

_SOJ_WITNESS = ("`gradient.host_so` is the witness the kernel is "
                "interpreted against and `ao` the layer it reads: importing "
                "either shares ancestry with it (#20)")
RULES["soj_builder"] = _rule(
    "kernel_soj.py: the spin-orbit Coulomb matrix J_k -- key -> IR, "
    "`kernel_g1e`'s record head and block-row nest, `e_fragment`'s rolled "
    "sums with the Hermite shift",
    ("spec", "=ir", "plan", "mmd.e_fragment", "gradient.kernel_g1e"),
    ao=_SOJ_WITNESS, **{"gradient.host_so": _SOJ_WITNESS,
                        "gradient.host": _SOJ_WITNESS},
    reference=_GROUND_TRUTH, **_NO_MACHINE)
RULE_OF["gradient.kernel_soj"] = "soj_builder"
EDGES["gradient.kernel_soj"] = frozenset(
    ("gradient.kernel_g1e", "ir", "mmd.e_fragment", "plan.targets", "spec"))
RULES["driver"] = Rule(RULES["driver"].why + ", and the spin-orbit Coulomb "
                       "matrix ladder through `kernel_soj`",
                       RULES["driver"].may | {"gradient.kernel_soj"},
                       RULES["driver"].must_not)
EDGES["emit.__main__"] = EDGES["emit.__main__"] | {"gradient.kernel_soj"}
# #821: the three-center spin-orbit tensor on HGP (`gradient.kernel_hsoeri3`),
# `kernel_hgeri3`'s one-VRR-many-HRRs route on the four shifted bra classes:
# `kernel_hgp`'s VRR pieces, `kernel_hgeri3`'s union VRR, `hgp`'s VRR and
# HRR -- so, as `kernel_hgeri3`, it reaches neither the plan nor the MMD
# engine. Its witnesses are `gradient.host_so` and `kernel_soeri3`.
# ---------------------------------------------------------------------------

RULES["hsoeri3_builder"] = _rule(
    "kernel_hsoeri3.py: the three-center spin-orbit tensor W_k(mn|P) on the "
    "HGP engine -- key -> IR, the four shifted classes (a +- 1, b +- 1|P) "
    "by one VRR and their bra HRRs, `kernel_xeri3`'s parameters restated",
    ("spec", "=ir", "hgp", "eri.density_fit.kernel_hgp",
     "gradient.kernel_hgeri3"),
    plan=RULES["hgp"].must_not["plan"],
    mmd="the other engine: the MMD kernels are this builder's "
        "cross-engine witnesses, not its ancestors",
    ao=_GRAD_WITNESS, **{"gradient.host_so": _GRAD_WITNESS,
                         "gradient.host_df": _GRAD_WITNESS},
    **{"gradient.kernel_soeri3":
       "the MMD twin reaches `plan/`; it is a witness, its notes restated"},
    reference=_GROUND_TRUTH, **_NO_MACHINE)
RULE_OF["gradient.kernel_hsoeri3"] = "hsoeri3_builder"
EDGES["gradient.kernel_hsoeri3"] = frozenset(
    ("eri.density_fit.kernel_hgp", "gradient.kernel_hgeri3", "hgp.hrr",
     "hgp.recurrence", "hgp.vrr", "ir", "spec"))
RULES["driver"] = Rule(RULES["driver"].why + ", and the HGP spin-orbit "
                       "three-center ladder through `kernel_hsoeri3`",
                       RULES["driver"].may
                       | frozenset(("gradient.kernel_hsoeri3",)),
                       RULES["driver"].must_not)
EDGES["emit.__main__"] = EDGES["emit.__main__"] | frozenset(
    ("gradient.kernel_hsoeri3",))
# #824: the three-center spin-orbit tensor on Rys (`gradient.kernel_rsoeri3`),
# `kernel_soeri3`'s parameters and contract by `rys.recurrence`'s rule and its
# own 2D tables: like the Rys DF gradients it reaches neither the plan nor the
# MMD engine, nor its witnesses (`gradient.host_so`, `kernel_soeri3`).
# ---------------------------------------------------------------------------

RULES["rsoeri3_builder"] = _rule(
    "kernel_rsoeri3.py: the three-center spin-orbit tensor W_k(mn|P) on Rys "
    "quadrature -- key -> IR, the two gradients on the 2D integrals of "
    "`rys.recurrence`'s rule",
    ("spec", "=ir", "hgp", "rys"),
    plan=RULES["hgp"].must_not["plan"],
    ao=_GRAD_WITNESS, **{"gradient.host_so": _GRAD_WITNESS,
                         "gradient.host_df": _GRAD_WITNESS},
    mmd="the other engine: the MMD twin `kernel_soeri3` is this builder's "
        "cross-engine witness, not its ancestor",
    **{"gradient.kernel_soeri3": "reaches `plan/`; a witness"},
    reference=_GROUND_TRUTH, **_NO_MACHINE)
RULE_OF["gradient.kernel_rsoeri3"] = "rsoeri3_builder"
EDGES["gradient.kernel_rsoeri3"] = frozenset(
    ("hgp.vrr", "ir", "rys.recurrence", "rys.roots", "spec"))
RULES["driver"] = Rule(RULES["driver"].why + ", and the Rys spin-orbit "
                       "three-center ladder through `kernel_rsoeri3`",
                       RULES["driver"].may
                       | frozenset(("gradient.kernel_rsoeri3",)),
                       RULES["driver"].must_not)
EDGES["emit.__main__"] = EDGES["emit.__main__"] | frozenset(
    ("gradient.kernel_rsoeri3",))


def test_the_rys_spin_orbit_builder_reaches_neither_plan_nor_mmd() -> None:
    _rys_df_gradient_reach("gradient.kernel_rsoeri3")


# ---------------------------------------------------------------------------
# The spin-orbit Coulomb matrix on HGP (#822): `gradient.kernel_hsoj` (SOJ on
# HGP at d0) on `kernel_hj`'s nest and `kernel_ghj`'s staging and
# contraction names, one VRR into four weighted contractions and the four
# shifted bra classes' HRRs (`hgp`), checked against `gradient.host_so` and
# `kernel_soj` in the interpreter. The generator CLI writes the ladder
# (`--hsoj-l`).
# ---------------------------------------------------------------------------

RULES["hsoj_builder"] = _rule(
    "kernel_hsoj.py: the spin-orbit Coulomb matrix J_k on the HGP "
    "recurrence -- key -> IR, `kernel_hj`'s nest, staging and quartet "
    "scalars, `kernel_ghj`'s exponent staging, one VRR and the four shifted "
    "bra classes' HRRs (`hgp`)",
    ("spec", "=ir", "hgp", "eri.fock.kernel_f", "eri.hjk.kernel_hj",
     "gradient.kernel_ghj"),
    plan=RULES["hgp"].must_not["plan"],
    ao=_SOJ_WITNESS, **{"gradient.host_so": _SOJ_WITNESS,
                        "gradient.host": _SOJ_WITNESS},
    reference=_GROUND_TRUTH, **_NO_MACHINE)
RULE_OF["gradient.kernel_hsoj"] = "hsoj_builder"
EDGES["gradient.kernel_hsoj"] = frozenset(
    ("eri.fock.kernel_f", "eri.hjk.kernel_hj", "gradient.kernel_ghj",
     "hgp.hrr", "hgp.recurrence", "hgp.vrr", "ir", "spec"))
RULES["driver"] = Rule(RULES["driver"].why + ", and the HGP spin-orbit "
                       "Coulomb matrix ladder through `kernel_hsoj`",
                       RULES["driver"].may | {"gradient.kernel_hsoj"},
                       RULES["driver"].must_not)
EDGES["emit.__main__"] = EDGES["emit.__main__"] | {"gradient.kernel_hsoj"}
# #826: the spin-orbit exchange matrix on Rys (`gradient.kernel_rsok`),
# `kernel_sok`'s parameters and records by `rys.recurrence`'s rule and its own
# four-centre 2D tables: as `kernel_rsoeri3`, it reaches neither the plan nor
# the MMD engine, nor its witnesses (`gradient.host_so`, `kernel_sok`).
# ---------------------------------------------------------------------------

RULES["rsok_builder"] = _rule(
    "kernel_rsok.py: the spin-orbit exchange matrix K_k on Rys quadrature "
    "-- key -> IR, the two gradients on the 2D integrals of "
    "`rys.recurrence`'s rule, `kernel_sok`'s parameters restated",
    ("spec", "=ir", "hgp", "rys"),
    plan=RULES["hgp"].must_not["plan"],
    ao=_GRAD_WITNESS, **{"gradient.host_so": _GRAD_WITNESS,
                         "gradient.host": _GRAD_WITNESS},
    mmd="the other engine: the MMD twin `kernel_sok` is this builder's "
        "cross-engine witness, not its ancestor",
    **{"gradient.kernel_sok": "reaches `plan/`; a witness"},
    reference=_GROUND_TRUTH, **_NO_MACHINE)
RULE_OF["gradient.kernel_rsok"] = "rsok_builder"
EDGES["gradient.kernel_rsok"] = frozenset(
    ("hgp.vrr", "ir", "rys.recurrence", "rys.roots", "spec"))
RULES["driver"] = Rule(RULES["driver"].why + ", and the Rys spin-orbit "
                       "exchange ladder through `kernel_rsok`",
                       RULES["driver"].may
                       | frozenset(("gradient.kernel_rsok",)),
                       RULES["driver"].must_not)
EDGES["emit.__main__"] = EDGES["emit.__main__"] | frozenset(
    ("gradient.kernel_rsok",))


def test_the_rys_spin_orbit_exchange_builder_reaches_neither_plan_nor_mmd(
        ) -> None:
    _rys_df_gradient_reach("gradient.kernel_rsok")


# ---------------------------------------------------------------------------
# The spin-orbit Coulomb matrix on Rys (#825): `gradient.kernel_rsoj` (SOJ on
# Rys at d0) on `kernel_hj`'s nest and `kernel_ghj`'s exponent staging, the
# Rys rule and 2D integrals of `rys.recurrence` with the two gradients per
# node, checked against `gradient.host_so` and `kernel_soj` in the
# interpreter. The generator CLI writes the ladder (`--rsoj-l`).
# ---------------------------------------------------------------------------

RULES["rsoj_builder"] = _rule(
    "kernel_rsoj.py: the spin-orbit Coulomb matrix J_k on Rys quadrature -- "
    "key -> IR, `kernel_hj`'s nest, staging and records, `kernel_ghj`'s "
    "exponent staging, `rys.recurrence`'s rule and 2D VRR with the two "
    "gradients on the 2D integrals",
    ("spec", "=ir", "hgp", "rys", "eri.fock.kernel_f", "eri.hjk.kernel_hj",
     "gradient.kernel_ghj"),
    plan=RULES["hgp"].must_not["plan"],
    ao=_SOJ_WITNESS, **{"gradient.host_so": _SOJ_WITNESS,
                        "gradient.host": _SOJ_WITNESS},
    mmd="the other engine: the MMD twin `kernel_soj` is this builder's "
        "cross-engine witness, not its ancestor",
    reference=_GROUND_TRUTH, **_NO_MACHINE)
RULE_OF["gradient.kernel_rsoj"] = "rsoj_builder"
EDGES["gradient.kernel_rsoj"] = frozenset(
    ("eri.fock.kernel_f", "eri.hjk.kernel_hj", "gradient.kernel_ghj",
     "hgp.vrr", "ir", "rys.recurrence", "rys.roots", "spec"))
RULES["driver"] = Rule(RULES["driver"].why + ", and the Rys spin-orbit "
                       "Coulomb matrix ladder through `kernel_rsoj`",
                       RULES["driver"].may | {"gradient.kernel_rsoj"},
                       RULES["driver"].must_not)
EDGES["emit.__main__"] = EDGES["emit.__main__"] | {"gradient.kernel_rsoj"}

# ---------------------------------------------------------------------------
# The spin-orbit exchange matrix on HGP (#823): `gradient.kernel_hsok` (SOK on
# HGP at d0) on `kernel_hj`'s nest (`kernel_hk`'s) and `kernel_ghj`'s
# staging and contraction names, one VRR into four weighted contractions and
# the four shifted bra classes' HRRs (`hgp`), checked against
# `gradient.host_so` and `kernel_sok` in the interpreter. The generator CLI
# writes the ladder (`--hsok-l`).
# ---------------------------------------------------------------------------

RULES["hsok_builder"] = _rule(
    "kernel_hsok.py: the spin-orbit exchange matrix K_k on the HGP "
    "recurrence -- key -> IR, `kernel_hj`'s nest, staging and quartet "
    "scalars, `kernel_ghj`'s exponent staging, one VRR and the four shifted "
    "bra classes' HRRs (`hgp`)",
    ("spec", "=ir", "hgp", "eri.fock.kernel_f", "eri.hjk.kernel_hj",
     "gradient.kernel_ghj"),
    plan=RULES["hgp"].must_not["plan"],
    ao=_SOJ_WITNESS, **{"gradient.host_so": _SOJ_WITNESS,
                        "gradient.host": _SOJ_WITNESS},
    **{"gradient.kernel_sok":
       "the MMD twin reaches `plan/`; it is a witness, its notes restated"},
    reference=_GROUND_TRUTH, **_NO_MACHINE)
RULE_OF["gradient.kernel_hsok"] = "hsok_builder"
EDGES["gradient.kernel_hsok"] = frozenset(
    ("eri.fock.kernel_f", "eri.hjk.kernel_hj", "gradient.kernel_ghj",
     "hgp.hrr", "hgp.recurrence", "hgp.vrr", "ir", "spec"))
RULES["driver"] = Rule(RULES["driver"].why + ", and the HGP spin-orbit "
                       "exchange matrix ladder through `kernel_hsok`",
                       RULES["driver"].may | {"gradient.kernel_hsok"},
                       RULES["driver"].must_not)
EDGES["emit.__main__"] = EDGES["emit.__main__"] | {"gradient.kernel_hsok"}

if __name__ == "__main__":
    import sys

    if sys.argv[1:] != ["--write"]:
        sys.exit(f"usage: {_REGEN}")
    write_relation()
    print(f"wrote {RELATION}")
