"""The J gradient at g, #795's remainder (#796): the `[p|q]` past the
one-batch reach, the `[p|q]` over several densities, and the ket
derivative's two options, compiled.

    devtools/measure.sh j-g-compile [--backend cuda|hip]

OPT-IN: each test skips unless FJ_J_G_STORE names the store (measure.sh
sets it to config.sh's MEASURE_J_G_STORE, the tracked
data/measured/j_g.json). Run it once per arch; a class whose choice needs
the other arch's rows says so, and a second run on the first arch finishes
it (every recorded row is kept, never recompiled).

THE COMPILE (no card): each unit ALONE in its own process with #606's
harness (`measure_df_lowstack._compile`: the measured store's flags,
`os.wait4` for the peak RSS) under a `COMPILE_BUDGET_S = 300` s kill (a
unit killed there is `over_budget`, no figures), `FJ_J_G_JOBS` (default 3)
at once. Source bytes, compile wall-clock, peak RSS, registers, spill,
stack, and the `J_p` accumulator's shared bytes at 32 lanes. The sm_86
stack is ptxas's frame of a whole-program compile (`nvcc -c`); gfx1200's
is hipcc's ScratchSize. One row per (arch, toolchain, unit).

THE THREE PARTS (`DECLARED` has each rule, written before any row):

1. SPLIT: each class of `kernel_gjab.PQ_REFUSED`, the candidates
   (n_batches, n_chunks) of `CANDIDATES` in order (`mmd.kernel.
   build_pq_split`), until one is admissible on both arches; that one is
   the class's `kernel_gjab.PQ_SPLIT` entry.
2. DENSITIES: at `DENS_CLASSES`, the class's form (one batch, or its
   `PQ_SPLIT` choice) at `max_dens` in `DENS_LADDER`, upward until the
   first inadmissible; the last admissible is the class's `PQ_MAX_DENS`.
3. KET DERIVATIVE: option (a), today's bra-only chain (`ssgjab_` of the
   bra, `dq_*_sph` of the ket, the `[p|q]` it reads in its form), and
   option (b), `gjb_` (`kernel_ggather`, `density=True`), at the top
   classes (gg|gg), (fg|gg), (gg|dd); and every `gjb_` class (la <= lb,
   lc <= ld, each l <= 4: 225) for the `--grad-j-b-l` ladder.

THE CLOCK is not measured: #796 does not gate timing on a card.
"""

from __future__ import annotations

import datetime
import json
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from measure_df_lowstack import COMPILE_BUDGET_S, _compile

from felizjueves.eri.j_coulomb import kernel_dq as kd
from felizjueves.gradient import kernel_ggather as kg
from felizjueves.gradient import kernel_gjab as kj
from felizjueves.mmd.kernel import (
    build_pq_kernel,
    build_pq_split,
    builder_plan,
    pq_shared_bytes,
)
from felizjueves.performance import measured
from felizjueves.spec import Operator, Spec, Target

STORE = "FJ_J_G_STORE"
SCHEMA = 1
STACK_BAR_B = 41_120  # FreeBreakfast's bar a thread on sm_86 (#779, #789)
SHARED_MAX_B = 48 * 1024  # a block's static shared memory, both cards
LANES = 32
ARCHES = ("sm_86", "gfx1200")
R = range(5)

CANDIDATES = ((1, 2), (3, 1), (1, 3), (1, 4), (3, 2), (6, 1), (3, 3),
              (9, 1), (6, 2), (3, 4), (9, 2), (6, 3), (9, 3))
DENS_CLASSES = ((5, 4), (9, 4), (9, 8))
DENS_LADDER = (4, 16, 64, 256)
TOP = ((4, 4, 4, 4), (3, 4, 4, 4), (4, 4, 2, 2))
GJB = [(a, b, c, d) for a in R for b in R for c in R for d in R
       if a <= b and c <= d]

DECLARED = {
    "issue": 796,
    "question": "past the one-batch [p|q]: which split (batches x p "
                "chunks) serves each refused class; how many densities a "
                "[p|q] launch carries; and the ket derivative's options "
                "(a) bra-only and (b) the canonical half on three centres, "
                "compiled on both arches",
    "unit_rule": "a unit is admissible on an arch when its compile "
                 "finishes within COMPILE_BUDGET_S = 300 s (killed there: "
                 "over_budget), its stack is at most STACK_BAR_B = 41,120 B "
                 "(FreeBreakfast's bar, #779, #789) and its J_p shared "
                 "accumulator at 32 lanes is at most 48 KiB",
    "split_rule": "per class of kernel_gjab.PQ_REFUSED, the FIRST of "
                  "CANDIDATES = (n_batches, n_chunks) " + repr(CANDIDATES)
                  + " (fewest units first) whose plan admits n_batches "
                  "and whose every unit is admissible on both arches is "
                  "the class's kernel_gjab.PQ_SPLIT entry; a class no "
                  "candidate serves stays refused",
    "dens_rule": "per class of DENS_CLASSES " + repr(DENS_CLASSES)
                 + ", its form (one batch, or its PQ_SPLIT entry) at "
                 "max_dens in " + repr(DENS_LADDER) + ", upward to the "
                 "first with a unit inadmissible on either arch; the last "
                 "admissible is the class's PQ_MAX_DENS (1 if none); a "
                 "SEVERAL DENSITIES [p|q] is not emitted by any ladder",
    "ket_rule": "option (a) (ssgjab_ of the bra, dq_*_sph of the ket, the "
                "[p|q] it reads in its form) and option (b) (gjb_) at "
                + repr(TOP) + " are recorded side by side, neither chosen "
                "by this store (no clock); every gjb_ class through "
                "(gg|gg) (225) is emitted by --grad-j-b-l only when every "
                "one is admissible, else the refused ones are named in "
                "kernel_ggather.J_REFUSED",
    "expected": "(9, lq <= 7) at one batch in two chunks (a hand probe: "
                "(9,0) 5.8 s, 0 B on sm_86); (7,8), (8,8), (9,8) need "
                "batches for the stack and the budget; gjb_ like gsxeri_ "
                "(21 s, 32,768 B at (gg|gg))",
    "clock": "not measured (module docstring)",
    "declared": "2026-12-08, before any row of this store",
}


def _store_path() -> Path:
    p = os.environ.get(STORE)
    if not p:
        pytest.skip(f"the J-at-g compile records are opt-in: set {STORE} "
                    "(devtools/measure.sh j-g-compile)")
    return Path(p)


def _load(path: Path) -> dict:
    if path.is_file():
        return json.loads(path.read_text())
    return {"schema": SCHEMA, "issue": 796,
            "about": __doc__.split("\n\n")[1], "compile": []}


def _write(path: Path, store: dict) -> None:
    path.write_text(json.dumps(store, indent=1) + "\n")


def _declare(path: Path, store: dict) -> None:
    declared = json.loads(json.dumps(DECLARED))
    if "declared" not in store:
        store["declared"] = declared
        _write(path, store)
    assert store["declared"] == declared, (
        "the store's declared rule is not this file's: its rows would be "
        "read under another rule")


def pq_class(lp: int, lq: int, n_batches: int = 1) -> Spec:
    return Spec(Operator.COULOMB, 0, (lp, 0, lq, 0), Target.J, (), n_batches)


def admits(lp: int, lq: int, nb: int, nc: int) -> bool:
    """The plan admits `nb` batches, every batch `nc` chunks, and every
    chunk's shared accumulator fits 48 KiB at 32 lanes (decided from the
    IR, no compile: such a candidate has no rows)."""
    from felizjueves.mmd.kernel import batch_contraction, chunks
    try:
        spec = pq_class(lp, lq, nb)
        dags = builder_plan(spec).dags
    except ValueError:
        return False
    for d in dags:
        touched = batch_contraction(spec, d)
        if len(touched) < nc:
            return False
        if max(map(len, chunks(touched, nc))) * LANES * 8 > SHARED_MAX_B:
            return False
    return True


def split_kernels(lp: int, lq: int, nb: int, nc: int, max_dens: int = 1):
    spec = pq_class(lp, lq, nb)
    if (nb, nc) == (1, 1):
        return (build_pq_kernel(spec, max_dens=max_dens),)
    return build_pq_split(spec, nc, max_dens=max_dens)


def admissible(row: dict) -> bool:
    return (not row["over_budget"] and row["compile_s"] <= COMPILE_BUDGET_S
            and row["stack_bytes"] <= STACK_BAR_B
            and row["shared_bytes"] <= SHARED_MAX_B)


# --- compiling ----------------------------------------------------------------


class _Run:
    def __init__(self, backend: str, request) -> None:
        self.path = _store_path()
        request.getfixturevalue("nvcc" if backend == "cuda" else "hipcc")
        self.backend = backend
        b = measured.BACKENDS[backend]
        self.arch = b.arch.name
        store = _load(self.path)
        _declare(self.path, store)
        self.head = {"arch": self.arch, "toolchain": b.toolchain(b.compiler()),
                     "host": measured.host(),
                     "date": datetime.date.today().isoformat()}
        self.jobs = int(os.environ.get("FJ_J_G_JOBS", "3"))

    def rows(self) -> dict[tuple[str, str], dict]:
        return {(r["arch"], r["unit"]): r
                for r in _load(self.path)["compile"]}

    def compile(self, part: str, kernels, meta: dict) -> list[dict]:
        """Rows for `kernels` on this arch, compiling only the missing."""
        have = self.rows()
        todo = [k for k in kernels if (self.arch, k.name) not in have]

        def one(kern):
            with tempfile.TemporaryDirectory() as d:
                r = _compile(self.backend, kern, Path(d),
                             budget=COMPILE_BUDGET_S)
            row = {**self.head, "part": part, **meta, **r,
                   "shared_bytes": pq_shared_bytes(kern, LANES)}
            print(f"{self.backend} {r['unit']}: "
                  + ("OVER BUDGET" if r["over_budget"] else
                     f"{r['compile_s']} s stack {r['stack_bytes']} "
                     f"shared {row['shared_bytes']}"), flush=True)
            return row

        with ThreadPoolExecutor(max_workers=self.jobs) as pool:
            new = list(pool.map(one, todo))
        if new:
            store = _load(self.path)
            store["compile"] = sorted(
                store["compile"] + new,
                key=lambda r: (r["part"], r["arch"], r["unit"]))
            _write(self.path, store)
        have = self.rows()
        return [have[(self.arch, k.name)] for k in kernels]


def _verdict(rows_by_arch: dict[str, list[dict] | None]) -> bool | None:
    """True / False when both arches have rows (or one refuses), None when
    an arch has none yet."""
    if any(r is not None and not all(map(admissible, r))
           for r in rows_by_arch.values()):
        return False
    if any(r is None for r in rows_by_arch.values()):
        return None
    return True


def _arch_rows(have, arch, kernels):
    rows = [have.get((arch, k.name)) for k in kernels]
    return None if any(r is None for r in rows) else rows


def _split(run: _Run) -> None:
    for lp, lq in kj.PQ_REFUSED:
        for nb, nc in CANDIDATES:
            if not admits(lp, lq, nb, nc):
                continue
            ks = split_kernels(lp, lq, nb, nc)
            have = run.rows()
            v = _verdict({a: _arch_rows(have, a, ks) for a in ARCHES})
            if v is False:
                continue
            if v is True:
                break
            run.compile("split", ks, {"pq": [lp, lq], "n_batches": nb,
                                      "n_chunks": nc, "max_dens": 1})
            have = run.rows()
            v = _verdict({a: _arch_rows(have, a, ks) for a in ARCHES})
            if v is False:
                continue
            break  # True, or the other arch must run


def chosen_split(lp: int, lq: int, rows=None) -> tuple[int, int] | None:
    """DECLARED's split rule on the rows: the class's (n_batches,
    n_chunks), or None while it is undecided or unserved."""
    have = rows if rows is not None else _tracked_rows()
    for nb, nc in CANDIDATES:
        if not admits(lp, lq, nb, nc):
            continue
        ks = split_kernels(lp, lq, nb, nc)
        v = _verdict({a: _arch_rows(have, a, ks) for a in ARCHES})
        if v is False:
            continue
        return (nb, nc) if v else None
    return None


def form(lp: int, lq: int, rows=None) -> tuple[int, int]:
    """A class's [p|q] form: its split, or one batch, one chunk."""
    if (lp, lq) in kj.PQ_REFUSED:
        c = chosen_split(lp, lq, rows)
        assert c is not None, f"({lp}, {lq}) has no chosen split yet"
        return c
    return (1, 1)


def _dens(run: _Run) -> None:
    for lp, lq in DENS_CLASSES:
        try:
            nb, nc = form(lp, lq, run.rows())
        except AssertionError:
            continue  # its split is not chosen yet: a later run
        for md in DENS_LADDER:
            ks = split_kernels(lp, lq, nb, nc, md)
            rows = run.compile("dens", ks, {"pq": [lp, lq], "n_batches": nb,
                                            "n_chunks": nc, "max_dens": md})
            if not all(map(admissible, rows)):
                break


def chosen_max_dens(lp: int, lq: int, rows=None) -> int | None:
    """DECLARED's dens rule: the class's PQ_MAX_DENS, None while undecided."""
    have = rows if rows is not None else _tracked_rows()
    nb, nc = form(lp, lq, have)
    best = 1
    for md in DENS_LADDER:
        v = _verdict({a: _arch_rows(have, a, split_kernels(lp, lq, nb, nc,
                                                           md))
                      for a in ARCHES})
        if v is None:
            return None
        if not v:
            return best
        best = md
    return best


def _ket(run: _Run) -> None:
    for am in TOP:
        la, lb, lc, ld = am
        lp, lq = la + lb + 1, lc + ld
        try:
            nb, nc = form(lp, lq, run.rows())
        except AssertionError:
            continue
        a = (kj.build_gjab_kernel((la, lb), spherical=True),
             kd.build_dq_kernel((lc, ld), density="sph"),
             *split_kernels(lp, lq, nb, nc))
        run.compile("ket_a", a, {"am": list(am), "option": "a"})
    run.compile("ket_b", [kg.build_gather_kernel(c, density=True)
                          for c in GJB], {"option": "b"})


@pytest.mark.cuda
def test_cuda_j_g_compile(request) -> None:
    run = _Run("cuda", request)
    _split(run)
    _dens(run)
    _ket(run)


@pytest.mark.hip
def test_hip_j_g_compile(request) -> None:
    run = _Run("hip", request)
    _split(run)
    _dens(run)
    _ket(run)


# --- the rules, read back from the tracked rows (`measure.sh check`) -----------

TRACKED = Path(__file__).resolve().parent.parent / "data/measured/j_g.json"


def _tracked_rows() -> dict[tuple[str, str], dict]:
    store = json.loads(TRACKED.read_text())
    assert store["declared"] == json.loads(json.dumps(DECLARED))
    return {(r["arch"], r["unit"]): r for r in store["compile"]}


def test_the_split_choices_are_the_documented_ones():
    rows = _tracked_rows()
    got = {c: chosen_split(*c, rows) for c in kj.PQ_REFUSED}
    assert {c: v for c, v in got.items() if v is not None} == kj.PQ_SPLIT


def test_the_density_counts_are_the_documented_ones():
    rows = _tracked_rows()
    assert {c: chosen_max_dens(*c, rows) for c in DENS_CLASSES} \
        == kj.PQ_MAX_DENS


def test_the_refused_gjb_classes_are_the_documented_ones():
    rows = _tracked_rows()
    refused = sorted(tuple(c) for c in GJB if not all(
        admissible(rows[(a, kg.gather_name(c, density=True))])
        for a in ARCHES))
    assert tuple(refused) == kg.J_REFUSED


def test_both_options_have_rows_at_the_top_classes_on_both_arches():
    rows = _tracked_rows()
    for am in TOP:
        b = kg.gather_name(am, density=True)
        a = f"ssgjab_{am[0]}{am[1]}"
        for arch in ARCHES:
            assert (arch, a) in rows and (arch, b) in rows, (arch, am)
