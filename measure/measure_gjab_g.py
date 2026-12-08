"""The spherical J gradient through g (#795, part 1): `ssgjab_`, the
spherical `DQ` and the `[p|q]` classes the chain reads, compiled.

    devtools/measure.sh gjab-g-compile [--backend cuda|hip]

OPT-IN: each test skips unless FJ_GJAB_G_STORE names the store (measure.sh
sets it to config.sh's MEASURE_GJAB_G_STORE, the tracked
data/measured/gjab_g.json).

THE COMPILE (no card). Every bra pair class `la <= lb <= 4` (15) of
`ssgjab_` (`kernel_gjab`, THE SPHERICAL INPUT, the low-stack form) at
`max_dens` 1 and `MANY_DENS = 8`; every ordered ket pair class `(lc, ld)`,
each `l <= 4` (25), of `dq_{lc}_{ld}_sph` (`kernel_dq`, `density="sph"`);
and every d0 `[p|q]` class the chain reads over the 120 quartet classes
`la <= lb`, `lc <= ld`, each `l <= 4` (`kernel_gjab.gjab_pq_spec` as
Hermite classes `(lp, lq)`, `lp = la + lb + 1` to 9, `lq` to 8: 81, one
batch, the J chain's `class_kernels`; to `L = 17` at (gg|gg)). Each unit
compiled ALONE in its own process with #606's harness
(`measure_df_lowstack._compile`: the measured store's flags, `os.wait4`
for the peak RSS) under a `COMPILE_BUDGET_S = 300` s kill (a unit killed
there is `over_budget`, no figures), `FJ_GJAB_G_JOBS` (default 3) such
processes at once: contention only lengthens a wall clock. Source bytes,
compile wall-clock, peak RSS, registers, spill, stack. The sm_86 stack is
ptxas's per-kernel frame of a WHOLE-PROGRAM compile (`nvcc -c`, no
`-rdc`): no device link follows, so it is the frame the object carries
(this container has no `cuobjdump` to re-read it); gfx1200's is hipcc's
ScratchSize. A `[p|q]` row also records `shared_bytes`, its one-batch
`J_p` accumulator at 32 lanes (`n_p 32 8` B). One row per (arch,
toolchain, unit, form).

THE CLOCK is not measured: #795 does not gate timing on a card.

THE RULE is the store's `declared`, written before any row (DECLARED).
Before it, a hand probe (nvcc 13.0, `sm_86`, each alone, 2026-12-08):
`pq_L13_p9_q4` (gg|dd) 21 s, 12,520 B of stack; `pq_L16_p8_q8` (fg|gg)
255 s, 58,520 B; `pq_L17_p9_q8` (gg|gg) killed at 300 s.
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
from felizjueves.eri.j_coulomb.launch import class_kernels, class_spec
from felizjueves.gradient import kernel_gjab as kj
from felizjueves.mmd.kernel import split
from felizjueves.performance import measured
from felizjueves.plan.targets import hermite_targets

STORE = "FJ_GJAB_G_STORE"
SCHEMA = 1
STACK_BAR_B = 41_120  # FreeBreakfast's bar a thread on sm_86 (#779, #789)
SHARED_MAX_B = 48 * 1024  # a block's static shared memory, both cards
LANES = 32
MANY_DENS = 8
L_MAX = 4

BRA = [(a, b) for a in range(L_MAX + 1) for b in range(a, L_MAX + 1)]
KET = [(c, d) for c in range(L_MAX + 1) for d in range(L_MAX + 1)]

DECLARED = {
    "issue": 795,
    "question": "does every unit of the spherical J gradient through g -- "
                "ssgjab_ at max_dens 1 and 8, dq_*_sph, and every d0 [p|q] "
                "class the gjab chain reads over the 120 quartet classes to "
                "(gg|gg) (L to 17) -- compile within 300 s and fit "
                "FreeBreakfast's stack bar on both arches",
    "rule": "per unit, over both arches: admissible when its compile "
            "finishes within COMPILE_BUDGET_S = 300 s (a unit killed there "
            "is over_budget) and its stack is at most STACK_BAR_B = "
            "41,120 B (FreeBreakfast's bar: the RTX 3080's 4 GiB device "
            "margin over 104,448 resident threads, #779, #789) on sm_86 "
            "and on gfx1200. A [p|q] unit is further admissible only when "
            "its one-batch J_p accumulator, n_p x 32 lanes x 8 B, is at "
            "most 48 KiB. Every ssgjab_ and dq_*_sph unit must be "
            "admissible; where one is not, the form is changed, never the "
            "bar. A [p|q] class that is not admissible is one the gjab "
            "chain cannot launch in today's one-batch [p|q] form: it is "
            "recorded, named in docs/implementation/gradient.md with every "
            "quartet class that reads it, and that quartet is not claimed "
            "-- never admitted by moving the bar or the budget",
    "expected": "every ssgjab_ / dq_*_sph unit a few seconds and a few KB "
                "(the low-stack forms hold tables, no block); the [p|q] "
                "classes fine through L ~ 13 and the top ones out: the "
                "hand probe's (fg|gg) at L = 16 over the bar (58,520 B), "
                "(gg|gg) at L = 17 over the budget, and lp = 9 over 48 KiB "
                "of shared memory (220 slots)",
    "clock": "not measured (module docstring)",
    "declared": "2026-12-08, before any row of this store",
}


def pq_classes() -> list[tuple[int, int]]:
    """Every Hermite `[p|q]` class `(lp, lq)` the chain reads over the
    quartets `la <= lb`, `lc <= ld`, each `l <= 4`, sorted."""
    return sorted({split(kj.gjab_pq_spec(la, lb, lc, ld))
                   for la, lb in BRA for lc, ld in BRA})


def readers(pq: tuple[int, int]) -> list[tuple[int, int, int, int]]:
    """The quartet classes `(la lb | lc ld)` whose gradient reads `pq`."""
    return [(la, lb, lc, ld) for la, lb in BRA for lc, ld in BRA
            if split(kj.gjab_pq_spec(la, lb, lc, ld)) == pq]


def units() -> list[tuple[str, tuple[int, int], int]]:
    """`(family, class, max_dens)` of every unit the sweep compiles."""
    return ([("ssgjab", c, n) for n in (1, MANY_DENS) for c in BRA]
            + [("dq_sph", c, 1) for c in KET]
            + [("pq", c, 1) for c in pq_classes()])


def _kernel(family: str, cls, many: int):
    if family == "ssgjab":
        return kj.build_gjab_kernel(cls, spherical=True, max_dens=many)
    if family == "dq_sph":
        return kd.build_dq_kernel(cls, density="sph")
    (k,) = class_kernels(class_spec(*cls))
    return k


def _form(family: str) -> str:
    return "one-batch" if family == "pq" else "lowstack"


def _L(family: str, cls) -> int:
    return sum(cls) + (1 if family == "ssgjab" else 0)


def _store_path() -> Path:
    p = os.environ.get(STORE)
    if not p:
        pytest.skip(f"the gjab-g compile records are opt-in: set {STORE} "
                    "(devtools/measure.sh gjab-g-compile)")
    return Path(p)


def _load(path: Path) -> dict:
    if path.is_file():
        return json.loads(path.read_text())
    return {"schema": SCHEMA, "issue": 795,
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


KEY = ("arch", "toolchain", "unit", "form")


def _save(path: Path, new: list[dict]) -> None:
    store = _load(path)
    keys = {tuple(r[k] for k in KEY) for r in new}
    rows = [r for r in store["compile"]
            if tuple(r[k] for k in KEY) not in keys] + new
    rows.sort(key=lambda r: tuple(str(r[k]) for k in KEY))
    store["compile"] = rows
    _write(path, store)


def _compile_rows(backend: str, request) -> None:
    path = _store_path()
    request.getfixturevalue("nvcc" if backend == "cuda" else "hipcc")
    b = measured.BACKENDS[backend]
    _declare(path, _load(path))
    head = {"arch": b.arch.name, "toolchain": b.toolchain(b.compiler()),
            "host": measured.host(),
            "date": datetime.date.today().isoformat()}
    only = os.environ.get("FJ_GJAB_G_ONLY")  # e.g. "ssgjab_44,pq_L17_p9_q8"
    todo = [u for u in units()
            if not only or _kernel(*u).name in only.split(",")]
    jobs = int(os.environ.get("FJ_GJAB_G_JOBS", "3"))

    def one(item):
        family, cls, many = item
        kern = _kernel(family, cls, many)
        with tempfile.TemporaryDirectory() as d:
            r = _compile(backend, kern, Path(d), budget=COMPILE_BUDGET_S)
        row = {**head, "family": family, "am": list(cls),
               "L": _L(family, cls), "max_dens": many,
               "form": _form(family), **r}
        if family == "pq":
            row["shared_bytes"] = len(hermite_targets(cls[0])) * LANES * 8
        print(f"{backend} {r['unit']}: "
              + ("OVER BUDGET" if r["over_budget"] else
                 f"{r['compile_s']} s, r{r['registers']} spill "
                 f"{r['spill_store']} stack {r['stack_bytes']}"),
              flush=True)
        return row

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        rows = list(pool.map(one, todo))
    _save(path, rows)


# --- the rule, read back from the tracked rows (`measure.sh check`) -------------

TRACKED = Path(__file__).resolve().parent.parent / "data/measured/gjab_g.json"
ARCHES = ("sm_86", "gfx1200")


def admissible(row: dict) -> bool:
    """DECLARED's rule on one row."""
    return (not row["over_budget"] and row["compile_s"] <= COMPILE_BUDGET_S
            and row["stack_bytes"] <= STACK_BAR_B
            and row.get("shared_bytes", 0) <= SHARED_MAX_B)


def _rows() -> list[dict]:
    store = json.loads(TRACKED.read_text())
    assert store["declared"] == json.loads(json.dumps(DECLARED))
    return store["compile"]


def refused_pq() -> list[tuple[int, int]]:
    """The `[p|q]` classes the rows refuse on either arch, sorted."""
    return sorted({tuple(r["am"]) for r in _rows()
                   if r["family"] == "pq" and not admissible(r)})


def test_every_unit_has_a_row_on_both_arches():
    want = {(a, _kernel(*u).name) for a in ARCHES for u in units()}
    assert {(r["arch"], r["unit"]) for r in _rows()} == want


def test_every_gradient_unit_is_admissible():
    for r in _rows():
        if r["family"] != "pq":
            assert admissible(r), (r["unit"], r["arch"])


def test_the_refused_pq_classes_are_the_documented_ones():
    """kernel_gjab.PQ_REFUSED is what the rows refuse (DECLARED)."""
    assert tuple(refused_pq()) == kj.PQ_REFUSED


@pytest.mark.cuda
def test_cuda_gjab_g_compile(request) -> None:
    _compile_rows("cuda", request)


@pytest.mark.hip
def test_hip_gjab_g_compile(request) -> None:
    _compile_rows("hip", request)
