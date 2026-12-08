"""The spherical K gradient through g (#797, #795 part 2): `ssgk_`,
compiled.

    devtools/measure.sh gk-g-compile [--backend cuda|hip]

OPT-IN: each test skips unless FJ_GK_G_STORE names the store (measure.sh
sets it to config.sh's MEASURE_GK_G_STORE, the tracked
data/measured/gk_g.json).

THE COMPILE (no card). Every ordered K class `(la, lc | lb, ld)`, each
`l <= 4` (625), of `ssgk_` (`kernel_gk`, THE SPHERICAL INPUT, the rolled
form; its `[r]^(0)` to `L + 1 = 17` at (gg|gg)). Each unit compiled ALONE
in its own process with #606's harness (`measure_df_lowstack._compile`:
the measured store's flags, `os.wait4` for the peak RSS) under a
`COMPILE_BUDGET_S = 300` s kill (a unit killed there is `over_budget`, no
figures), `FJ_GK_G_JOBS` (default 3) such processes at once: contention
only lengthens a wall clock. Source bytes, compile wall-clock, peak RSS,
registers, spill, stack. The sm_86 stack is ptxas's per-kernel frame of a
WHOLE-PROGRAM compile (`nvcc -c`, no `-rdc`): no device link follows, so
it is the frame the object carries; gfx1200's is hipcc's ScratchSize. One
row per (arch, toolchain, unit, form).

THE CLOCK is not measured: #797 does not gate timing on a card.

THE RULE is the store's `declared`, written before any row (DECLARED).
Before it, a hand probe of the top classes (#795: measure them first),
each alone, 2026-12-08: `ssgk_44_44` (gg|gg) nvcc 13.0 `sm_86` 15.9 s,
28,304 B of stack; hipcc 7.2.4 `gfx1200` 10.8 s, 25,056 B. `ssgk_43_44`
/ `ssgk_34_44` (fg|gg) 13.6 s, 22,144 B / 10.7 s, 20,736 B; `ssgk_42_42`
(gg|dd) 12.6 s, 13,168 B / 10.7 s, 12,592 B. So the rule below admits
the whole ladder unless a class between them breaks the pattern.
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

from felizjueves.gradient import kernel_gk as kg
from felizjueves.performance import measured

STORE = "FJ_GK_G_STORE"
SCHEMA = 1
STACK_BAR_B = 41_120  # FreeBreakfast's bar a thread on sm_86 (#779, #789)
L_MAX = 4

CLASSES = [(a, c, b, d) for a in range(L_MAX + 1) for c in range(L_MAX + 1)
           for b in range(L_MAX + 1) for d in range(L_MAX + 1)]

DECLARED = {
    "issue": 797,
    "question": "does every ssgk_ unit -- the K gradient over a spherical "
                "density, the rolled form, every ordered K class (la, lc | "
                "lb, ld) with each l <= 4 (625, [r] to L + 1 = 17) -- "
                "compile within 300 s and fit FreeBreakfast's stack bar on "
                "both arches",
    "rule": "per unit, over both arches: admissible when its compile "
            "finishes within COMPILE_BUDGET_S = 300 s (a unit killed there "
            "is over_budget) and its stack is at most STACK_BAR_B = "
            "41,120 B (FreeBreakfast's bar: the RTX 3080's 4 GiB device "
            "margin over 104,448 resident threads, #779, #789) on sm_86 "
            "and on gfx1200. The ladder `--grad-k-sph-l` emits a class "
            "only when its unit is admissible on both; a class that is "
            "not is recorded, named in docs/implementation/gradient.md "
            "and kernel_gk.SPH_REFUSED, and not emitted -- never admitted "
            "by moving the bar or the budget",
    "expected": "every unit admissible: the rolled form holds tables, no "
                "block, and the hand probe's top classes are 11-16 s and "
                "at most 28,304 B (module docstring)",
    "clock": "not measured (module docstring)",
    "declared": "2026-12-08, before any row of this store",
}


def _kernel(cls):
    return kg.build_gk_kernel(cls, spherical=True)


def _store_path() -> Path:
    p = os.environ.get(STORE)
    if not p:
        pytest.skip(f"the gk-g compile records are opt-in: set {STORE} "
                    "(devtools/measure.sh gk-g-compile)")
    return Path(p)


def _load(path: Path) -> dict:
    if path.is_file():
        return json.loads(path.read_text())
    return {"schema": SCHEMA, "issue": 797,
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
    only = os.environ.get("FJ_GK_G_ONLY")  # e.g. "ssgk_44_44,ssgk_42_42"
    todo = [c for c in CLASSES
            if not only or kg.gk_name(c, spherical=True) in only.split(",")]
    jobs = int(os.environ.get("FJ_GK_G_JOBS", "3"))

    def one(cls):
        kern = _kernel(cls)
        with tempfile.TemporaryDirectory() as d:
            r = _compile(backend, kern, Path(d), budget=COMPILE_BUDGET_S)
        row = {**head, "family": "ssgk", "am": list(cls), "L": sum(cls) + 1,
               "form": "rolled", **r}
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

TRACKED = Path(__file__).resolve().parent.parent / "data/measured/gk_g.json"
ARCHES = ("sm_86", "gfx1200")


def admissible(row: dict) -> bool:
    """DECLARED's rule on one row."""
    return (not row["over_budget"] and row["compile_s"] <= COMPILE_BUDGET_S
            and row["stack_bytes"] <= STACK_BAR_B)


def _rows() -> list[dict]:
    store = json.loads(TRACKED.read_text())
    assert store["declared"] == json.loads(json.dumps(DECLARED))
    return store["compile"]


def refused() -> list[tuple[int, int, int, int]]:
    """The classes the rows refuse on either arch, sorted."""
    return sorted({tuple(r["am"]) for r in _rows() if not admissible(r)})


def test_every_unit_has_a_row_on_both_arches():
    want = {(a, kg.gk_name(c, spherical=True)) for a in ARCHES
            for c in CLASSES}
    assert {(r["arch"], r["unit"]) for r in _rows()} == want


def test_the_refused_classes_are_the_documented_ones():
    """kernel_gk.SPH_REFUSED is what the rows refuse (DECLARED)."""
    assert tuple(refused()) == kg.SPH_REFUSED


@pytest.mark.cuda
def test_cuda_gk_g_compile(request) -> None:
    _compile_rows("cuda", request)


@pytest.mark.hip
def test_hip_gk_g_compile(request) -> None:
    _compile_rows("hip", request)
