"""The spherical K Hessian through g (#802 part 2): `sshkx_`, compiled.

    devtools/measure.sh hkx-g-compile [--backend cuda|hip]

OPT-IN: each test skips unless FJ_HKX_G_STORE names the store (measure.sh
sets it to config.sh's MEASURE_HKX_G_STORE, the tracked
data/measured/hkx_g.json).

THE COMPILE (no card). Every ordered K class `(la, lc | lb, ld)`, each
`l <= 4` (625), of `sshkx_` (`kernel_hkx`, THE SPHERICAL INPUT, the rolled
form; its `[r]^(0)` to `L + 2 = 18` at (gg|gg)). Each unit compiled ALONE
in its own process with #606's harness (`measure_df_lowstack._compile`:
the measured store's flags, `os.wait4` for the peak RSS) under a
`COMPILE_BUDGET_S = 300` s kill (a unit killed there is `over_budget`, no
figures), `FJ_HKX_G_JOBS` (default 3) such processes at once: contention
only lengthens a wall clock. Source bytes, compile wall-clock, peak RSS,
registers, spill, stack. The sm_86 stack is ptxas's per-kernel frame of a
whole-program compile (`nvcc -c`, no `-rdc`); gfx1200's is hipcc's
ScratchSize. One row per (arch, toolchain, unit, form).

THE CLOCK is not measured: #802 does not gate timing on a card.

THE KET DERIVATIVE. `sshkx_` is option (a) of #795 at d2: bra-bra plus
bra-ket over every ORDERED quartet (`hessian.host`, THE EXCHANGE HESSIAN),
the ket's derivatives taken inside the (bra, ket) pair; option (b) at d2
(canonical quartets on three centres plus translational invariance) is
not built here, so these rows are (a)'s only (hessian.md).

THE RULE is the store's `declared`, written before any row (DECLARED).
Before it, a hand probe of the top classes (#802: measure them first),
each alone, 2026-12-09, nvcc 13.0 `sm_86` / hipcc 7.2.4 `gfx1200`:
`sshkx_44_44` (gg|gg) 15.9 s, 40,752 B / 18.8 s, 33,904 B; `sshkx_43_44`
14.9 s, 33,376 B / 18.9 s, 29,104 B; `sshkx_34_44` 9.4 s, 33,232 B / 10.7
s, 29,056 B; `sshkx_42_42` (gg|dd) 6.6 s, 21,936 B / 9.0 s, 18,704 B;
`sshkx_33_33` 5.4 s, 21,648 B / 8.8 s, 18,480 B. So (gg|gg) sits 368 B
under the bar on sm_86 and the rule below admits the ladder unless a
class between them breaks the pattern.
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

from felizjueves.hessian import kernel_hkx as kh
from felizjueves.performance import measured

STORE = "FJ_HKX_G_STORE"
SCHEMA = 1
STACK_BAR_B = 41_120  # FreeBreakfast's bar a thread on sm_86 (#779, #789)
L_MAX = 4

CLASSES = [(a, c, b, d) for a in range(L_MAX + 1) for c in range(L_MAX + 1)
           for b in range(L_MAX + 1) for d in range(L_MAX + 1)]

DECLARED = {
    "issue": 802,
    "question": "does every sshkx_ unit -- the K Hessian over a spherical "
                "density, the rolled form, every ordered K class (la, lc | "
                "lb, ld) with each l <= 4 (625, [r] to L + 2 = 18) -- "
                "compile within 300 s and fit FreeBreakfast's stack bar on "
                "both arches",
    "rule": "per unit, over both arches: admissible when its compile "
            "finishes within COMPILE_BUDGET_S = 300 s (a unit killed there "
            "is over_budget) and its stack is at most STACK_BAR_B = "
            "41,120 B (FreeBreakfast's bar, #779, #789, #795) on sm_86 "
            "and on gfx1200. The ladder `--hess-k-sph-l` emits a class "
            "only when its unit is admissible on both; a class that is "
            "not is recorded, named in docs/implementation/hessian.md "
            "and kernel_hkx.SPH_REFUSED, and not emitted -- never admitted "
            "by moving the bar or the budget",
    "expected": "every unit admissible: the hand probe's top class "
                "(gg|gg) is 40,752 B on sm_86, 368 B under the bar, and "
                "at most 19 s (module docstring)",
    "clock": "not measured (module docstring)",
    "ket_derivative": "option (a) only: bra-bra + bra-ket over every "
                      "ordered quartet; option (b) is not built (module "
                      "docstring)",
    "declared": "2026-12-09, before any row of this store",
}


def _kernel(cls):
    return kh.build_hkx_kernel(cls, spherical=True)


def _store_path() -> Path:
    p = os.environ.get(STORE)
    if not p:
        pytest.skip(f"the hkx-g compile records are opt-in: set {STORE} "
                    "(devtools/measure.sh hkx-g-compile)")
    return Path(p)


def _load(path: Path) -> dict:
    if path.is_file():
        return json.loads(path.read_text())
    return {"schema": SCHEMA, "issue": 802,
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
    only = os.environ.get("FJ_HKX_G_ONLY")  # e.g. "sshkx_44_44,sshkx_42_42"
    todo = [c for c in CLASSES
            if not only or kh.hkx_name(c, spherical=True) in only.split(",")]
    jobs = int(os.environ.get("FJ_HKX_G_JOBS", "3"))

    def one(cls):
        kern = _kernel(cls)
        with tempfile.TemporaryDirectory() as d:
            r = _compile(backend, kern, Path(d), budget=COMPILE_BUDGET_S)
        row = {**head, "family": "sshkx", "am": list(cls), "L": sum(cls) + 2,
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

TRACKED = Path(__file__).resolve().parent.parent / "data/measured/hkx_g.json"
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
    want = {(a, kh.hkx_name(c, spherical=True)) for a in ARCHES
            for c in CLASSES}
    assert {(r["arch"], r["unit"]) for r in _rows()} == want


def test_the_refused_classes_are_the_documented_ones():
    """kernel_hkx.SPH_REFUSED is what the rows refuse (DECLARED)."""
    assert tuple(refused()) == kh.SPH_REFUSED


@pytest.mark.cuda
def test_cuda_hkx_g_compile(request) -> None:
    _compile_rows("cuda", request)


@pytest.mark.hip
def test_hip_hkx_g_compile(request) -> None:
    _compile_rows("hip", request)
