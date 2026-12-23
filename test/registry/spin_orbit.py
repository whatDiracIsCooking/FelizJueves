"""The two-electron spin-orbit integrals (milestone 22): tree-state's
`references/spin-orbit.md`."""

from __future__ import annotations

from .rules import Classes, ladder

CASES = [
    # soeri3_, W_k(mn|P) on MMD (#818): interpreted against host_so through
    # (dd|d), L = 6, and compiled by nvcc and hipcc there; no card.
    *ladder("mmd", "soeri3", 0, compile=range(7)),
]

# The paths whose change touches this family (sample.py's change weighting):
# its host reference and kernels; its test files come from TESTS.
PATHS = (
    "src/felizjueves/gradient/host_so.py",
    "src/felizjueves/gradient/kernel_soeri3.py",
)

TESTS = {
    "test/test_emit_soeri3.py::test_X_compiles_the_soeri3_unit":
        Classes("mmd", "soeri3"),
}
