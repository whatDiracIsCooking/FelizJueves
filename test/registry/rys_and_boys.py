"""Rys `F`, `J` and `K`, and the device Boys: tree-state's
`references/rys-and-boys.md`."""

from __future__ import annotations

from .rules import Allow, Classes, ladder

CASES = [
    # Interpreted and emitted; never compiled by nvcc / hipcc on a run of
    # record, never on a card.
    *(case for q in "fjk" for case in ladder("rys", q, 0, compile=range(9))),
    # The J, K and fused F nuclear gradients on Rys (gradient.kernel_grys,
    # grj_ / grk_ / grf_): interpreted through (dd|dd), L 0..8, against the
    # HGP twins, the host and PySCF; the bare --grad-rys-l ladder's compile
    # tests (each l <= 1, L 0..4) written, never run on a run of record (no
    # nvcc / hipcc in the session that wrote them); never on a card.
    *(case for q in "jkf" for case in ladder(
        "rys", q, 1, compile=range(5), interpreted=range(9))),
]

BOYS = ("the device Boys template fj_boys<M>: an order M, not an integral "
        "class")

# The paths whose change touches this family (sample.py's change weighting):
# the Rys engine and its F / J / K kernels; its test files come from TESTS.
PATHS = (
    "src/felizjueves/rys/",
    "src/felizjueves/eri/fock/kernel_frys.py",
    "src/felizjueves/eri/hjk/kernel_rj.py",
    "src/felizjueves/eri/hjk/kernel_rk.py",
    "src/felizjueves/gradient/kernel_grys.py",
)

TESTS = {
    "test/test_emit_frys.py::test_X_compiles_the_frys_class": Classes("rys", "f"),
    "test/test_emit_rj.py::test_X_compiles_the_rj_unit": Classes("rys", "j"),
    "test/test_emit_rk.py::test_X_compiles_the_rk_unit": Classes("rys", "k"),
    # one unit per case, its id the unit's name (grj_ / grk_ / grf_)
    "test/test_emit_grad_rys.py::test_X_compiles_the_rys_gradient_unit":
        Classes("rys", "j", 1),
    "test/test_emit_X.py::test_the_template_compiles": Allow(BOYS),
}
