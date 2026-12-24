"""The two-electron spin-orbit integrals (milestone 22): tree-state's
`references/spin-orbit.md`."""

from __future__ import annotations

from .rules import Classes, ladder

CASES = [
    # soeri3_, W_k(mn|P) on MMD (#818): interpreted against host_so through
    # (dd|d), L = 6, and compiled by nvcc and hipcc there; no card.
    *ladder("mmd", "soeri3", 0, compile=range(7)),
    # soj_ (#819), the spin-orbit Coulomb matrix J_k on MMD: interpreted
    # every ordered class through (dd) against gradient.host_so (and the
    # whole witness against libcint), compiled by nvcc and hipcc through
    # (dd); no device test.
    *ladder("mmd", "soj", 0, compile=range(5)),
    # hsoeri3_, its HGP twin (#821): interpreted against host_so and soeri3_
    # through (dd|d), and compiled by nvcc and hipcc there; no card.
    *ladder("hgp", "soeri3", 0, compile=range(7)),
    # rsoeri3_, its Rys twin (#824): interpreted against host_so and
    # soeri3_ through (dd|d), compiled by nvcc and hipcc there; no card.
    *ladder("rys", "soeri3", 0, compile=range(7)),
    # sok_ (#820), the spin-orbit exchange matrix K_k on MMD: interpreted
    # every K class through (dd|dd) against gradient.host_so (and libcint's
    # witness quartets), compiled by nvcc and hipcc at the goldens and
    # (dd|dd); no device test.
    *ladder("mmd", "sok", 0, compile=(0, 1, 2, 3, 4, 8),
            interpreted=range(9)),
    # hsoj_ (#822), J_k on HGP: interpreted every ordered class through
    # (dd|dd) against gradient.host_so (and the whole against soj_ and
    # libcint), compiled by nvcc and hipcc through (dd|dd) but (dd|dd)
    # itself (L = 8, interpreted only in the suite); no device test.
    *ladder("hgp", "soj", 0, compile=range(8), interpreted=range(9)),
    # rsok_ (#826), its Rys twin: interpreted every K class through (dd|dd)
    # against gradient.host_so and sok_ (and libcint's witness quartets),
    # compiled by nvcc and hipcc every class there; no device test.
    *ladder("rys", "sok", 0, compile=range(9)),
    # rsoj_ (#825), J_k on Rys: interpreted every ordered class through
    # (dd|dd) against gradient.host_so (and the whole against soj_ and
    # libcint), compiled by nvcc and hipcc through (dd|dd); no device test.
    *ladder("rys", "soj", 0, compile=range(9)),
    # hsok_ (#823), K_k on HGP: interpreted every K class through (dd|dd)
    # against gradient.host_so and sok_ (and libcint's witness quartets),
    # compiled by nvcc and hipcc through (dd|dd) but (dd|dd) itself (L = 8,
    # interpreted only in the suite); no device test.
    *ladder("hgp", "sok", 0, compile=range(8), interpreted=range(9)),
]

# The paths whose change touches this family (sample.py's change weighting):
# its host reference and kernels; its test files come from TESTS.
PATHS = (
    "src/felizjueves/gradient/host_so.py",
    "src/felizjueves/gradient/kernel_soeri3.py",
    "src/felizjueves/gradient/kernel_soj.py",
    "src/felizjueves/gradient/kernel_hsoeri3.py",
    "src/felizjueves/gradient/kernel_rsoeri3.py",
    "src/felizjueves/gradient/kernel_sok.py",
    "src/felizjueves/gradient/kernel_hsoj.py",
    "src/felizjueves/gradient/kernel_rsok.py",
    "src/felizjueves/gradient/kernel_rsoj.py",
    "src/felizjueves/gradient/kernel_hsok.py",
)

TESTS = {
    "test/test_emit_soeri3.py::test_X_compiles_the_soeri3_unit":
        Classes("mmd", "soeri3"),
    "test/test_emit_soj.py::test_X_compiles_the_soj_unit":
        Classes("mmd", "soj", 0),
    "test/test_emit_hsoeri3.py::test_X_compiles_the_hsoeri3_unit":
        Classes("hgp", "soeri3"),
    "test/test_emit_rsoeri3.py::test_X_compiles_the_rsoeri3_unit":
        Classes("rys", "soeri3"),
    "test/test_emit_sok.py::test_X_compiles_the_spin_orbit_exchange_unit":
        Classes("mmd", "sok", 0),
    "test/test_emit_hsoj.py::test_X_compiles_the_hsoj_unit":
        Classes("hgp", "soj", 0),
    "test/test_emit_rsok.py::test_X_compiles_the_rsok_unit":
        Classes("rys", "sok", 0),
    "test/test_emit_rsoj.py::test_X_compiles_the_rsoj_unit":
        Classes("rys", "soj", 0),
    "test/test_emit_hsok.py::test_X_compiles_the_hsok_unit":
        Classes("hgp", "sok", 0),
}
