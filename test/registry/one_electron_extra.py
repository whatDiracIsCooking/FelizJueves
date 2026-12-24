"""The dipole `MU`, the quadrupole, the octopole, and the one-electron
matrices on the HGP and Rys engines: tree-state's
`references/one-electron-extra.md`."""

from __future__ import annotations

from .rules import MOLECULE, Allow, ById, Classes, ladder, span

CASES = [
    # The dipole on both cards through (dd) (PR #546); its (ff) cases (#627)
    # have not run on a card.
    *ladder("mmd", "dipole", 0, compile=range(7), gpu=range(7),
            cards=dict.fromkeys(("rtx3080", "rx9060xt"), range(5))),
    # The quadrupole: not compiled by nvcc or hipcc, not run on a card.
    *ladder("mmd", "quadrupole", 0, compile=range(5), gpu=range(5)),
    # HGP S, T, V and the dipole, s and p: the RTX 3080 only.
    *(case for q in ("s", "t", "v") for case in ladder(
        "hgp", q, 0, compile=range(3), gpu=range(3),
        cards={"rtx3080": range(3)})),
    # The HGP dipole and quadrupole through (ff): interpreted and compiled by
    # nvcc and hipcc; above (pp) (and the quadrupole at all) on no card.
    *ladder("hgp", "dipole", 0, compile=range(7), gpu=range(7),
            cards={"rtx3080": range(3)}),
    *ladder("hgp", "quadrupole", 0, compile=range(7), gpu=range(7)),
    # Rys S, T, V and the dipole: interpreted, compiled by nvcc and hipcc,
    # never on a card.
    *(case for q in ("s", "t", "v", "dipole")
      for case in ladder("rys", q, 0, compile=range(7))),
    # The Rys quadrupole through (ff): interpreted, and compiled by nvcc and
    # hipcc; never on a card.
    *ladder("rys", "quadrupole", 0, compile=range(7)),
    # The octopole on all three engines through (ff): interpreted (against
    # the host and libcint's int1e_rrr_cart), compile tests written; never on
    # a card.
    *(case for e in ("mmd", "hgp", "rys")
      for case in ladder(e, "octopole", 0, compile=range(7))),
]

# HGP one-electron: s and p shells only (kernel_hgp.L_MAX = 1).
_HGP = {q: span("hgp", t, 0, range(3)) for q, t in (
    ("s", "s"), ("t", "t"), ("v", "v"), ("dipole", "dipole"))}
# The HGP moments through (ff) (kernel_hgp.MOMENT_L_MAX = 3): a synthetic
# basis or a fixture's, through (dd) or (ff).
_HGP_MOMENTS = {
    **{f"{q}-synthetic_{top}": span("hgp", q, 0, range(L + 1))
       for q in ("dipole", "quadrupole") for top, L in (("d", 4), ("f", 6))},
    "dipole-hf_ccpvtz_spd_dipole": span("hgp", "dipole", 0, range(5)),
    "dipole-hf_ccpvtz_dipole": span("hgp", "dipole", 0, range(7)),
    "quadrupole-hf_ccpvtz_spd_quadrupole":
        span("hgp", "quadrupole", 0, range(5)),
}

# The paths whose change touches this family (sample.py's change weighting):
# its source, its drivers and the two engines it runs on besides MMD; its
# test files come from TESTS.
PATHS = (
    "src/felizjueves/one_electron/",
    "src/felizjueves/hgp/",
    "src/felizjueves/rys/",
    "test/mu_driver.py",
    "test/hgp_one_e_driver.py",
)

TESTS = {
    "test/test_emit_mu.py::test_X_compiles_the_mu_class": Classes("mmd", "dipole"),
    "test/test_mu_device.py::test_X_mu_every_class_through_dd_matches_host_and_libcint":
        span("mmd", "dipole", 0, range(5)),
    "test/test_mu_device.py::test_X_mu_every_class_through_ff_matches_host_and_libcint":
        span("mmd", "dipole", 0, range(7)),
    "test/test_mu_device.py::test_X_mu_programs_compile": ById({
        "hf_ccpvtz_spd_dipole": span("mmd", "dipole", 0, range(5)),
        "hf_ccpvtz_dipole": span("mmd", "dipole", 0, range(7)),
        **{name: Allow(MOLECULE) for name in (
            "h2o_sto3g", "h2o_631g", "h2o_ccpvdz")}}),
    "test/test_mu_device.py::test_X_mu_h2o_matches_libcint_and_dip_moment":
        Allow(MOLECULE),
    "test/test_mu_device.py::test_X_mu_origin_shift_against_the_cards_s":
        Allow(MOLECULE),
    "test/test_emit_quad.py::test_X_compiles_the_quad_class":
        Classes("mmd", "quadrupole"),
    "test/test_quad_device.py::test_X_quad_every_class_through_dd_matches_host_and_libcint":
        span("mmd", "quadrupole", 0, range(5)),
    "test/test_quad_device.py::test_X_quad_program_compiles":
        span("mmd", "quadrupole", 0, range(5)),
    "test/test_emit_hgp_one_e.py::test_X_compiles_the_unit": Classes("hgp", "s"),
    "test/test_emit_hgp_mu.py::test_X_compiles_the_unit":
        Classes("hgp", "dipole"),
    "test/test_hgp_one_e_device.py::test_X_hgp_moments_through_ff_match_host_and_libcint":
        ById(_HGP_MOMENTS),
    "test/test_hgp_one_e_device.py::test_X_hgp_moment_program_compiles":
        ById({q: span("hgp", q, 0, range(7))
              for q in ("dipole", "quadrupole")}),
    "test/test_hgp_one_e_device.py::test_X_hgp_one_e_matches_the_mmd_host": ById(_HGP),
    "test/test_hgp_one_e_device.py::test_X_hgp_one_e_program_compiles": ById(_HGP),
    "test/test_hgp_one_e_device.py::test_X_hgp_one_e_matches_libcint": Allow(MOLECULE),
    "test/test_emit_rys_one_e.py::test_X_compiles_the_unit": Classes("rys", "s"),
    "test/test_emit_rys_quad.py::test_X_compiles_the_unit":
        Classes("rys", "quadrupole"),
    # the unit's name (oct_ / hoct_ / roct_) names its engine
    "test/test_emit_oct.py::test_X_compiles_the_unit":
        Classes("mmd", "octopole"),
}
