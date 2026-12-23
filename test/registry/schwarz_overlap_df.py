"""Schwarz `Q`, the cross overlap `SX`, the DF metric `(P|Q)` and the
three-center `(mn|P)`, with their HGP and Rys twins: tree-state's
`references/schwarz-overlap-df.md`."""

from __future__ import annotations

from .rules import MOLECULE, PROGRAM, Allow, ById, Classes, ladder, span

BOTH = ("rtx3080", "rx9060xt")

CASES = [
    *ladder("mmd", "schwarz", 0, compile=(0, 2, 4), gpu=(0, 2, 4),
            cards=dict.fromkeys(BOTH, (0, 2, 4))),
    # The metric through (i|i) and (mn|P) through (ff|i): both cards since #606.
    # Compiled through the same reach since the F12 twins (#815): their
    # units compile at every class of it (test_emit_f12.py); Coulomb's own
    # compile-only tests stop at L = 4.
    *ladder("mmd", "metric", 0, compile=range(13), gpu=range(13),
            cards=dict.fromkeys(BOTH, range(13))),
    *ladder("mmd", "eri3", 0, compile=range(13), gpu=range(13),
            cards=dict.fromkeys(BOTH, range(13))),
    # The HGP twins, s and p: the RTX 3080 only.
    *ladder("hgp", "metric", 0, compile=range(3), gpu=range(3),
            cards={"rtx3080": range(3)}),
    *ladder("hgp", "eri3", 0, compile=range(4), gpu=range(4),
            cards={"rtx3080": range(4)}),
    # The Rys metric through (g|h): interpreted, compiled by nvcc and hipcc,
    # never run on a card.
    *ladder("rys", "metric", 0, compile=range(10)),
    # The Rys (mn|P): units compiled through L = 4, programs and gpu tests
    # through L = 6 (the whole fixture); on no card yet. Its F12 twins (#814)
    # compile every unit through L = 9, the ladder's top.
    *ladder("rys", "eri3", 0, compile=range(10), gpu=range(7)),
]

# Schwarz's L is 2 (la + lb) (tiers.py): through la + lb = 2.
_SCHWARZ = span("mmd", "schwarz", 0, (0, 2, 4))
# The HGP DF kernels are tested for s and p shells only (HGP_DF_L_MAX = 1).
_HGP_METRIC = span("hgp", "metric", 0, range(3))
_HGP_ERI3 = span("hgp", "eri3", 0, range(4))
# The Rys (mn|P): every class through L = 4, and the whole fixture to L = 6.
_RYS_ERI3 = ById({"synthetic": span("rys", "eri3", 0, range(5)),
                  "fixture": Allow(PROGRAM),
                  "fixture-all": span("rys", "eri3", 0, range(7))})

# The paths whose change touches this family (sample.py's change weighting):
# its source, its drivers; its test files come from TESTS. The HGP twins
# make the HGP engine one of its paths, and the Rys metric the Rys engine.
PATHS = (
    "src/felizjueves/eri/density_fit/",
    "src/felizjueves/eri/schwarz.py",
    "src/felizjueves/eri/kernel_schwarz.py",
    "src/felizjueves/one_electron/kernel_sx.py",
    "src/felizjueves/hgp/",
    "src/felizjueves/rys/",
    "test/eri3_driver.py",
    "test/metric_driver.py",
    "test/schwarz_driver.py",
    "test/sx_driver.py",
)

TESTS = {
    # Schwarz.
    "test/test_schwarz_device.py::test_X_every_class_through_l4_matches_the_host":
        _SCHWARZ,
    "test/test_schwarz_device.py::test_X_schwarz_programs_compile": ById({
        "synthetic": _SCHWARZ, "h2o_sto3g_schwarz": Allow(MOLECULE),
        "h2o_631g_schwarz": Allow(MOLECULE)}),
    "test/test_schwarz_device.py::test_X_schwarz_matrix_matches_libcint":
        Allow(MOLECULE),
    # SX: every case is a pair of bases.
    "test/test_sx_device.py::test_X_cross_overlap_matches_the_host_and_libcint":
        Allow(MOLECULE),
    "test/test_sx_device.py::test_X_sx_programs_compile": Allow(MOLECULE),
    # The DF metric.
    "test/test_emit_metric.py::test_X_compiles_the_metric_class":
        Classes("mmd", "metric"),
    "test/test_metric_device.py::test_X_every_metric_class_through_l4_matches_the_host":
        span("mmd", "metric", 0, range(5)),
    "test/test_metric_device.py::test_X_metric_through_i_i_matches_libcint":
        span("mmd", "metric", 0, range(13)),
    "test/test_metric_device.py::test_X_metric_runners_compile":
        span("mmd", "metric", 0, range(5)),
    # (mn|P).
    "test/test_emit_eri3.py::test_X_compiles_the_eri3_class": Classes("mmd", "eri3"),
    # The F12 twins (#815): Yukawa and Slater, every d0 mode, the operator
    # not part of the key (a variant of the case, as a mode is).
    "test/test_emit_f12.py::test_X_compiles_the_f12_metric":
        Classes("mmd", "metric"),
    "test/test_emit_f12.py::test_X_compiles_the_f12_eri3":
        Classes("mmd", "eri3"),
    "test/test_eri3_device.py::test_X_every_eri3_class_through_l4_matches_the_host":
        span("mmd", "eri3", 0, range(5)),
    "test/test_eri3_device.py::test_X_eri3_through_ff_i_matches_libcint":
        span("mmd", "eri3", 0, range(13)),
    "test/test_eri3_device.py::test_X_eri3_programs_compile": ById({
        "synthetic": span("mmd", "eri3", 0, range(5)),
        "fixture": Allow(PROGRAM)}),
    # The packed (mn|P) (FreeBreakfast#1680), bitwise the square kernel.
    "test/test_eri3_packed_device.py::test_X_packed_eri3_through_l4_is_the_square_bitwise":
        span("mmd", "eri3", 0, range(5)),
    "test/test_eri3_packed_device.py::test_X_packed_eri3_through_ff_i_is_the_square_bitwise":
        span("mmd", "eri3", 0, range(13)),
    "test/test_eri3_packed_device.py::test_X_packed_eri3_program_compiles":
        span("mmd", "eri3", 0, range(5)),
    # Its spherical-aux mode (#743): (ll|l), l = 0..3.
    "test/test_eri3_spherical_device.py::test_X_spherical_eri3_is_the_contracted_host":
        Classes("mmd", "eri3"),
    # The fully spherical mode (#745): (aa|p), a = 0..3, p = 0..6.
    "test/test_eri3_fully_spherical_device.py::test_X_fully_spherical_eri3_is_the_contracted_host":
        Classes("mmd", "eri3"),
    # Its sub-cells (FreeBreakfast#2537): (pp|d) and (dd|p) launched split.
    "test/test_eri3_fully_spherical_device.py::test_X_sub_cells_add_up_to_the_cell":
        Classes("mmd", "eri3"),
    # Its rolled form (#748): (dd|f) and (ff|i), against the host.
    "test/test_eri3_rolled_device.py::test_X_rolled_eri3_is_the_contracted_host":
        Classes("mmd", "eri3"),
    # Its warp-per-cell form (#749): (dd|f) and (ff|i), against the host.
    "test/test_eri3_warp_device.py::test_X_warp_eri3_is_the_contracted_host":
        Classes("mmd", "eri3"),
    # The mixed-precision form: (dd|f) and (ff|i), at the FP32 tier.
    "test/test_eri3_mixed_device.py::test_X_mixed_eri3_is_the_contracted_host":
        Classes("mmd", "eri3"),
    # Dynamic precision with screening (#754): (dd|d), every bin.
    "test/test_eri3_dynamic_device.py::test_X_dynamic_eri3_keeps_each_bins_claim":
        span("mmd", "eri3", 0, (6,)),
    # The HGP twins.
    "test/test_emit_hgp_df.py::test_X_compiles_the_hgp_df_unit":
        Classes("hgp", "metric"),
    "test/test_hgp_df_device.py::test_X_hgp_metric_matches_the_host_and_libcint":
        ById({"synthetic": _HGP_METRIC, "fixture": Allow(PROGRAM)}),
    "test/test_hgp_df_device.py::test_X_hgp_eri3_matches_the_host_and_libcint":
        ById({"synthetic": _HGP_ERI3, "fixture": Allow(PROGRAM)}),
    "test/test_hgp_df_device.py::test_X_hgp_df_programs_compile":
        ById({"synthetic": _HGP_METRIC + _HGP_ERI3, "fixture": Allow(PROGRAM)}),
    # The Rys metric.
    "test/test_emit_rmetric.py::test_X_compiles_the_rmetric_unit":
        Classes("rys", "metric"),
    # The Rys twin of (mn|P).
    "test/test_emit_reri3.py::test_X_compiles_the_rys_eri3_class":
        Classes("rys", "eri3"),
    "test/test_reri3_device.py::test_X_rys_eri3_matches_the_host_and_libcint":
        _RYS_ERI3,
    "test/test_reri3_device.py::test_X_rys_eri3_programs_compile": _RYS_ERI3,
    # The F12 twins of both (#814): every unit of both ladders, its kind read
    # from the id (`rymetric_12`, `rseri3_112`).
    "test/test_emit_rys_f12.py::test_X_compiles_the_f12_unit":
        Classes("rys", "metric"),
}
