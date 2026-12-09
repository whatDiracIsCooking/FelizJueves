"""`derivative_order = 2`: tree-state's `references/hessians.md`."""

from __future__ import annotations

from .rules import PROGRAM, Allow, ById, Classes, ladder, span

BOTH = ("rtx3080", "rx9060xt")

CASES = [
    # hdq / hjab through (ff) (#690): interpreted, compiled by nvcc and
    # hipcc, every class and the on-card chain on both cards.
    *(case for q in ("dq", "jab") for case in ladder(
        "mmd", q, 2, compile=range(7), gpu=range(7),
        cards=dict.fromkeys(BOTH, range(7)))),
    # d2s / d2t / d2v, unrolled, on both cards through (dd); the low-stack
    # d2v at (ff) compiled only, and so the opt-in low-stack d2s / d2t
    # (#1263).
    *(case for q in "st" for case in ladder(
        "mmd", q, 2, compile=(0, 1, 2, 3, 4, 6), gpu=range(5),
        cards=dict.fromkeys(BOTH, range(5)))),
    *ladder("mmd", "v", 2, compile=(0, 1, 2, 3, 4, 6), gpu=range(5),
            cards=dict.fromkeys(BOTH, range(5))),
    # hkx (#691): interpreted through (dd|dd) and at f, compiled by nvcc
    # and hipcc through (ff|ff), every class on both cards against the host.
    # Its spherical twin sshkx_ (#802) adds compile cases through (gg|gg),
    # L = 16, interpreted through L = 12 (the g classes' L are 4, 8, 10,
    # 12; (gg|gg) is too slow to interpret), on no card.
    *ladder("mmd", "k", 2, compile=range(17), gpu=range(13),
            interpreted=range(13),
            cards=dict.fromkeys(BOTH, range(13))),
    # d2metric, d2eri3 through (i|i) / (ff|i) (#694): interpreted, compiled
    # by nvcc and hipcc, and run on both cards against the host (2026-10-31).
    *ladder("mmd", "metric", 2, compile=range(13), gpu=range(13),
            cards=dict.fromkeys(BOTH, range(13))),
    *ladder("mmd", "eri3", 2, compile=range(13), gpu=range(13),
            cards=dict.fromkeys(BOTH, range(13))),
    # d3eri3 / d4eri3, the (mn|P) third and fourth derivatives
    # (kernel_dneri3, low-stack only): interpreted against the host through
    # la + lb + lP = 3 (d3) and 2 (d4), and d3 at (sg|s) (FJ#789), compiled
    # through (gg|8) (d3, FJ#789) and (ff|i) (d4) by nvcc and hipcc; no
    # device test.
    *ladder("mmd", "eri3", 3, compile=range(17), interpreted=range(5)),
    *ladder("mmd", "eri3", 4, compile=range(13), interpreted=range(3)),
    # d3jab / d2dq and d3kx, the Coulomb and exchange third derivatives
    # (#809): interpreted against host_d3 (held to central differences of
    # the d2 hosts) every class through (dd) / (pp|pp) and at (dd|dd) and
    # (dp|pd), compiled by nvcc and hipcc through (dd|dd); no device test.
    # d2dq's cases are the d2 DQ ladder's above (L <= 4).
    *ladder("mmd", "jab", 3, compile=range(5)),
    *ladder("mmd", "k", 3, compile=range(9),
            interpreted=(*range(5), 6, 8)),
    # kx1 / kxc (#689), the exchange derivative matrix at d1: interpreted
    # through (dd|dd) and at three f classes, compiled at the goldens and
    # (ff|ff), every class through (ff|ff) and the H2O molecules on the RX
    # 9060 XT against the host and PySCF; not run on the RTX 3080.
    *(case for q in ("kx1", "kxc") for case in ladder(
        "mmd", q, 1, compile=(0, 1, 2, 3, 4, 12), gpu=range(13),
        interpreted=(*range(9), 12),
        cards={"rx9060xt": range(13)})),
    # jx (#688), the ip1 bra half of the Coulomb derivative matrix (a d1
    # key the Hessian's CPHF right-hand side reads): interpreted through
    # (ff), compiled by nvcc and hipcc through (ff), its device test
    # (H2O STO-3G and cc-pVDZ) written, not run on either card.
    *ladder("mmd", "jx", 1, compile=range(7), gpu=range(5)),
    # d2mu / d2quad, the dipole and quadrupole Hessians (kernel_d2mu):
    # interpreted and compiled by nvcc and hipcc through (ff); no device
    # test.
    *(case for q in ("dipole", "quadrupole") for case in ladder(
        "mmd", q, 2, compile=range(7))),
    # hd2mu / hd2quad, the same Hessians on HGP (kernel_hd2mu): interpreted
    # and compiled by nvcc and hipcc through (ff); no device test.
    *(case for q in ("dipole", "quadrupole") for case in ladder(
        "hgp", q, 2, compile=range(7))),
    # hgd2s / hgd2t / hgd2v, S, T and V at d2 on HGP (kernel_hgd2):
    # interpreted and compiled by nvcc and hipcc through (ff); no device
    # test.
    *(case for q in "stv" for case in ladder("hgp", q, 2, compile=range(7))),
    # hgd2metric / hgd2eri3, the DF metric's and (mn|P)'s Hessians on HGP:
    # interpreted through L = 4, the s / p ladders compiled by nvcc and
    # hipcc; no device test.
    *ladder("hgp", "metric", 2, compile=range(3), interpreted=range(5)),
    *ladder("hgp", "eri3", 2, compile=range(4), interpreted=range(5)),
    # d2f / d2hj / d2hk, the two-electron Hessians on HGP (kernel_hgp2):
    # interpreted through (dd|dd) against the MMD hosts, compiled by nvcc
    # and hipcc through (pp|pp); no device test.
    *(case for q in "fjk" for case in ladder(
        "hgp", q, 2, compile=range(5), interpreted=range(9))),
]

# #694's ladder: one program per aux l of the d1 DF ladder's aux-i system
# (gradients.py's _LADDER, at d2).
_DF_LADDER = {
    **{f"metric-{aux}": span("mmd", "metric", 2, range(aux, 2 * aux + 1))
       for aux in range(7)},
    **{f"eri3-{aux}": span("mmd", "eri3", 2, range(aux, aux + 7))
       for aux in range(7)},
}

# H2O STO-3G's pair classes reach L = 2, cc-pVDZ's L = 4.
_HESS = {f"{name}-{which}": span("mmd", which, 2, range(top + 1))
         for name, top in (("h2o_sto3g", 2), ("h2o_ccpvdz", 4))
         for which in "stv"}
# jx's whole-molecule cells (#688): every bra class of the basis.
_JX = {name: span("mmd", "jx", 1, range(top + 1))
       for name, top in (("h2o_sto3g", 2), ("h2o_ccpvdz", 4))}

# The Coulomb Hessian's on-card chain cells (#690): every hdq ket class
# and hjab bra class of the basis.
_HJAB_CHAIN = {name: span("mmd", "jab", 2, Ls) + span("mmd", "dq", 2, Ls)
               for name, Ls in (("h2_sto3g_j", (0,)),
                                ("h2o_sto3g", range(3)),
                                ("h2o_ccpvdz", range(5)), ("sf", (0, 3, 6)))}

# hkx's whole-molecule cells (#691): every K class of the basis.
_HKX = {name: span("mmd", "k", 2, range(top + 1))
        for name, top in (("h2o_sto3g", 4), ("h2o_ccpvdz", 8))}

# kx1 / kxc's whole-molecule cells (#689): every K class of the basis, both
# forms (STO-3G is s, p; its d case and cc-pVDZ reach d).
_KX = {name: span("mmd", "kx1", 1, range(top + 1))
       + span("mmd", "kxc", 1, range(top + 1))
       for name, top in (("h2o_sto3g", 4), ("h2o_sto3g_d", 8),
                         ("h2o_ccpvdz", 8))}

# The d1 derivative matrices (#687, kernel_ip1e): a variant of the d1 S, T,
# V cases (gradients.py's), as a lever is; the rinv form at each nucleus
# is V's.
_IP1E = {f"{name}-{which}": span("mmd", which[0] if which[0] in "st" else
                                 "v", 1, range(top + 1))
         for name, top in (("h2o_sto3g", 2), ("h2o_ccpvdz", 4))
         for which in ("s", "t", "v", "rinv0", "rinv1", "rinv2")}

# The paths whose change touches this family (sample.py's change weighting):
# its source, its drivers; its test files come from TESTS.
PATHS = (
    "src/felizjueves/hessian/",
    "test/hess_driver.py",
    "test/ip1e_driver.py",
    "test/df_grad_launch.py",
)

TESTS = {
    "test/test_emit_hess.py::test_X_compiles_the_hessian_unit": Classes("mmd", "dq", 2),
    "test/test_emit_hess_1e.py::test_X_compiles_the_hessian_unit":
        Classes("mmd", "s", 2),
    "test/test_emit_hess_1e.py::test_X_compiles_the_unrolled_unit":
        Classes("mmd", "v", 2),
    "test/test_emit_hess_mu.py::test_X_compiles_the_unit":
        Classes("mmd", "dipole", 2),
    "test/test_emit_hd2mu.py::test_X_compiles_the_unit":
        Classes("hgp", "dipole", 2),
    "test/test_emit_hgp_hess.py::test_X_compiles_the_unit":
        Classes("hgp", "s", 2),
    "test/test_emit_hess_hgp.py::test_X_compiles_the_hgp_hessian_unit":
        Classes("hgp", "f", 2),
    "test/test_emit_hess_k.py::test_X_compiles_the_exchange_hessian_unit":
        Classes("mmd", "k", 2),
    "test/test_emit_hess_k_sph.py::test_X_compiles_the_unit":
        Classes("mmd", "k", 2),
    "test/test_emit_hess_kx.py::test_X_compiles_the_derivative_matrix_unit":
        Classes("mmd", "kx1", 1),
    "test/test_emit_d2metric.py::test_X_compiles_the_metric_hessian_unit":
        Classes("mmd", "metric", 2),
    "test/test_emit_d2eri3.py::test_X_compiles_the_df_hessian_unit":
        Classes("mmd", "eri3", 2),
    "test/test_emit_dneri3.py::test_X_compiles_the_derivative_unit":
        Classes("mmd", "eri3", 3),
    # each case's unit name (d3jab_, d2dq_, d3kx_) names its key
    "test/test_emit_d3jk.py::test_X_compiles_the_d3_unit":
        Classes("mmd", "jab", 3),
    # the fully spherical twins at d1..d4: each case's unit name (its id)
    # names its order
    "test/test_emit_eri3_deriv_spherical.py::test_X_compiles_the_spherical_unit":
        Classes("mmd", "eri3", 1),
    "test/test_emit_d2eri3.py::test_X_compiles_the_compact_unit":
        Classes("mmd", "eri3", 2),
    "test/test_emit_d2eri3.py::test_X_compiles_the_warp_shared_unit":
        Classes("mmd", "eri3", 2),
    "test/test_emit_d2eri3.py::test_X_compiles_the_spanning_unit":
        Classes("mmd", "eri3", 2),
    "test/test_emit_hess_1e.py::test_X_compiles_the_low_stack_st_unit":
        Classes("mmd", "s", 2),
    "test/test_emit_hess_1e.py::test_X_compiles_the_compact_d2v_unit":
        Classes("mmd", "v", 2),
    "test/test_emit_hgp_hess_df.py::test_X_compiles_the_hgp_hessian_unit":
        Classes("hgp", "metric", 2),
    "test/test_emit_ip1e.py::test_X_compiles_the_ip1_unit":
        Classes("mmd", "s", 1),
    "test/test_ip1e_device.py::test_X_ip1e_matches_the_host": ById(_IP1E),
    "test/test_ip1e_device.py::test_X_ip1e_runners_compile": ById(_IP1E),
    "test/test_hess_df_device.py::test_X_df_hessian_matches_the_host":
        Allow(PROGRAM),
    "test/test_hess_df_device.py::test_X_df_hessian_ladder_through_i":
        ById(_DF_LADDER),
    # ssd2eri3_ at a spherical Gam (#761), one class against the interpreter
    "test/test_kernel_ssd2eri3.py::test_X_ssd2eri3_is_the_interpreter":
        Classes("mmd", "eri3", 2),
    "test/test_hess_device.py::test_X_hessian_matches_the_host": ById(_HESS),
    "test/test_hess_device.py::test_X_hessian_runners_compile": ById(_HESS),
    "test/test_hess_j_device.py::test_X_hdq_matches_the_host": Classes("mmd", "dq", 2),
    "test/test_hess_j_device.py::test_X_hjab_class_matches_the_host":
        Classes("mmd", "jab", 2),
    "test/test_hess_j_device.py::test_X_hdq_other_form_matches_the_host":
        Classes("mmd", "dq", 2),
    "test/test_hess_j_device.py::test_X_hjab_other_form_matches_the_host":
        Classes("mmd", "jab", 2),
    "test/test_hjab_chain_ondevice.py::test_X_hjab_chain_matches_the_reference":
        ById(_HJAB_CHAIN),
    "test/test_emit_jx.py::test_X_compiles_the_jx_unit": Classes("mmd", "jx", 1),
    "test/test_jx_device.py::test_X_jx_class_matches_the_host":
        Classes("mmd", "jx", 1),
    "test/test_jx_device.py::test_X_jx_molecule_matches_pyscf": ById(_JX),
    "test/test_hkx_device.py::test_X_hkx_class_matches_the_host":
        Classes("mmd", "k", 2),
    "test/test_hkx_device.py::test_X_hkx_rolled_is_the_unrolled":
        Classes("mmd", "k", 2),
    "test/test_hkx_device.py::test_X_hkx_molecule_matches_pyscf": ById(_HKX),
    "test/test_kx_device.py::test_X_kx_class_matches_the_host":
        Classes("mmd", "kx1", 1),
    "test/test_kx_device.py::test_X_kx_molecule_matches_pyscf": ById(_KX),
}
