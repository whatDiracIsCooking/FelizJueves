"""`derivative_order = 1`: tree-state's `references/gradients.md`."""

from __future__ import annotations

from .rules import PROGRAM, Allow, ById, Classes, ladder, span

BOTH = ("rtx3080", "rx9060xt")

CASES = [
    # gs, gt, gv and the gjab chain through (ff) on both cards (#614, #619).
    *(case for q in ("s", "t", "v") for case in ladder(
        "mmd", q, 1, compile=range(5), gpu=range(7),
        cards=dict.fromkeys(BOTH, range(7)))),
    # gjab likewise; its spherical twin ssgjab_ (#795) adds compile cases
    # through (gg), L = 8, interpreted there, on no card.
    *ladder("mmd", "jab", 1, compile=range(9), gpu=range(7),
            interpreted=range(9), cards=dict.fromkeys(BOTH, range(7))),
    # hgs, S on HGP (kernel_hgs): compiled through (ff), not run on a card.
    *ladder("hgp", "s", 1, compile=range(7), gpu=range(7)),
    # gk: H2O/STO-3G and CO/cc-pVTZ's 256 classes on both cards (#618).
    # Its spherical twin ssgk_ (#797) adds compile cases through (gg|gg),
    # L = 16, interpreted there, on no card.
    *ladder("mmd", "k", 1, compile=range(17), gpu=range(13),
            interpreted=range(17), cards=dict.fromkeys(BOTH, range(13))),
    # gsxeri_, the Gamma-gather (#798): d1 of `SUM Gam . G` from the packed
    # spherical slab, interpreted and compiled through (gg|gg), no card;
    # gjb_, its J gradient over a density (option (b), #796), the same.
    # xsxeri_, the d1 scatter (#811): each pass's spherical blocks
    # differentiated by their four centres into a window, uncontracted,
    # interpreted through (ff|ff) and compiled through (ff|ff), no card;
    # its row-pair form rxsxeri_ (FreeBreakfast#3206) the same.
    *ladder("mmd", "eri", 1, compile=range(17), interpreted=range(17)),
    # ghk, K at d1 on HGP: interpreted through (dd|dd), compiled at the s / p
    # classes and the d classes test_emit_grad_hk.py names; no card yet.
    *ladder("hgp", "k", 1, compile=(0, 1, 2, 3, 4, 6),
            interpreted=range(9)),
    # The DF-J terms through (ff|i) and (i|i) on both cards (#613). The
    # metric's uncontracted variant (ipmetric_, #693): compile cases through
    # (i|i), L = 12, and on both cards through (i|i) (test_ipmetric_device.py).
    *ladder("mmd", "metric", 1, compile=range(13), gpu=range(13),
            cards=dict.fromkeys(BOTH, range(13))),
    # The (mn|P) gradient's uncontracted variant (xeri3_, #692) adds compile
    # cases at L = 8, 9 and 12 and device tests that have run on no card;
    # the fully spherical twins (ssgeri3_, ssxeri3_) compile cases at every
    # L through (ff|i).
    *ladder("mmd", "eri3", 1, compile=range(13),
            gpu=range(13), cards=dict.fromkeys(BOTH, range(13))),
    # The HGP kinetic gradient, hgt_ (ss) through (ff): interpreted and
    # compiled by nvcc and hipcc, never run on a card.
    *ladder("hgp", "t", 1, compile=range(7)),
    # The HGP V gradient, ghv_ (ss) through (ff): interpreted and compiled by
    # nvcc and hipcc; its device tests (s and p) written, never run on a card.
    *ladder("hgp", "v", 1, compile=range(7), gpu=range(3)),
    # The HGP (mn|P) gradient: interpreted through L = 4, its s / p ladder
    # compiled; no card.
    *ladder("hgp", "eri3", 1, compile=range(4), interpreted=range(5)),
    # The fused Fock gradient on HGP: interpreted through (dd|dd), compiled
    # through (pp|pp), never on a card.
    *ladder("hgp", "f", 1, compile=range(5), interpreted=range(9)),
    # The metric's HGP twin (kernel_hgmetric): interpreted through L = 4,
    # compiled for s and p (test_emit_hgp_df.py), on no card.
    *ladder("hgp", "metric", 1, compile=range(3), interpreted=range(5)),
    # The DF gradients on Rys (kernel_rgmetric, kernel_rgeri3): interpreted
    # through L = 8 (N = 5), compiled by nvcc and hipcc on the bare ladders
    # and at L = 8 (test_emit_rys_grad_df.py), on no card.
    *ladder("rys", "metric", 1, compile=(0, 1, 2, 3, 4, 8),
            interpreted=range(9)),
    *ladder("rys", "eri3", 1, compile=(0, 1, 2, 8), interpreted=range(9)),
    # The dipole and quadrupole gradients (kernel_gmu): interpreted and
    # compiled by nvcc and hipcc through (ff); no device test.
    *(case for q in ("dipole", "quadrupole") for case in ladder(
        "mmd", q, 1, compile=range(7))),
    # The dipole gradient on HGP (kernel_hgmu): interpreted and compiled by
    # nvcc and hipcc through (ff); no device test.
    *ladder("hgp", "dipole", 1, compile=range(7)),
    # The quadrupole gradient on HGP (kernel_hgquad): interpreted and
    # compiled by nvcc and hipcc through (ff); no device test.
    *ladder("hgp", "quadrupole", 1, compile=range(7)),
    # S, T and V at d1 on Rys (kernel_rys_grad): interpreted through (ff);
    # their compile cases are written, no card, no device test.
    *(case for q in ("s", "t", "v") for case in ladder(
        "rys", q, 1, compile=range(7))),
]

# The uncontracted (mn|P) kernel's card ladder (#692): one program per aux l,
# as #613's; a variant of the mmd/eri3/d1 cases.
_XLADDER = {f"xeri3-{aux}": span("mmd", "eri3", 1, range(aux, aux + 7))
            for aux in range(7)}

# The uncontracted metric's card ladder (#693): one program per aux l, the
# classes lP <= lQ = l, as #613's; a variant of the mmd/metric/d1 cases.
_IPLADDER = {f"ipmetric-{aux}": span("mmd", "metric", 1, range(aux, 2 * aux + 1))
             for aux in range(7)}

# #613's ladder: one program per aux l, every class of the aux-i system
# whose aux shell is l -- the metric's lP <= lQ = l, (mn|P)'s la <= lb <= 3
# with lP = l.
_LADDER = {
    **{f"metric-{aux}": span("mmd", "metric", 1, range(aux, 2 * aux + 1))
       for aux in range(7)},
    **{f"eri3-{aux}": span("mmd", "eri3", 1, range(aux, aux + 7))
       for aux in range(7)},
}

# A molecule's pair classes: every (la, lb) up to its basis's top shell, so
# L = la + lb from 0 to twice it -- H2 STO-3G s, H2O STO-3G p, H2O cc-pVDZ
# d, CO cc-pVTZ f.
_TOP_PAIR_L = {"h2_sto3g": 0, "h2o_sto3g": 2, "h2o_ccpvdz": 4,
               "co_ccpvtz_proton": 6, "co_ccpvtz": 6}
# A `which` -> (engine, quantity): `hs` is S on HGP (kernel_hgs).
_WHICH = {"s": ("mmd", "s"), "t": ("mmd", "t"), "v": ("mmd", "v"),
          "j": ("mmd", "jab"), "hs": ("hgp", "s")}
_GRAD = {
    f"{name}-{which}": span(*_WHICH[which], 1, range(_TOP_PAIR_L[name] + 1))
    for name, whiches in (("h2o_sto3g", ("s", "t", "v", "j", "hs")),
                          ("h2o_ccpvdz", ("s", "t", "v", "j", "hs")),
                          ("co_ccpvtz_proton", ("s", "t", "v", "hs")))
    for which in whiches
}
# The on-card gjab chain (#619): DQ -> the raised [p|q] -> gjab, per bra pair.
_GJAB = {f"{name}_j-{form}": span("mmd", "jab", 1, range(_TOP_PAIR_L[name] + 1))
         for name, forms in (("h2_sto3g", ("default", "lowstack")),
                             ("h2o_sto3g", ("default", "lowstack")),
                             ("co_ccpvtz", ("default",)))
         for form in forms}

# The paths whose change touches this family (sample.py's change weighting):
# its source, its drivers; its test files come from TESTS.
PATHS = (
    "src/felizjueves/gradient/",
    "test/grad_driver.py",
    "test/df_grad_launch.py",
    "test/gk_driver.py",
    "test/ghv_driver.py",
    "test/test_xeri3_device.py",
    "test/test_ssxeri3_device.py",
    "test/test_ssgeri3_device.py",
)

TESTS = {
    "test/test_emit_grad.py::test_X_compiles_the_gradient_unit": Classes("mmd", "s", 1),
    "test/test_emit_grad_j_sph.py::test_X_compiles_the_unit":
        Classes("mmd", "jab", 1),
    "test/test_emit_grad_j_sph.py::test_X_compiles_several_densities":
        Classes("mmd", "jab", 1),
    "test/test_emit_grad_mu.py::test_X_compiles_the_unit":
        Classes("mmd", "dipole", 1),
    "test/test_emit_hgs.py::test_X_compiles_the_unit": Classes("hgp", "s", 1),
    "test/test_emit_rys_grad.py::test_X_compiles_the_unit":
        Classes("rys", "s", 1),
    "test/test_emit_hgmu.py::test_X_compiles_the_unit":
        Classes("hgp", "dipole", 1),
    "test/test_emit_hgquad.py::test_X_compiles_the_unit":
        Classes("hgp", "quadrupole", 1),
    "test/test_emit_grad_df.py::test_X_compiles_the_df_gradient_unit":
        Classes("mmd", "metric", 1),
    "test/test_emit_ipmetric.py::test_X_compiles_the_ipmetric_unit":
        Classes("mmd", "metric", 1),
    # cc-pVDZ-JKFIT on H2O: its s and p shells (Part 0), all of it through
    # (f|f) (Part 1); the aux-i ladder through (i|i) (Part 2).
    "test/test_ipmetric_device.py::test_X_ipmetric_sp_matches_the_host_and_libcint":
        span("mmd", "metric", 1, range(3)),
    "test/test_ipmetric_device.py::test_X_ipmetric_matches_the_host_and_libcint":
        span("mmd", "metric", 1, range(7)),
    "test/test_ipmetric_device.py::test_X_ipmetric_ladder_through_i":
        ById(_IPLADDER),
    "test/test_emit_grad_k.py::test_X_compiles_the_exchange_gradient_unit":
        Classes("mmd", "k", 1),
    "test/test_emit_grad_k_sph.py::test_X_compiles_the_unit":
        Classes("mmd", "k", 1),
    "test/test_emit_grad_gather.py::test_X_compiles_the_unit":
        Classes("mmd", "eri", 1),
    "test/test_emit_j_g.py::test_X_compiles_the_b_unit":
        Classes("mmd", "eri", 1),
    "test/test_emit_xsxeri.py::test_X_compiles_the_unit":
        Classes("mmd", "eri", 1),
    "test/test_emit_xsxeri.py::test_X_compiles_the_row_pair_unit":
        Classes("mmd", "eri", 1),
    "test/test_emit_j_g.py::test_X_compiles_the_split_unit":
        Classes("mmd", "j", 0),
    "test/test_emit_hgp_grad.py::test_X_compiles_the_unit": Classes("hgp", "t", 1),
    "test/test_emit_ghv.py::test_X_compiles_the_unit": Classes("hgp", "v", 1),
    # The HGP V gradient on the card: the synthetic basis and H2O reach
    # (ss) (sp) (pp).
    "test/test_ghv_device.py::test_X_ghv_matches_the_mmd_host":
        span("hgp", "v", 1, range(3)),
    "test/test_ghv_device.py::test_X_ghv_matches_pyscf":
        span("hgp", "v", 1, range(3)),
    "test/test_ghv_device.py::test_X_ghv_program_compiles":
        span("hgp", "v", 1, range(3)),
    "test/test_emit_grad_hk.py::test_X_compiles_the_hgp_exchange_gradient_unit":
        Classes("hgp", "k", 1),
    "test/test_emit_hgp_grad_df.py::test_X_compiles_the_hgp_gradient_unit":
        Classes("hgp", "eri3", 1),
    "test/test_emit_rys_grad_df.py::test_X_compiles_the_rys_gradient_unit":
        Classes("rys", "eri3", 1),
    "test/test_emit_grad_f.py::test_X_compiles_the_fock_gradient_unit":
        Classes("hgp", "f", 1),
    "test/test_emit_grad_dfx.py::test_X_compiles_the_xeri3_unit":
        Classes("mmd", "eri3", 1),
    "test/test_emit_grad_dfx.py::test_X_compiles_the_compact_unit":
        Classes("mmd", "eri3", 1),
    "test/test_emit_grad_df.py::test_X_compiles_the_compact_unit":
        Classes("mmd", "eri3", 1),
    # H2O/STO-3G against s, p, d aux shells: every class through (pp|d).
    "test/test_xeri3_device.py::test_X_xeri3_matches_the_host":
        span("mmd", "eri3", 1, range(5)),
    "test/test_xeri3_device.py::test_X_xeri3_ladder_through_i": ById(_XLADDER),
    # ssxeri3_033 on the ladder bases against the interpreter (#762).
    "test/test_ssxeri3_device.py::test_X_ssxeri3_matches_the_interpreter":
        Classes("mmd", "eri3", 1),
    # ssxeri3_010 on the geri3 bases, each cell as its sub-cells (#2535),
    # against the interpreter over the whole cells.
    "test/test_ssxeri3_device.py::test_X_ssxeri3_sub_cells_match_the_whole_cells":
        Classes("mmd", "eri3", 1),
    # ssgeri3_123 low-stack, its tables in global memory (#766), against
    # the interpreter.
    "test/test_ssgeri3_device.py::test_X_ssgeri3_matches_the_interpreter":
        Classes("mmd", "eri3", 1),
    "test/test_xeri3_device.py::test_X_xeri3_program_compiles":
        span("mmd", "eri3", 1, range(5)),
    "test/test_grad_device.py::test_X_gradient_matches_the_host": ById(_GRAD),
    # #659's compile-only twins, the registry's compile tier (L <= 4)
    "test/test_grad_device.py::test_X_gradient_runners_compile": ById(
        {k: v for k, v in _GRAD.items() if k.startswith("h2o_")}),
    "test/test_grad_df_device.py::test_X_df_gradient_matches_the_host":
        Allow(PROGRAM),
    "test/test_grad_df_device.py::test_X_df_gradient_ladder_through_i": ById(_LADDER),
    "test/test_gjab_chain_ondevice.py::test_X_gjab_chain_matches_the_host":
        ById(_GJAB),
    # gk's classes on H2O/STO-3G (s and p, every quartet below L = 5) and
    # all 256 of CO/cc-pVTZ (#618).
    "test/test_gk_device.py::test_X_gk_h2o_sto3g_both_forms":
        span("mmd", "k", 1, range(5)),
    "test/test_gk_device.py::test_X_gk_h2o_sto3g_compiles":
        span("mmd", "k", 1, range(5)),
    "test/test_gk_device.py::test_X_gk_co_ccpvtz_against_libcint":
        span("mmd", "k", 1, range(13)),
    # The whole RHF gradient on a card (#566): H2O/STO-3G and 6-31G, s and
    # p -- gs, gt, gv and the gjab chain at (ss)-(pp), every gk class
    # through (pp|pp).
    "test/test_rhf_gradient_device.py::test_X_rhf_gradient_on_the_card":
        sum((span("mmd", q, 1, range(3)) for q in ("t", "v", "jab")),
            span("mmd", "s", 1, range(3))) + span("mmd", "k", 1, range(5)),
}
