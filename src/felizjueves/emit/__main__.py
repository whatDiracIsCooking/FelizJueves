"""`python -m felizjueves.emit`: write the generated kernels to a directory.

THE GENERATOR'S ENTRY POINT, and the command `devtools/config.sh` names as
`KERNEL_GEN_CMD`. The project is a virtual uv project -- nothing is installed
-- so `src/` goes on the path by hand:

    PYTHONPATH=src uv run python -m felizjueves.emit --backend cuda --out DIR
    PYTHONPATH=src uv run python -m felizjueves.emit --backend hip --L 4 8
    PYTHONPATH=src uv run python -m felizjueves.emit --backend hip --pair-l 2
    PYTHONPATH=src uv run python -m felizjueves.emit --backend cuda --one-e-l 2
    PYTHONPATH=src uv run python -m felizjueves.emit --backend hip --fock-l 1
    PYTHONPATH=src uv run python -m felizjueves.emit --backend cuda --schwarz-l 2
    PYTHONPATH=src uv run python -m felizjueves.emit --backend hip --sx-l 2
    PYTHONPATH=src uv run python -m felizjueves.emit --backend cuda --metric-l 4
    PYTHONPATH=src uv run python -m felizjueves.emit --backend hip --eri3-l 4
    PYTHONPATH=src uv run python -m felizjueves.emit --backend cuda --mu-l 2
    PYTHONPATH=src uv run python -m felizjueves.emit --backend hip --quad-l 2
    PYTHONPATH=src uv run python -m felizjueves.emit --backend cuda --grad-mu-l 2
    PYTHONPATH=src uv run python -m felizjueves.emit --backend hip --hgp-one-e-l 1
    PYTHONPATH=src uv run python -m felizjueves.emit --backend cuda --hgp-mu-l 3
    PYTHONPATH=src uv run python -m felizjueves.emit --backend hip --hgp-hess-mu-l
    PYTHONPATH=src uv run python -m felizjueves.emit --backend hip \\
            --hgp-metric-l --hgp-eri3-l --hgp-grad-eri3-l
            --hgp-grad-metric-l --hgp-hess-eri3-l --hgp-hess-metric-l
    PYTHONPATH=src uv run python -m felizjueves.emit --backend cuda \\
            --rys-metric-l 4
    PYTHONPATH=src uv run python -m felizjueves.emit --backend cuda --rys-eri3-l 4
    PYTHONPATH=src uv run python -m felizjueves.emit --backend hip \\
            --rys-grad-metric-l 4 --rys-grad-eri3-l 2
    PYTHONPATH=src uv run python -m felizjueves.emit --backend cuda --hgp-j-l 1
    PYTHONPATH=src uv run python -m felizjueves.emit --backend cuda \\
            --d3-eri3-l 1 --d4-eri3-l 1 --dn-eri3-aux-l 2
    PYTHONPATH=src uv run python -m felizjueves.emit --backend cuda \\
            --d3-jab-l 2 --d3-k-l 2
    PYTHONPATH=src uv run python -m felizjueves.emit --backend hip \\
            --hgp-k-l 1 --hgp-class 2 0 1 1 --ordered

ONE LADDER PER KERNEL FAMILY (#156), one translation unit per class, each
emitted by the backend for the arch to `<out>/<kernel name>.<ext>` (`.cu`
for CUDA, `.hip` for HIP):

- the `[p|q]` ladder, `--L`: `build_pq_kernel(L)` -- the default class of
  total L, `kernel.pq_spec(L)`, one batch -- named `pq_L{L}_p{lp}_q{lq}`;
- the pair ladder, `--pair-l LMAX`: for every pair class `(la, lb)`,
  `la <= lb <= LMAX`, the pre-contraction kernel `kernel_dq.build_dq_kernel`
  (`dq_{la}_{lb}`, `Target.DQ`, #153) and the bra-transform-and-scatter
  kernel `kernel_jab.build_jab_kernel` (`jab_{la}{lb}`, `Target.JAB`, #154).
  Small units: an inlined `E` block, no Boys, no `[p|q]`.

- the one-electron ladder, `--one-e-l [LMAX]` (#242): for every pair class
  `(la, lb)`, `la <= lb <= LMAX` (3 when the flag is given bare), the
  overlap, kinetic and nuclear-attraction kernels `kernel_s.build_s_kernel`
  (`s_{la}{lb}`, `Target.S`), `kernel_t.build_t_kernel` (`t_{la}{lb}`,
  `Target.T`) and `kernel_v.build_v_kernel` (`v_{la}{lb}`, `Target.V`).
  NEVER in the no-flag default.

- the Schwarz ladder, `--schwarz-l [LMAX]`: for every pair class `(la, lb)`,
  `la <= lb <= LMAX` (2 when the flag is given bare, accepted
  0..`SCHWARZ_L_MAX` = 4), `kernel_schwarz.build_schwarz_kernel`
  (`schwarz_{la}{lb}`, `Target.SCHWARZ`): `sqrt((mn|mn))` of every AO pair,
  the quartet `(la lb|la lb)`'s recurrence at `L = 2 (la + lb)`, so LMAX = 4
  is (gg|gg) at L = 16, the `[p|q]` ladder's top. It ADDS units beside the J
  ladders, as `--one-e-l` does, and is NEVER in the no-flag default. Only
  `la <= lb`: `eri.schwarz.schwarz_classes` stages every shell pair that way.

- the full-ERI ladder, `--eri-l [LMAX]`: for every quartet of staged pair
  classes `(la lb|lc ld)`, `la <= lb <= LMAX`, `lc <= ld <= LMAX`, the bra
  pair class not after the ket's (1 when the flag is given bare, accepted
  0..`ERI_L_MAX` = 4), `kernel_eri.build_eri_kernel` (`eri_{la}{lb}{lc}{ld}`,
  `Target.ERI`): the packed AO ERI tensor, one thread per shell-pair
  quartet -- or, in the low-stack form every class with a d, f or g shell
  takes (`kernel_eri.eri_lowstack`), `n_a n_b` threads per quartet; and,
  once each, `kernel_kperm.build_kperm_kernel` (`eri_kperm`, the exchange-ordered
  matrix gathered from it) and
  `kernel_gemv.build_gemv_kernel` (`eri_jgemv`), `J` -- and `K`, over
  `eri_kperm`'s output -- as one GEMV (`eri/full_eri`). A small-system
  path: LMAX = 3 is (ff|ff) at L = 12, 55 classes; LMAX = 4 is (gg|gg) at
  L = 16, the `[p|q]` ladder's top, 120 classes (FreeBreakfast#2321). It
  ADDS units beside the J ladders and is NEVER in the no-flag default. With
  `--eri-spherical`, each class's spherical twin too (`seri_{la}{lb}{lc}{ld}`,
  `build_eri_kernel(..., spherical=True)`: every index in real solid
  harmonics, FreeBreakfast#2320).

- the dense-ERI ladder, `--dense-eri-l [LMAX]`: for every ORDERED quartet
  class `(la lb|lc ld)`, each `l <= LMAX` (1 when the flag is given bare,
  accepted 0..`DENSE_ERI_L_MAX` = 3), `kernel_dense.build_dense_kernel` in both
  layouts (`eri_dj_{la}{lb}{lc}{ld}`, `M_J[(m,n), (l,s)] = (mn|ls)`, and
  `eri_dk_...`, `M_K[(m,n), (l,s)] = (ml|ns)`, `Target.ERI_DENSE`): the
  dense AO ERI with no symmetry, a row range per launch, one thread per
  ordered shell quartet, low-stack from f as the packed ladder's
  (`eri/full_eri`). Bare: 16 classes x 2 layouts; at LMAX = 2, 81 x 2; at
  LMAX = 3, 256 x 2. It ADDS units beside the J ladders and is NEVER in the
  no-flag default.

- the cross-basis overlap ladder, `--sx-l [LMAX]`: for every ORDERED pair
  class `(la, lb)`, `la, lb <= LMAX` (2 when the flag is given bare,
  accepted 0..`ONE_E_L_MAX`), `kernel_sx.build_sx_kernel` (`sx_{la}{lb}`,
  `Target.SX`): the rectangular overlap `S_{B1,B2}` between two bases, `la`
  the row basis's shell. Every ordered class, not `la <= lb`: across two
  bases `(la, lb)` and `(lb, la)` are both reached and neither is the
  other's mirror. It ADDS units beside the J ladders, as `--one-e-l` does,
  and is NEVER in the no-flag default.

- the DF metric ladder, `--metric-l [LMAX]` (#415): for every aux class
  `(lP, lQ)`, `lP <= lQ`, `lP + lQ <= LMAX` (4 when the flag is given bare:
  the nine classes (s|s) through (d|d)), `kernel_metric.build_metric_kernel`
  (`metric_{lP}{lQ}`, `Target.METRIC`): `(P|Q)` of an auxiliary basis, the
  quartet `(lP 0|lQ 0)`'s recurrence at `L = lP + lQ`. LMAX bounds the
  class's TOTAL L, not each shell. Any LMAX >= 0 is accepted -- the builder
  is arbitrary-L -- but correctness is tested at L <= 4 only (milestone 15).
  It ADDS units beside the J ladders, as `--one-e-l` does, and is NEVER in
  the no-flag default nor in KERNEL_GEN_CMD.

- the three-center ladder, `--eri3-l [LMAX]` (#445): for every class
  `(la, lb, lP)`, `la <= lb`, `la + lb + lP <= LMAX` (4 when the flag is
  given bare: 22 classes, (ss|s) through (dd|s)),
  `kernel_eri3.build_eri3_kernel` (`eri3_{la}{lb}{lP}`, `Target.ERI3`):
  `(mn|P)` of an AO pair and one auxiliary shell, the quartet
  `(la lb|lP 0)`'s recurrence at `L = la + lb + lP`. LMAX bounds the
  class's TOTAL L, as `--metric-l`'s does; any LMAX >= 0 is accepted,
  correctness is tested at L <= 4 only. It ADDS units beside the J ladders
  and is NEVER in the no-flag default nor in KERNEL_GEN_CMD. Every name is
  `eri3_` and the three `l`s (`kernel_eri3.eri3_name`, `_`-separated once
  any `l > 9`), so no two classes share a file and none collides with
  another ladder's.

- the DF ladders on the HGP engine, `--hgp-metric-l [LMAX]` and
  `--hgp-eri3-l [LMAX]`: `kernel_hgp.build_hmetric_kernel` for every aux
  class `lP <= lQ <= LMAX` (`hmetric_{lP}{lQ}`) and
  `kernel_hgp.build_heri3_kernel` for every class `la <= lb <= LMAX`, `lP <=
  LMAX` (`heri3_{la}{lb}{lP}`): `(P|Q)` and `(mn|P)` by the HGP VRR (and
  bra HRR) instead of the MMD tower, the same parameters, launch and output
  as `metric_*` / `eri3_*`. Each class is written for all three operators
  (#816): the Coulomb unit, and its Yukawa and Slater twins `hymetric_` /
  `hsmetric_` and `hyeri3_` / `hseri3_` (one more parameter, `g`). LMAX
  bounds each SHELL here, and is accepted 0..`HGP_DF_L_MAX` = 1 ONLY (bare:
  1, so 9 and 18 units): correctness is tested for s and p shells, and above
  is a 2. They ADD units beside the J ladders and are NEVER in the no-flag
  default nor in KERNEL_GEN_CMD. Every name starts `h[ys]metric_` or
  `h[ys]eri3_`, so none collides with another ladder's.
  `--hgp-grad-eri3-l [LMAX]` is the d1 sibling on the same ladder:
  `kernel_hgeri3.build_hgeri3_kernel` (`hgeri3_{la}{lb}{lP}`,
  `SUM_mnP Gam_mnP d(mn|P)/dR`, the HGP twin of `geri3_`) for every `la <=
  lb <= LMAX`, `lP <= LMAX`, the same bound (0..1, bare 1: 6 units), the
  same rules, and every name starts `hgeri3_`. `--hgp-grad-metric-l [LMAX]`
  is the metric's: `kernel_hgmetric.build_hgmetric_kernel`
  (`hgmetric_{lP}{lQ}`, `SUM_PQ W_PQ d(P|Q)/dR`, the HGP twin of
  `gmetric_`) for every `lP <= lQ <= LMAX`, the same bound (0..1, bare 1:
  3 units), the same rules, and every name starts `hgmetric_`.
  `--hgp-hess-eri3-l [LMAX]` and `--hgp-hess-metric-l [LMAX]` are their d2
  siblings: `kernel_hgd2eri3.build_hgd2eri3_kernel` (`hgd2eri3_{la}{lb}{lP}`,
  `SUM_mnP Gam_mnP d2(mn|P)/dR dR`, the HGP twin of `d2eri3_`) and
  `kernel_hgd2metric.build_hgd2metric_kernel` (`hgd2metric_{lP}{lQ}`, the
  HGP twin of `d2metric_`), the same classes, bound (0..1, bare 1: 6 and 3
  units) and rules, every name starting `hgd2eri3_` or `hgd2metric_`.

- the DF metric ladder on Rys quadrature, `--rys-metric-l [LMAX]`:
  `kernel_rmetric.build_rmetric_kernel` for every aux class `lP <= lQ`,
  `lP + lQ <= LMAX` (`rmetric_{lP}{lQ}`): `(P|Q)` by the Rys rule
  (`fj_rys<N>`, carried in the unit) and its 2D VRR instead of the MMD
  tower, the same parameters, launch and output as `metric_*` /
  `hmetric_*`. LMAX is the class's TOTAL L, as `--metric-l`'s, accepted
  0..`RYS_METRIC_L_MAX` = 9 ONLY (the rule's N <= 5; bare: 4, 9 classes). It
  ADDS units beside the J ladders and is NEVER in the no-flag default nor
  in KERNEL_GEN_CMD. Each class is written for all three operators, as the
  HGP DF ladder's are (#816): the Coulomb `rmetric_*` and its Yukawa and
  Slater twins `rymetric_*` / `rsmetric_*` (#814; the F12 rule
  `fj_rys_yukawa<N>` / `fj_rys_slater<N>` carried beside `fj_rys<N>`, one
  more parameter, `g`, where the HGP twins carry it), so bare it writes 27
  units and 90 at the top.
  `--rys-eri3-l` the same (`reri3_*`, `ryeri3_*`, `rseri3_*`).
- the three-center ladder on the Rys engine, `--rys-eri3-l [LMAX]`: for
  every class `(la, lb, lP)`, `la <= lb`, `la + lb + lP <= LMAX` (4 when
  the flag is given bare: the 22 classes of `--eri3-l 4`),
  `kernel_reri3.build_reri3_kernel` (`reri3_{la}{lb}{lP}`, `Target.ERI3` on
  `Engine.RYS`): `(mn|P)` by the Rys rule (`fj_rys<N>`, carried in the
  unit) and its 2D VRR into `kernel_hgp`'s contracted boundary, bra HRR and
  scatter -- a drop-in for the `eri3_` / `heri3_` unit of the class. LMAX
  bounds the class's TOTAL L, as `--eri3-l`'s does, and is accepted
  0..`RYS_ERI3_L_MAX` = 9 ONLY (the rule stops at N = 5; above is a 2). It
  ADDS units beside the J ladders and is NEVER in the no-flag default nor
  in KERNEL_GEN_CMD. Each class is written for all three operators
  (`reri3_*`, `ryeri3_*`, `rseri3_*`, #814; `--rys-metric-l`'s rule), so
  every name starts `r[ys]eri3_` and none collides with another ladder's.
  The `cuda` and `hip` backends carry `fj_rys`; there is no CLI `gpu`
  backend.
- the DF gradients on Rys quadrature, `--rys-grad-metric-l [LMAX]` and
  `--rys-grad-eri3-l [LMAX]`: `kernel_rgmetric.build_rgmetric_kernel`
  (`rgmetric_{lP}{lQ}`, `SUM_PQ W_PQ d(P|Q)/dR`) for every `lP <= lQ`,
  `lP + lQ <= LMAX` (bare 4: 9 units), and `kernel_rgeri3.
  build_rgeri3_kernel` (`rgeri3_{la}{lb}{lP}`, `SUM_mnP Gam_mnP
  d(mn|P)/dR`) for every `la <= lb`, `la + lb + lP <= LMAX` (bare 2: 7
  units): the Rys twins of `hgmetric_` / `hgeri3_` (and so of `gmetric_` /
  `geri3_`), the same parameters, launch and `G` contract. LMAX is the
  class's TOTAL L, accepted 0..`RYS_GRAD_METRIC_L_MAX` /
  `RYS_GRAD_ERI3_L_MAX` = 8 ONLY (the raised class reaches L + 1, and the
  rule stops at N = 5). They ADD units beside the J ladders and are NEVER
  in the no-flag default nor in KERNEL_GEN_CMD. Every name starts
  `rgmetric_` or `rgeri3_`.

- the dipole ladder, `--mu-l [LMAX]` (#522): for every pair class
  `(la, lb)`, `la <= lb <= LMAX` (2 when the flag is given bare),
  `kernel_mu.build_mu_kernel` (`mu_{la}{lb}`, `Target.DIPOLE`): one fused
  kernel per class writing every component x, y, z of `<a| q (r - C) |b>`,
  the origin `C` and the charge `q` runtime scalars. Accepted 0..`MU_L_MAX`
  = 3 ONLY (milestone 19 stopped at (dd) by decision; #627 lifted it to
  (ff), L = 6, held to libcint on the host and interpreted, and compiled
  by nvcc and hipcc), so nothing above f can be written by this CLI; above
  it is a 2. The bare flag stays 2, (ss) through (dd). It ADDS units beside
  the J ladders, as `--one-e-l` does, and is NEVER in the no-flag default
  nor in KERNEL_GEN_CMD. Only `la <= lb`, the one-electron ladder's set:
  the `(lb, la)` unit a basis also reaches is the same builder's text,
  built by its driver.

- the quadrupole ladder, `--quad-l [LMAX]`: for every pair class
  `(la, lb)`, `la <= lb <= LMAX` (2 when the flag is given bare),
  `kernel_mu.build_quad_kernel` (`quad_{la}{lb}`, `Target.QUADRUPOLE`): the
  dipole's builder at `e = 2`, one fused kernel per class writing the six
  second moments xx, xy, xz, yy, yz, zz of `<a| q (r - C)(r - C) |b>`, the
  origin `C` and the charge `q` runtime scalars. Accepted 0..`QUAD_L_MAX`
  = 2 ONLY, the dipole's cap and for its reason (validated against
  libcint's `int1e_rr_cart` through (dd)); above it is a 2. It ADDS units
  beside the J ladders, as `--mu-l` does, and is NEVER in the no-flag
  default nor in KERNEL_GEN_CMD. Every name starts `quad_`, so none
  collides with another ladder's.

- the gradient ladder, `--grad-l [LMAX]` (`felizjueves.gradient`): for
  every pair class `(la, lb)`, `la <= lb <= LMAX` (2 when the flag is
  given bare), the four d1 kernels `gs_`, `gt_`, `gv_{la}{lb}`
  (`kernel_g1e`: `SUM_mn M_mn dX_mn/dR` for `S`, `T` and `V`, the
  Hellmann-Feynman term included) and `gjab_{la}{lb}` (`kernel_gjab`:
  `dE_J/dR` from `J_p` one Hermite order higher). Accepted
  0..`GRAD_L_MAX` = 3 (validated through (ff), interpreted); above it is a
  2. The `[p|q]` kernel `gjab` reads is an ordinary d0 class with the bra
  raised by one (`kernel_gjab.gjab_pq_spec`), written by `--class LA+1 LB
  LC LD`, not by this flag. It ADDS units beside the J ladders, as
  `--mu-l` does, and is NEVER in the no-flag default nor in
  KERNEL_GEN_CMD. Every name starts `gs_`, `gt_`, `gv_` or `gjab_`, so
  none collides with another ladder's.

- the moment-gradient ladder, `--grad-mu-l [LMAX]`
  (`gradient.kernel_gmu`): for every pair class `(la, lb)`, `la <= lb <=
  LMAX` (2 when the flag is given bare), the dipole's and the
  quadrupole's d1 kernels `gmu_` and `gquad_{la}{lb}` (`SUM_mn M_mn
  dMU^c_mn/dR` per component about a fixed origin). Accepted
  0..`GRAD_MU_L_MAX` = 3 (validated through (ff), interpreted, against
  the host and, through it, libcint's `int1e_irp` / `int1e_irrp`); above
  it is a 2. It ADDS units beside the J ladders, as `--grad-l` does, and
  is NEVER in the no-flag default nor in KERNEL_GEN_CMD. Every name
  starts `gmu_` or `gquad_`, so none collides with another ladder's.

- the spherical J-gradient ladder, `--grad-j-sph-l [LMAX]`
  (`gradient.kernel_gjab` THE SPHERICAL INPUT, #795): for every pair class
  `(la, lb)`, `la <= lb <= LMAX` (2 when the flag is given bare),
  `ssgjab_{la}{lb}` (the d1 `gjab` over a density in real solid
  harmonics, the low-stack form) and the spherical ket pre-contraction
  `dq_{la}_{lb}_sph` (`kernel_dq`, `density="sph"`); with
  `--grad-j-max-dens N` (default 1) the gradient units are SEVERAL
  DENSITIES, `ssgjab_{la}{lb}_d{N}` (`n_dens` densities a launch, 1 to
  N). Accepted 0..`GRAD_J_SPH_L_MAX` = 4 (interpreted against the
  Cartesian kernels over `Cᵀ Ms C` through (gg) and the host at (gg);
  every unit compiled by nvcc and hipcc, data/measured/gjab_g.json); above
  it is a 2. The `[p|q]` classes `gjab` reads are the J chain's, written by
  `--class`, not by this flag, and the one-batch form cannot serve the top
  ones (`kernel_gjab.PQ_REFUSED`, docs/implementation/gradient.md). It ADDS
  units beside the J ladders, as `--grad-l` does, and is NEVER in the
  no-flag default nor in KERNEL_GEN_CMD. Every name starts `ssgjab_` or
  ends `_sph`, so none collides with another ladder's.

- the exchange-gradient ladder, `--grad-k-l [LMAX]`
  (`gradient.kernel_gk`): for every K class `(la, lc | lb, ld)`, the
  Hermite pairing, each `l <= LMAX` (1 when the flag is given bare: the
  16 classes with every shell s or p), `gk_{la}{lc}_{lb}{ld}`, `dE_K/dR`
  on the bra's two centres. Accepted 0..`GRAD_K_L_MAX` = 3 (validated
  through (ff|ff); from L = 5 and for every class with an f shell each
  unit is `kernel_gk`'s ROLLED form, #618); above it is a 2. It ADDS
  units beside the J ladders, as `--grad-l` does, and
  is NEVER in the no-flag default nor in KERNEL_GEN_CMD.

- the spherical exchange-gradient ladder, `--grad-k-sph-l [LMAX]`
  (`gradient.kernel_gk` THE SPHERICAL INPUT, #797): for every K class
  `(la, lc | lb, ld)`, each `l <= LMAX` (2 when the flag is given bare),
  `ssgk_{la}{lc}_{lb}{ld}`, the d1 `gk` over a density in real solid
  harmonics (the rolled form), less `kernel_gk.SPH_REFUSED` (none).
  Accepted 0..`GRAD_K_SPH_L_MAX` = 4 (interpreted against the rolled
  Cartesian kernel over `Cᵀ Ms C` through (gg|gg) and the host and libcint
  at g; every unit compiled by nvcc and hipcc, data/measured/gk_g.json);
  above it is a 2. It ADDS units beside the J ladders, as `--grad-k-l`
  does, and is NEVER in the no-flag default nor in KERNEL_GEN_CMD. Every
  name starts `ssgk_`, so none collides with another ladder's.
- the Gamma-gather ladder, `--grad-gather-l [LMAX]`
  (`gradient.kernel_ggather`, #798): for every full-ERI class `(la lb|lc
  ld)`, `la <= lb`, `lc <= ld`, each `l <= LMAX` (2 when the flag is given
  bare), `gsxeri_{la}{lb}{lc}{ld}`, the d1 of `SUM Gam . G` read straight
  from `sxeri_`'s packed spherical slab (one pass's term at a scale),
  less `kernel_ggather.REFUSED` (none).
  Accepted 0..`GRAD_GATHER_L_MAX` = 4 (interpreted against
  `gradient.host_gather` through L = 4 and at g, the host held to central
  differences and to libcint's `int2e_ip1`; every unit compiled by nvcc and
  hipcc, data/measured/gather.json); above it is a 2. It ADDS units beside
  the J ladders, is NEVER in the no-flag default nor in KERNEL_GEN_CMD, and
  every name starts `gsxeri_`.

- the J gradient's option (b) ladder, `--grad-j-b-l [LMAX]`
  (`gradient.kernel_ggather`, `density=True`, #796): `--grad-gather-l`'s
  classes, `gjb_{la}{lb}{lc}{ld}`, `dE_J/dR` over the canonical half of
  the quartets on three centres, the weight formed from a spherical
  density, less `kernel_ggather.J_REFUSED`. Accepted 0..4 (bare 2), above
  it a 2 (interpreted against the host gather and `host.coulomb_gradient`;
  every unit compiled by nvcc and hipcc, data/measured/j_g.json). NEVER in
  the bare default nor in KERNEL_GEN_CMD.

- the split `[p|q]` ladder, `--pq-split` (`mmd.kernel.build_pq_split`,
  #796): for every Hermite class of `kernel_gjab.PQ_SPLIT` (the `[p|q]`
  classes the spherical J gradient reads at g that the one-batch form
  cannot serve), its measured split, `pq_L{L}_p{lp}_q{lq}[_{batch}]_c{i}of{n}`
  (every kernel of the class, atomized, launched into one zeroed `J`).
  A flag, no level; NEVER in the bare default nor in KERNEL_GEN_CMD.

- the HGP exchange-gradient ladder, `--grad-hk-l [LMAX]`
  (`gradient.kernel_ghk`): `--grad-k-l`'s classes, `dE_K/dR` by the HGP
  recurrence, `ghk_{la}{lc}_{lb}{ld}` (1 bare: 16 units). Accepted
  0..`GRAD_HK_L_MAX` = 2 (validated through (dd|dd), interpreted); above
  it is a 2. It ADDS units beside the J ladders and is NEVER in the
  no-flag default nor in KERNEL_GEN_CMD.

- the fused Fock gradient ladder, `--grad-f-l [LMAX]`
  (`gradient.kernel_gf`): for every F class of milestone 12's ladder
  (`fock_classes`: AO order, canonical, each `l <= LMAX`; 1 when the flag
  is given bare, the six classes through (pp|pp)), `gf_{la}{lb}{lc}{ld}`,
  `dE_J/dR - 1/2 dE_K/dR` on all four centres by the HGP recurrence.
  Accepted 0..`GRAD_F_L_MAX` = 2 (validated through (dd|dd), interpreted);
  above it is a 2. It ADDS units beside the J ladders, as `--grad-k-l`
  does, and is NEVER in the no-flag default nor in KERNEL_GEN_CMD. Every
  name starts `gf_`, so none collides with another ladder's (the d0 F
  units are `f_...`, on the separate `--fock-l` path).

- the Rys gradient ladder, `--grad-rys-l [LMAX]` (`gradient.kernel_grys`):
  the J, K and fused F nuclear gradients on Rys quadrature, the HGP
  gradient kernels with the primitive quartet's VRR replaced by the Rys
  rule and 2D VRR -- `grj_{la}{lb}{lc}{ld}` for every ORDERED J class,
  `grk_{la}{lc}_{lb}{ld}` for every K class, `grf_{la}{lb}{lc}{ld}` for
  every F class of milestone 12's ladder, each `l <= LMAX` (1 bare: 16 +
  16 + 6 = 38 units). Accepted 0..`GRAD_RYS_L_MAX` = 2 (the rule's five
  nodes reach `L + 1 = 9`); above it is a 2. It ADDS units beside the J
  ladders and is NEVER in the no-flag default nor in KERNEL_GEN_CMD.

- the DF gradient ladder, `--grad-df-l [LMAX] [--grad-df-aux-l AUXMAX]`
  (`felizjueves.gradient`), split as FreeBreakfast's `df_kernels.py` is
  (#613): LMAX the orbital `l` per shell, AUXMAX the aux `l`.
  `gmetric_{lP}{lQ}` (`kernel_gmetric`: `SUM_PQ W_PQ d(P|Q)/dR`) for every
  `lP <= lQ <= AUXMAX`, and `geri3_{la}{lb}{lP}` (`kernel_geri3`: `SUM_mnP
  Gam_mnP d(mn|P)/dR`) for every `la <= lb <= LMAX`, `lP <= AUXMAX` (1 and
  2 when the flags are given bare or AUXMAX omitted: 6 + 9 units).
  Accepted 0..`GRAD_DF_L_MAX` = 3 and 0..`GRAD_DF_AUX_L_MAX` = 6 (every
  class through (ff|i) and (i|i), interpreted against the host and on both
  cards); above either it is a 2, and `--grad-df-aux-l` without
  `--grad-df-l` is a 2. Each builder picks its own form (the low-stack one
  from `kernel_geri3.LOWSTACK_MIN_L` / `kernel_gmetric.LOWSTACK_MIN_L`).
  It ADDS units beside the J ladders, as `--grad-l` does, and is NEVER in
  the no-flag default nor in KERNEL_GEN_CMD. Every name starts `gmetric_`
  or `geri3_`, so none collides with another ladder's.

- the UNCONTRACTED (mn|P) derivative ladder, `--grad-dfx-l [LMAX]
  [--grad-dfx-aux-l AUXMAX]` (#692): `xeri3_{la}{lb}{lP}`
  (`gradient.kernel_xeri3`: `X[k, m, n, P] = (nabla_k m n|P)`, libcint's
  `int3c2e_ip1`, over one aux block, for a DF Hessian) for every `la <= lb
  <= LMAX`, `lP <= AUXMAX` -- `--grad-df-l`'s three-center classes under
  its limits and defaults (bare: 9 units; 0..3 and 0..6, interpreted
  against the host through (ff|i)); above either it is a 2, and
  `--grad-dfx-aux-l` without `--grad-dfx-l` is a 2. One form at every
  class. It ADDS units as `--grad-df-l` does, and is NEVER in the no-flag
  default nor in KERNEL_GEN_CMD. Every name starts `xeri3_`, which no other
  ladder's prefix (`eri3_`, `geri3_`, `heri3_`, `hgeri3_`, `reri3_`,
  `d2eri3_`) is, so none collides.

- the spin-orbit three-center ladder, `--so-eri3-l [LMAX]` (#818):
  `soeri3_{la}{lb}{lP}` (`gradient.kernel_soeri3`: `X[k, m, n, P] =
  ((nabla m x nabla n)_k|P)`, libcint's `int3c2e_pvxp1`, over one aux
  block) for every `la <= lb <= LMAX`, `lP <= LMAX` (1 bare: 6 units;
  0..`SO_ERI3_L_MAX` = 2, interpreted against `gradient.host_so` through
  (dd|d)); above it is a 2. It ADDS units as `--grad-dfx-l` does, and is
  NEVER in the no-flag default nor in KERNEL_GEN_CMD. Every name starts
  `soeri3_`, which no other ladder's prefix is.

- its HGP twin, `--hgp-so-eri3-l [LMAX]` (#821): `hsoeri3_{la}{lb}{lP}`
  (`gradient.kernel_hsoeri3`: the same tensor by the four shifted classes
  `(a +- 1, b +- 1|P)` of one HGP VRR and their bra HRRs) over the same
  classes (1 bare: 6 units; 0..`HGP_SO_ERI3_L_MAX` = 2, interpreted against
  `gradient.host_so` and `soeri3_` through (dd|d)); above it is a 2. It
  ADDS units, NEVER in the no-flag default nor in KERNEL_GEN_CMD. Every
  name starts `hsoeri3_`, which no other ladder's prefix is.
- its Rys twin, `--rys-so-eri3-l [LMAX]` (#824): `rsoeri3_{la}{lb}{lP}`
  (`gradient.kernel_rsoeri3`, the same tensor, parameters and staging, the
  two gradients on the Rys 2D integrals) over the same classes (1 bare: 6
  units; 0..`RYS_SO_ERI3_L_MAX` = 2, interpreted against `gradient.host_so`
  and `soeri3_` through (dd|d)); above it is a 2. It ADDS units, NEVER in
  the no-flag default nor in KERNEL_GEN_CMD. Every name starts `rsoeri3_`.

- the Coulomb-Hessian ladder, `--hess-l [LMAX]` (`felizjueves.hessian`):
  for every pair class `(la, lb)`, `la <= lb <= LMAX` (1 when the flag is
  given bare), `hdq_{la}{lb}` (`kernel_hdq`: the ket pre-contraction
  differentiated on each ket centre, `Target.DQ` at d1) and
  `hjab_{la}{lb}` (`kernel_hjab`: `d2 E_J/dR dR` from `J_p` two bra
  orders up and from `J_p` of the derivative kets, `Target.JAB` at d2).
  Each unit in its default form (#690: `hjab` rolled from `la + lb = 3`,
  `hdq` from `lc + ld = 5`; the unrolled `hjab` is ~1 MB at (dd)).
  Accepted 0..`HESS_L_MAX` = 3 (validated through (ff), interpreted and
  on both cards); above it is a 2. The two `[p|q]`
  classes `hjab` reads are ordinary d0 classes
  (`kernel_hjab.hjab_pq2_spec`, `hjab_pq1_spec`), written by `--class`,
  not by this flag. It ADDS units beside the J ladders, as `--grad-l`
  does, and is NEVER in the no-flag default nor in KERNEL_GEN_CMD. Every
  name starts `hdq_` or `hjab_`, so none collides with another ladder's.

- the Coulomb derivative matrix ladder, `--jx-l [LMAX]`
  (`hessian.kernel_jx`, #688): for every ORDERED bra pair class `(la,
  lb)`, each `l <= LMAX` (2 when the flag is given bare), `jx_{la}{lb}`,
  the ip1 bra half of `J^X`, `J1[k, m, n] = SUM_ls (dA_k m n|ls) D_ls`
  (`Target.JX` at d1). Ordered because a bra class is `class_pairs`',
  as for `--grad-l`'s `gjab`. Accepted 0..`JX_L_MAX` = 3 (validated
  through (ff), interpreted); above it is a 2. The `[p|q]` class it reads
  is `gjab`'s (`kernel_jx.jx_pq_spec`), written by `--class`, not by this
  flag; the ket half needs no unit of its own (`hdq_` and the d0 `jab_`).
  It ADDS units beside the J ladders, as `--grad-l` does, and is NEVER in
  the no-flag default nor in KERNEL_GEN_CMD. Every name starts `jx_`, so
  none collides with another ladder's (`jab_`, `gjab_`, `hjab_`).

- the spin-orbit Coulomb matrix ladder, `--soj-l [LMAX]`
  (`gradient.kernel_soj`, #819): for every ORDERED bra pair class `(la,
  lb)`, each `l <= LMAX` (1 when the flag is given bare), `soj_{la}{lb}`,
  `J_k(mn) = SUM_ls D_ls W_k(mn|ls)` (`Target.SOJ`, order 0). Accepted
  0..`SOJ_L_MAX` = 2 (validated through (dd), interpreted); above it is a
  2. The `[p|q]` class it reads (the bra raised by two,
  `kernel_soj.soj_pq_spec`) is written by `--class`, not by this flag. It
  ADDS units beside the J ladders and is NEVER in the no-flag default nor
  in KERNEL_GEN_CMD. Every name starts `soj_`.

- its HGP twin's ladder, `--hsoj-l [LMAX]` (`gradient.kernel_hsoj`, #822):
  for every ORDERED class `(la lb | lc ld)`, each `l <= LMAX` (1 when the
  flag is given bare: 16 units), `hsoj_{la}{lb}{lc}{ld}`, `J_k` on the HGP
  recurrence (`Target.SOJ` on `Engine.HGP`, order 0; the key is the bra
  pair, the ket class the builder's argument). Accepted 0..`HSOJ_L_MAX` =
  2 (validated through (dd|dd), interpreted); above it is a 2. It ADDS
  units beside the J ladders and is NEVER in the no-flag default nor in
  KERNEL_GEN_CMD. Every name starts `hsoj_`.

- its Rys twin's ladder, `--rsoj-l [LMAX]` (`gradient.kernel_rsoj`, #825):
  for every ORDERED class `(la lb | lc ld)`, each `l <= LMAX` (1 when the
  flag is given bare: 16 units), `rsoj_{la}{lb}{lc}{ld}`, `J_k` on Rys
  quadrature (`Target.SOJ` on `Engine.RYS`, order 0; the key is the bra
  pair, the ket class the builder's argument). Accepted 0..`RSOJ_L_MAX` =
  2 (validated through (dd|dd), interpreted); above it is a 2. It ADDS
  units beside the J ladders and is NEVER in the no-flag default nor in
  KERNEL_GEN_CMD. Every name starts `rsoj_`.

- the exchange-Hessian ladder, `--hess-k-l [LMAX]`
  (`hessian.kernel_hkx`): for every K class `(la, lc | lb, ld)`, the
  Hermite pairing, each `l <= LMAX` (1 when the flag is given bare: the
  16 classes with every shell s or p), `hkx_{la}{lc}_{lb}{ld}`, the whole
  skeleton `d2 E_K/dR dR` of the class (`Target.K` at d2), in its
  default form (rolled from L = 3, #691). Accepted 0..`HESS_K_L_MAX` = 3
  (validated through (ff|ff): interpreted, and on both cards); above it
  is a 2. It ADDS units beside the J ladders, as `--grad-k-l` does,
  and is NEVER in the no-flag default nor in KERNEL_GEN_CMD. Every name
  starts `hkx_`, so none collides with another ladder's (HGP's `K` is
  `hk_`).

- the spherical exchange-Hessian ladder, `--hess-k-sph-l [LMAX]`
  (`hessian.kernel_hkx` THE SPHERICAL INPUT, #802 part 2): for every K
  class `(la, lc | lb, ld)`, each `l <= LMAX` (2 when the flag is given
  bare), `sshkx_{la}{lc}_{lb}{ld}`, the d2 `hkx` over a density in real
  solid harmonics (the rolled form), less `kernel_hkx.SPH_REFUSED`.
  Accepted 0..`HESS_K_SPH_L_MAX` = 4 (interpreted against the rolled
  Cartesian kernel over `Cᵀ Ms C`, the host and libcint at g; every unit
  compiled by nvcc and hipcc, data/measured/hkx_g.json); above it is a 2.
  It ADDS units beside the J ladders, as `--hess-k-l` does, and is NEVER
  in the no-flag default nor in KERNEL_GEN_CMD. Every name starts
  `sshkx_`, so none collides with another ladder's.

- the exchange derivative matrix ladder, `--hess-kx-l [LMAX]`
  (`hessian.kernel_kx`, #689): for every K class `(la, lc | lb, ld)`, the
  Hermite pairing, each `l <= LMAX` (1 when the flag is given bare: the
  16 classes with every shell s or p), BOTH forms, `kx1_{la}{lc}_{lb}{ld}`
  (`Target.KX1`, the derivative on the matrix index, ip1) and
  `kxc_{la}{lc}_{lb}{ld}` (`Target.KXC`, on the contracted index), the
  exchange part of the RHF Hessian's derivative Fock matrix. Accepted
  0..`HESS_KX_L_MAX` = 3 (validated through (ff|ff), interpreted); above
  it is a 2. It ADDS units beside the J ladders, as `--grad-k-l` does,
  and is NEVER in the no-flag default nor in KERNEL_GEN_CMD. Every name
  starts `kx1_` or `kxc_`, so none collides with another ladder's.

- the spin-orbit exchange matrix ladder, `--sok-l [LMAX]`
  (`gradient.kernel_sok`, #820): for every K class `(la, lc | lb, ld)`,
  the Hermite pairing, each `l <= LMAX` (1 when the flag is given bare:
  the 16 classes with every shell s or p), `sok_{la}{lc}_{lb}{ld}`
  (`Target.SOK`, `K_k(ab) = SUM_cd D_cd W_k(ac|db)`, the curl of the bra
  record's two functions). Accepted 0..`SOK_L_MAX` = 2 (validated through
  (dd|dd), interpreted); above it is a 2. It ADDS units beside the J
  ladders, as `--hess-kx-l` does, and is NEVER in the no-flag default nor
  in KERNEL_GEN_CMD. Every name starts `sok_`, so none collides with
  another ladder's.
- its Rys twin's ladder, `--rsok-l [LMAX]` (`gradient.kernel_rsok`, #826):
  the same K classes (1 bare: 16 units), `rsok_{la}{lc}_{lb}{ld}`, `K_k`
  on Rys quadrature (`Target.SOK` on `Engine.RYS`; `sok_`'s parameters and
  records, the two gradients on the 2D integrals). Accepted
  0..`RSOK_L_MAX` = 2 (validated through (dd|dd), interpreted); above it
  is a 2. It ADDS units beside the J ladders and is NEVER in the no-flag
  default nor in KERNEL_GEN_CMD. Every name starts `rsok_`.

- its HGP twin's ladder, `--hsok-l [LMAX]` (`gradient.kernel_hsok`, #823):
  for every K class `(la, lc | lb, ld)`, each `l <= LMAX` (1 when the flag
  is given bare: 16 units), `hsok_{la}{lc}_{lb}{ld}`, `K_k` on the HGP
  recurrence (`Target.SOK` on `Engine.HGP`, order 0). Accepted
  0..`HSOK_L_MAX` = 2 (validated through (dd|dd), interpreted); above it is
  a 2. It ADDS units beside the J ladders and is NEVER in the no-flag
  default nor in KERNEL_GEN_CMD. Every name starts `hsok_`.

- the one-electron Hessian ladder, `--hess-one-e-l [LMAX]`
  (`hessian.kernel_h1e`): for every pair class `(la, lb)`,
  `la <= lb <= LMAX` (2 when the flag is given bare), the three d2
  kernels `d2s_`, `d2t_`, `d2v_{la}{lb}` (`SUM_mn M_mn d2X_mn/dR dR` for
  `S`, `T` and `V`, the operator's centre-nucleus and nucleus-nucleus
  terms included). Accepted 0..`HESS_ONE_E_L_MAX` = 3 (validated through
  (ff), interpreted); above it is a 2. It ADDS units beside the J
  ladders, as `--hess-l` does, and is NEVER in the no-flag default nor in
  KERNEL_GEN_CMD. Every name starts `d2s_`, `d2t_` or `d2v_` (not `hs_`:
  the HGP one-electron ladder's), so none collides with another ladder's.

- the moment-Hessian ladder, `--hess-mu-l [LMAX]`
  (`hessian.kernel_d2mu`): for every pair class `(la, lb)`,
  `la <= lb <= LMAX` (2 when the flag is given bare), the dipole's and the
  quadrupole's d2 kernels `d2mu_` and `d2quad_{la}{lb}` (`SUM_mn M_mn
  d2MU^c_mn/dR dR` per component about a fixed origin). Accepted
  0..`HESS_MU_L_MAX` = 3 (validated through (ff), interpreted, against the
  host and, through it, central differences of the d1 host); above it is a
  2. It ADDS units beside the J ladders, as `--hess-one-e-l` does, and is
  NEVER in the no-flag default nor in KERNEL_GEN_CMD. Every name starts
  `d2mu_` or `d2quad_`, so none collides with another ladder's.

- the HGP two-electron Hessian ladder, `--hess-hgp-l [LMAX]`
  (`hessian.kernel_hgp2`): for every F class of milestone 12's ladder
  (`fock_classes`: AO order, canonical) with each `l <= LMAX` (1 when the
  flag is given bare: 6 classes, 18 units), the fused F's, HGP J's and HGP
  K's d2 kernels `d2f_`, `d2hj_` and `d2hk_{la}{lb}{lc}{ld}` (the ERI's AO
  order; for K that is its `(la, lc | lb, ld)` pairing). Accepted
  0..`HESS_HGP_L_MAX` = 2 (validated through (dd|dd), interpreted, against
  `hessian.host`); above it is a 2. It ADDS units beside the J ladders and
  is NEVER in the no-flag default nor in KERNEL_GEN_CMD. Every name starts
  `d2f_`, `d2hj_` or `d2hk_`, so none collides with another ladder's.

- the one-electron derivative-matrix ladder, `--ip-one-e-l [LMAX]`
  (`hessian.kernel_ip1e`, #687): for every pair class `(la, lb)`,
  `la <= lb <= LMAX` (2 when the flag is given bare), `ips_`, `ipt_`,
  `ipv_{la}{lb}` (`X1[k, m, n] += dX_mn/dA_k`, `A` the centre of `m`: the
  ip1 form of `S`, `T`, `V` at d1) and `iprv_{la}{lb}` (`V`'s per-nucleus
  operator term, the rinv form). Accepted 0..`IP_ONE_E_L_MAX` = 3 (validated
  through (ff), interpreted); above it is a 2. It ADDS units beside the J
  ladders, as `--hess-one-e-l` does, and is NEVER in the no-flag default
  nor in KERNEL_GEN_CMD. Every name starts `ips_`, `ipt_`, `ipv_` or
  `iprv_`, so none collides with another ladder's.

- the DF metric Hessian ladder, `--hess-metric-l [AUXMAX]`
  (`hessian.kernel_d2metric`): `d2metric_{lP}{lQ}` (`SUM_PQ W_PQ
  d2(P|Q)/dR dR`, `Target.METRIC` at d2) for every `lP <= lQ <= AUXMAX`,
  the aux `l` per shell as `--grad-df-aux-l`'s (#694; 2 when the flag is
  given bare: 6 units). Accepted 0..`HESS_METRIC_L_MAX` = 6 (every class
  through (i|i), interpreted against the host); above it is a 2. The
  builder picks its own form (the low-stack one from
  `kernel_d2metric.LOWSTACK_MIN_L`). It ADDS units beside the J ladders,
  as `--grad-df-l` does, and is NEVER in the no-flag default nor in
  KERNEL_GEN_CMD. Every name starts `d2metric_` (not `hmetric_`: the HGP
  metric's), so none collides with another ladder's.

- the uncontracted DF metric derivative ladder, `--ip-metric-l [LMAX]`
  (`gradient.kernel_ipmetric`, #693): `ipmetric_{lP}{lQ}` (`M1[k, P, Q] =
  d(P|Q)/dA_k` as a `[3, n_aux, n_aux]` matrix, `Target.METRIC` at d1
  with the `uncontracted` lever) for every `lP <= lQ <= LMAX` (2 when the
  flag is given bare: 6 units). Accepted 0..`IP_METRIC_L_MAX` = 6
  (validated through (i|i), interpreted); above it is a 2. It ADDS units
  beside the J ladders, as `--grad-df-l` does, and is NEVER in the
  no-flag default nor in KERNEL_GEN_CMD. Every name starts `ipmetric_`
  (not `gmetric_`: the contraction's), so none collides with another
  ladder's.

- the three-center DF Hessian ladder, `--hess-eri3-l [LMAX]
  [--hess-eri3-aux-l AUXMAX]` (`hessian.kernel_d2eri3`), split as
  `--grad-df-l` is (#694): LMAX the orbital `l` per shell, AUXMAX the aux
  `l`. `d2eri3_{la}{lb}{lP}` (`SUM_mnP Gam_mnP d2(mn|P)/dR dR` over the
  three centres, `Target.ERI3` at d2) for every `la <= lb <= LMAX`, `lP
  <= AUXMAX` (1 and 2 when the flags are given bare or AUXMAX omitted: 9
  units). Accepted 0..`HESS_ERI3_L_MAX` = 3 and
  0..`HESS_ERI3_AUX_L_MAX` = 6 (every class through (ff|i), interpreted
  against the host); above either it is a 2, and `--hess-eri3-aux-l`
  without `--hess-eri3-l` is a 2. The builder picks its own form (the
  low-stack one from `kernel_d2eri3.LOWSTACK_MIN_L`). It ADDS units
  beside the J ladders, as `--grad-df-l` does, and is NEVER in the
  no-flag default nor in KERNEL_GEN_CMD. Every name starts `d2eri3_`
  (not `heri3_`: the HGP `(mn|P)`'s), so none collides with another
  ladder's.

- the three-center DF third- and fourth-derivative ladders,
  `--d3-eri3-l [LMAX]` and `--d4-eri3-l [LMAX]`, with `--dn-eri3-aux-l
  AUXMAX` for both (`hessian.kernel_dneri3`), split as `--hess-eri3-l` is:
  `d3eri3_{la}{lb}{lP}` / `d4eri3_{la}{lb}{lP}` (`SUM_mnP Gam_mnP
  d^n(mn|P)/dR...dR` over the three centres, `Target.ERI3` at d3 / d4, the
  low-stack form, from `dneri3_span` over spanning windows) for every `la
  <= lb <= LMAX`, `lP <= AUXMAX` (1 and 2 when bare or AUXMAX omitted: 9
  units each). Accepted at d3 0..`DN_ERI3_L_MAX` = 4 and
  0..`DN_ERI3_AUX_L_MAX` = 8 (every class through (gg|8) compiled by nvcc
  and hipcc, FJ#789), at d4 0..`D4_ERI3_L_MAX` = 3 and
  0..`D4_ERI3_AUX_L_MAX` = 6 (through (ff|i)); interpreted against the
  host only at low L, test/test_kernel_dneri3.py. Above either it is a 2
  (the aux limit checked against each order given), and `--dn-eri3-aux-l`
  with neither order is a 2. It ADDS units beside the J
  ladders and is NEVER in the no-flag default nor in KERNEL_GEN_CMD.

- the Coulomb and exchange third-derivative ladders (#809), `--d3-jab-l
  [LMAX]` (`hessian.kernel_d3jab`, `hessian.kernel_d2dq`): for every
  ordered pair class `(la, lb)`, each `l <= LMAX` (1 when bare),
  `d3jab_{la}{lb}` (`Target.JAB` at d3, the whole skeleton `d3 E_J` of
  the bra class) and `d2dq_{la}{lb}` (`Target.DQ` at d2, the ket
  second-derivative densities its bra-ket-ket term reads); and `--d3-k-l
  [LMAX]` (`hessian.kernel_d3kx`): for every K class, each `l <= LMAX` (1
  when bare), `d3kx_{la}{lc}_{lb}{ld}` (`Target.K` at d3). Both rolled,
  their only form. Accepted 0..`D3_JAB_L_MAX` = 2 and 0..`D3_K_L_MAX` = 2
  (interpreted against `hessian.host_d3`, compiled by nvcc and hipcc);
  above it is a 2. The `[p|q]` classes the J chain reads
  (`d3jab_pq3_spec` / `_pq2_spec` / `_pq1_spec`) are `--class`'s, not this
  flag's. They ADD units beside the J ladders and are NEVER in the
  no-flag default nor in KERNEL_GEN_CMD.

- the FULLY SPHERICAL (mn|P) derivative twins, `--eri3-deriv-spherical`
  (a switch, no value): beside every three-center unit the four ladders
  above write -- `geri3_` of `--grad-df-l` (not `gmetric_`), `xeri3_` of
  `--grad-dfx-l`, `d2eri3_` of `--hess-eri3-l`, `d3eri3_` / `d4eri3_` of
  `--d3-eri3-l` / `--d4-eri3-l` -- its twin `ssgeri3_`, `ssxeri3_`,
  `ssd2eri3_`, `ssd3eri3_`, `ssd4eri3_` of the same class: `Gam` (or, for
  `ssxeri3_`, `X`) in real solid harmonics on all three indices, the
  arithmetic in Cartesians (each builder's THE SPHERICAL-GAMMA INPUT / THE
  SPHERICAL OUTPUT). Without any of those ladders it is a 2. Every twin's
  name starts `ss` and then a prefix no other ladder's unit has.

- the HGP one-electron ladder, `--hgp-one-e-l [LMAX]`: for every pair class
  `(la, lb)`, `la <= lb <= LMAX` (1 when the flag is given bare),
  `kernel_hgp.build_hgp_kernel` for `Target.S`, `T`, `V` and `DIPOLE` on
  `Engine.HGP` (`hs_{la}{lb}`, `ht_`, `hv_`, `hmu_`): a VRR per primitive
  pair, the contraction, the HRR on contracted values, one thread per
  contracted shell pair. Accepted 0..`HGP_ONE_E_L_MAX` = 1 ONLY (the builder
  is built and checked for s and p shells; above it is a 2). It ADDS units
  beside the J ladders, as `--one-e-l` does, and is NEVER in the no-flag
  default nor in KERNEL_GEN_CMD. Only `la <= lb`; the `(1, 0)` unit a basis
  also reaches is the same builder's text, built by its driver.

- the HGP moment ladder, `--hgp-mu-l [LMAX]`: for every pair class
  `(la, lb)`, `la <= lb <= LMAX` (2 when the flag is given bare),
  `kernel_hgp.build_hgp_kernel` for `Target.DIPOLE` and `QUADRUPOLE` on
  `Engine.HGP` (`hmu_{la}{lb}`, `hquad_`): `--hgp-one-e-l`'s route with the
  operator moved onto the ket, `MU[3 | 6, n_ao, n_ao]`, the origin `C` and
  the charge `q` runtime scalars. Accepted 0..`HGP_MU_L_MAX` = 3 ONLY (the
  two moments are built and checked through (ff); above it is a 2). Its
  `hmu_` units through (pp) are `--hgp-one-e-l`'s, byte for byte. It ADDS
  units beside the J ladders and is NEVER in the no-flag default nor in
  KERNEL_GEN_CMD.

- the Rys one-electron ladder, `--rys-one-e-l [LMAX]`: for every pair class
  `(la, lb)`, `la <= lb <= LMAX` (3 when the flag is given bare),
  `kernel_rys.build_rys_kernel` for `Target.S`, `T`, `V` and `DIPOLE` on
  `Engine.RYS` (`rs_{la}{lb}`, `rt_`, `rv_`, `rmu_`): the Rys factorisation per
  primitive pair (the 1D recurrences, and for `V` the Rys rule `fj_rys<N>`
  per nucleus, carried in the unit) into `kernel_hgp`'s contracted boundary
  and HRR, one thread per contracted shell pair -- a drop-in for the
  `hs_` / `ht_` / `hv_` / `hmu_` unit of the same class (the dipole's
  origin `C` and charge `q` runtime scalars, as `hmu_`'s). Accepted
  0..`RYS_ONE_E_L_MAX` = 3 ONLY (the builder is built and checked through
  (ff); above it is a 2). It ADDS units beside the J ladders, as
  `--hgp-one-e-l` does, and is NEVER in the no-flag default nor in
  KERNEL_GEN_CMD. The `cuda` and `hip` backends carry `fj_rys`; there is no
  CLI `gpu` backend.

- the Rys quadrupole ladder, `--rys-quad-l [LMAX]`: for every pair class
  `(la, lb)`, `la <= lb <= LMAX` (2 when the flag is given bare),
  `kernel_rys.build_rys_kernel` for `Target.QUADRUPOLE` on `Engine.RYS`
  (`rquad_{la}{lb}`): the overlap's nodeless 1D tables per primitive pair
  into `kernel_hgp`'s quadrupole boundary and HRR, the operator moved onto
  the ket, `MU[6, n_ao, n_ao]`, the origin `C` and the charge `q` runtime
  scalars -- a drop-in for the `hquad_` unit of the same class. Accepted
  0..`RYS_QUAD_L_MAX` = 3 ONLY (built and checked through (ff); above it is
  a 2). It ADDS units beside the J ladders and is NEVER in the no-flag
  default nor in KERNEL_GEN_CMD.

- the Rys one-electron gradient ladder, `--rys-grad-l [LMAX]`: for every
  pair class `(la, lb)`, `la <= lb <= LMAX` (1 when the flag is given bare),
  `kernel_rys_grad.build_rys_grad_kernel` for `Target.S`, `T` and `V` at
  derivative order 1 on `Engine.RYS` (`rgs_{la}{lb}`, `rgt_`, `rgv_`): the
  Rys factorisation per primitive pair (the nodeless 1D recurrences, and for
  `V` per nucleus the Rys rule `fj_rys<N>` of the raised boundary, carried in
  the unit) into the HGP twins' weighted contracted tables, their HRRs, the
  contraction with `M` into `G` -- a drop-in for the `hgs_` / `hgt_` /
  `ghv_` unit of the same class. Accepted 0..`RYS_GRAD_L_MAX` = 3 ONLY
  (built and checked through (ff), interpreted; above it is a 2). It ADDS
  units beside the J ladders and is NEVER in the no-flag default nor in
  KERNEL_GEN_CMD.
- the octopole ladder, `--oct-l [LMAX]`: for every pair class `(la, lb)`,
  `la <= lb <= LMAX` (2 when the flag is given bare), the raw third moments
  `<a| q (r - C)_d (r - C)_e (r - C)_f |b>` into `MU[10, n_ao, n_ao]`
  (`cartesians(3)` order) on all three engines, class-major:
  `kernel_mu.build_oct_kernel` (`oct_{la}{lb}`, MMD, the dipole's kernel at
  `e = 3`), `kernel_hgp.build_hgp_kernel` for `Target.OCTOPOLE`
  (`hoct_{la}{lb}`, the operator moved onto the ket three times) and
  `kernel_rys.build_rys_kernel` for it (`roct_{la}{lb}`, a drop-in for
  `hoct_`). The origin `C` and the charge `q` are runtime scalars. Accepted
  0..`OCT_L_MAX` = 3 ONLY (above it is a 2). It ADDS units beside the J
  ladders and is NEVER in the no-flag default nor in KERNEL_GEN_CMD.

- the HGP one-electron gradient ladder, `--hgp-grad-l [LMAX]`: for every
  pair class `(la, lb)`, `la <= lb <= LMAX` (1 when the flag is given bare),
  `kernel_hgt.build_hgt_kernel`, `Target.T` at derivative order 1 on
  `Engine.HGP` (`hgt_{la}{lb}`): `kernel_hgp`'s VRR per primitive pair into
  six contracted tables weighted `(2 alpha)^p beta^n`, their HRRs, the
  contraction with `M` into `G`, one thread per contracted shell pair; and
  `kernel_hgs.build_hgs_kernel`, `Target.S` at d1 on `Engine.HGP`
  (`hgs_{la}{lb}`), the same route over three tables (unweighted, `2 alpha`,
  `2 beta`); and `kernel_ghv.build_ghv_kernel`, `Target.V` there too
  (`ghv_{la}{lb}`): per nucleus the point-charge VRR into the same three
  tables, their HRRs, the Hellmann-Feynman row by translational invariance;
  and `kernel_hgmu.build_hgmu_kernel`, `Target.DIPOLE` there too
  (`hgmu_{la}{lb}`): `hmu_`'s operator moved onto the ket over `hgs_`'s
  three tables, both centres, about a runtime origin; and
  `kernel_hgquad.build_hgquad_kernel`, `Target.QUADRUPOLE` there too
  (`hgquad_{la}{lb}`): `hquad_`'s operator over the same tables,
  `G[6, n_atom, 3]`.
  Accepted 0..`HGP_GRAD_L_MAX` = 3 ONLY (the builders are checked through
  (ff), interpreted; above it is a 2). It ADDS units beside the J ladders, as
  `--grad-l` does, and is NEVER in the no-flag default nor in
  KERNEL_GEN_CMD.

- the HGP moment-Hessian ladder, `--hgp-hess-mu-l [LMAX]`
  (`hessian.kernel_hd2mu`): for every pair class `(la, lb)`,
  `la <= lb <= LMAX` (2 when the flag is given bare), the dipole's and the
  quadrupole's d2 kernels on `Engine.HGP`, `hd2mu_` and `hd2quad_{la}{lb}`
  (`SUM_mn M_mn d2MU^c_mn/dR dR` per component about a fixed origin,
  `hgquad_`'s route over six contracted tables). Accepted
  0..`HGP_HESS_MU_L_MAX` = 3 (checked through (ff), interpreted, against
  the host and `d2mu_`); above it is a 2. It ADDS units beside the J
  ladders, as `--hess-mu-l` does, and is NEVER in the no-flag default nor
  in KERNEL_GEN_CMD. Every name starts `hd2mu_` or `hd2quad_`, so none
  collides with another ladder's.
- the HGP one-electron Hessian ladder, `--hgp-hess-l [LMAX]`: for every
  pair class `(la, lb)`, `la <= lb <= LMAX` (1 when the flag is given bare),
  `kernel_hgd2.build_hgd2_kernel` for `Target.S`, `T` and `V` at
  derivative order 2 on `Engine.HGP` (`hgd2s_`, `hgd2t_`, `hgd2v_{la}{lb}`,
  class-major): the HGP gradient ladder's route with the derivative rule
  applied twice, one contracted table per weight `(2 alpha)^p (2 beta)^q
  beta^n`, `S`'s and `T`'s `B` blocks and `V`'s nucleus blocks by
  translational invariance, into `H[n_atom, 3, n_atom, 3]`. Accepted
  0..`HGP_HESS_L_MAX` = 3 ONLY (checked through (ff), interpreted; above it
  is a 2). It ADDS units beside the J ladders and is NEVER in the no-flag
  default nor in KERNEL_GEN_CMD. No name collides with MMD's `d2s_`.

With NEITHER `--L` nor `--pair-l` both J ladders are written -- `[p|q]`
L = 0..16 and the pair classes (ss) through (ff), 17 + 20 units: the J chain
is what the bare command writes, and `data/measured/kernels.json` pins those
37 units' `source_sha256`. `--L` alone writes only `[p|q]` (so `--L 1`
writes exactly `pq_L1_p1_q0.<ext>`), `--pair-l` alone only the pair ladder,
the two together both. `--one-e-l` ADDS the one-electron ladder to whichever
J ladders those two select (so `--one-e-l 2` alone writes the 37 J units
plus 18): it is a second family beside the J chain, not a replacement for
it, and the kernel tier asks for it explicitly (devtools/config.sh's
KERNEL_GEN_CMD). Its units are named `s_`, `t_`, `v_` plus two digits, so
none collides with `pq_`, `dq_` or `jab_`.

WHY ONLY `la <= lb` ON THE ONE-ELECTRON LADDER. It is the pair ladder's set
of classes, as #242 pins it. A real basis's one-electron launch
(`launch.one_electron_launch`) keys a class by the shell pair `i <= j` in
BASIS order, so a basis whose p or d shells precede its s shells (H2O: O's
p before H's s) also reaches `(1, 0)`, `(2, 0)`, `(2, 1)`; a driver builds
those from `build_*_kernel((la, lb))` itself (test/one_electron_driver.py),
the same text this module would write for them.

THE FOCK PATH, `--fock-class LA LB LC LD` / `--fock-l LMAX` (#287): the
fused Fock kernel of `[Fock]` §3.2, `kernel_f.build_f_kernel` (`Target.F`,
engine #2, milestone 12), one unit per class, `f_{la}{lb}{lc}{ld}`.
`--fock-l LMAX` (0..`FOCK_L_MAX` = 2) writes every class of milestone 12's
ladder (`FOCK_CLASSES`, the 21 canonical classes, each shell `l <= 2`)
whose shells are all `l <= LMAX` -- 1, 6 or 21 units, in ladder order;
`--fock-class` (repeatable) names classes one by one, and each must be ON
the ladder: AO order, canonical `la <= lb`, `lc <= ld`, bra pair `<=` ket
pair (the only classes `launch_f` launches), so `(10|00)` is a 2 and not a
silent re-ordering. The two flags together write the union, in ladder
order. It is a SEPARATE path, like the selector: never combined with `--L`,
`--pair-l`, `--one-e-l`, `--class` or `--shell-ls`, and NEVER in the no-flag
default -- `data/measured/kernels.json` pins the 37 J-chain units'
`source_sha256` (m11's lesson), and KERNEL_GEN_CMD does not ask for it.
Every F unit is named `f_` plus four digits, so none collides with `pq_`,
`dq_`, `jab_`, `s_`, `t_` or `v_`.

THE LADDER IS SPELLED HERE (`FOCK_CLASSES`), not imported from `hgp.vrr`,
and test/test_emit_fock.py holds the two equal. This driver names each
engine by its ENTRY POINT only (`kernel` for MMD, `kernel_f` for HGP; #292's
rule, test/test_layering.py): `hgp.vrr` is the HGP engine's private
machinery, behind that entry point.

THE SHARED STAGING FITS, so the kernel is emitted as `kernel_f` builds it.
Its one shared array, `ab_sh`, is ONE per block of literal extent
`MAX_PRIM_PAIRS x REC` = 128 x 8 doubles = 8,192 bytes, independent of
`blockDim` (every thread writes the same values into the same array; it is
not a copy per thread). The compilers report exactly that for all 21
classes: ptxas `8192 bytes smem` on the NVIDIA arch (48 KiB static per
block) and `LDS Size [bytes/block]: 8192` on the AMD one (64 KiB per
workgroup), pinned by test/test_emit_fock.py's compile cases.

THE FUSED F ON RYS, `--rys` with `--fock-l` / `--fock-class`: the same
classes on the Rys engine instead of HGP, `kernel_frys.build_frys_kernel`
(`Target.F` on `Engine.RYS`), one unit per class, `fr_{la}{lb}{lc}{ld}` --
`kernel_f`'s staging, screen, HRR and digestion with the Rys rule
(`fj_rys<N>`, carried in the unit) and its 2D VRR in the primitive nest. A
drop-in for the `f_` unit of the same class (same parameters and launch).
`--rys` alone, or with an F lever flag (the `f.rys` slot admits none), is
a 2. The `cuda` and `hip` backends carry `fj_rys`; there is no CLI `gpu`
backend.

THE HGP SPLIT J / K PATH, `--hgp-j-l LMAX` / `--hgp-k-l LMAX` /
`--hgp-class L0 L1 L2 L3` [`--ordered`] (#407, milestone 14): the split
Coulomb and exchange kernels on the HGP recurrence, `kernel_hj.build_hj_kernel`
(`Target.J` on `Engine.HGP`, #404) and `kernel_hk.build_hk_kernel`
(`Target.K` on `Engine.HGP`, #405), one unit per class, named by the
builders: `hj_{rep}` / `hk_{rep}` canonical, `hj_o_{class}` / `hk_o_{class}`
ordered (`_`-separated once any `l` is above 9).

- `--hgp-j-l LMAX` writes the J units of every class whose shells are each
  `l <= LMAX` (so LMAX = 1 is through (pp|pp) at L = 4, LMAX = 2 through
  (dd|dd) at L = 8); `--hgp-k-l LMAX` the same for K. Any LMAX >= 0 is
  accepted, with no ladder cap: the generator emits whatever is asked, and
  correctness is tested at L <= 4 only (milestone 14). A negative one is a 2.
- `--hgp-class L0 L1 L2 L3` (repeatable) names a class by its ERI positions
  `(x0 x1 | x2 x3)`, the tuple both builders take, and writes BOTH its J and
  its K unit: J reads it as `(la lb | lc ld)`, K as its Hermite pairing
  `(la lc | lb ld)` (#196) -- the same recurrence, two deposits. Any four
  `l >= 0`. Given with `--hgp-j-l` / `--hgp-k-l`, each target writes the
  union, deduplicated by unit.
- THE CLASS MODE. Bare, the CANONICAL mode (the literal): every class is
  mapped to its orbit's representative (`built_class`, the builders' entry
  point onto `hgp.orbits`), and one unit is written per representative,
  built from the representative's own key, so a ladder of 16 ordered
  classes at LMAX = 1 is 6 canonical units. `--ordered` writes the
  ORDERED-class units INSTEAD: one per ordered class, its own recurrence,
  the identity deposit. Units are written J then K, each sorted by the
  class built.

THE `ordered` FLAG IS A PLAIN `--ordered`, NOT A LEVER-LADDER FLAG (#407's
decision). `levers.VOCABULARY["ordered"]` is legal on the engine slots
`j.hgp` / `k.hgp` only, and `lever_ladder.FAMILIES` (j, k, f) holds no
engine slot, so the registry gives it no flag; giving it one would mean an
HGP family there and units named `<literal>_lv_ordered`, while the builders
already name the ordered units `hj_o_` / `hk_o_` (the class mode changes
which classes exist, not one class's body). So the flag is the path's own,
it selects the mode for every unit the command writes, and it is a 2
without an HGP selector.

THE SPLIT J AND K ON RYS, `--rys` with `--hgp-j-l` / `--hgp-k-l` /
`--hgp-class`: the units on the Rys engine instead of HGP,
`kernel_rj.build_rj_kernel` (`Target.J` on `Engine.RYS`, `rj_{rep}` /
`rj_o_{class}`) and `kernel_rk.build_rk_kernel` (`Target.K` on
`Engine.RYS`, `rk_{rep}` / `rk_o_{class}`) -- `kernel_hj`'s / `kernel_hk`'s
staging, screen, HRR and deposit with the Rys rule (`fj_rys<N>`, carried in
the unit) and its 2D VRR in the primitive nest, each a drop-in for the
`hj_` / `hk_` unit of the same class and mode. `--hgp-class` writes both
targets' units, as without `--rys`. The rule stops at N = 5, so
`--hgp-j-l` / `--hgp-k-l` above 2 and a class with `l0 + l1 + l2 + l3 > 8`
are a 2.

It is a SEPARATE path, like the F path: never combined with `--L`,
`--pair-l`, `--one-e-l`, `--schwarz-l`, `--sx-l`, `--metric-l`, `--eri3-l`,
`--hgp-metric-l`, `--hgp-eri3-l`, `--hgp-grad-eri3-l`,
`--hgp-grad-metric-l`, `--hgp-hess-eri3-l`, `--hgp-hess-metric-l`,
`--rys-eri3-l`, `--rys-grad-metric-l`, `--rys-grad-eri3-l`,
`--mu-l`, `--class`, `--shell-ls`, `--fock-l`, `--fock-class`, a lever flag,
`--n-batches` or `--admitted-only` (each a 2), NEVER in the no-flag default
and not in KERNEL_GEN_CMD. This driver names the HGP J / K kernels by their
entry points (`kernel_hj`, `kernel_hk`), never `hgp.orbits` behind them
(test/test_layering.py). Every unit's name starts `hj_` or `hk_`, so none
collides with another ladder's.

THE LEVER LADDERS (#339) are a REGISTRY, not CLI code: one flag per
`(kernel-body lever, family)`, read from `levers.VOCABULARY` through
`lever_ladder.flags()` each time the parser is built, so a lever issue adds
its vocabulary entry and gets its flags without editing this file:

    --klever-<name>-pq L [L ...]   the [p|q] ladder with the lever (Target.J)
    --klever-<name>-k L [L ...]    the K ladder with the lever (Target.K)
    --klever-<name>-fock-l LMAX    the F path's classes with the lever

A lever gets a family's flag exactly when that family's target is in its
legality table's `legal` set (`lever_ladder.FAMILIES`). The `-pq` and `-k`
flags ADD units beside whichever J ladders the rest of the command selects,
as `--one-e-l` does; the `-fock-l` flag belongs to the F path, beside
`--fock-l` / `--fock-class`, and alone writes only the lever units. Every
lever unit is named `<literal name>_lv_<lever>` (`lever_ladder.unit_name`),
so it never overwrites its literal twin, and none is in the no-flag
default. Today the vocabulary holds `fused` (#344, J only), so the one
lever flag is `--klever-fused-pq`.

The two vendors' texts differ only in the backend hooks
(test/test_emit_hip.py), and HIP's shuffle needs a 64-bit mask that the CUDA
text does not carry, so each backend writes its own spelling; nothing here
compiles anything.

DEFAULTS FROM THE KERNEL TIER. `devtools/kernel-tier.sh` exports, for the
command it runs, `KERNEL_TIER_BACKEND` (cuda | hip), `KERNEL_TIER_ARCH` (the
arch the compiler is driven at, a `device.Arch` name) and `KERNEL_TIER_OUT`
(where it will look for sources). Each flag defaults to its variable, so the
config line needs no arguments; a flag given on the command line wins. An arch
this project does not declare (`felizjueves.performance.device.ARCHS`) is an
error, not a pass-through.

THE `[p|q]` CLASSES are L = 0..16 by default: every class the plan layer
schedules at n_batches = 1 under the default split ([JEngine] Tables 1-3 run
L <= 16). That default is KERNEL_GEN_CMD's contract, and neither the pair
ladder nor the selector touches it: `data/measured/kernels.json` pins each
row's `source_sha256` to the text this path writes (test/test_emit_cli.py
asserts it).

THE PAIR CLASSES are through f by default (`DEFAULT_PAIR_L = 3`): the
tracked bases reach f, and nothing checks above it. `--pair-l` accepts
0..`PAIR_L_MAX` = 8 -- the pair class whose (bb) side has L = 16, the
`[p|q]` ladder's top; outside that range it is a 2. Every pair kernel name
starts `dq_` or `jab_`, so no unit collides with the `[p|q]` naming that
test_kernel_device.py and the measured driver find their units by.

THE CLASS SELECTOR (#89): a SEPARATE path, for the classes a real basis
reaches rather than the balanced ladder `pq_spec(L)` produces.

    ... -m felizjueves.emit --backend cuda --out DIR --class 1 0 1 1 [--class ...]
    ... -m felizjueves.emit --backend hip --out DIR --shell-ls 0 0 1 0 0 \\
            --n-batches 1 3 --admitted-only

`--class LA LB LC LD` names a class `(la, lb | lc, ld)` by its REAL shell
angular momenta -- the `Spec` `eri.j_coulomb.drive.class_spec` builds, so `lp = la +
lb`,
`lq = lc + ld`, and `(p,p|s,s)` is not `(s,s|p,p)`. `--shell-ls` derives the
set from a basis's shell angular momenta, in basis order, as `eri.j_coulomb.j`'s unique
sweep reaches it (`classes_reached`). For every class and every `--n-batches`
(default 1) the cell's kernels are written to `<out>/<cell_dir>/` with an
`order` file naming them in the CHAIN's launch order (#156):

    dq_{lc}_{ld}       the ket pair class's pre-contraction (D_q, Dmax)
    <batch kernels>    `build_pq_kernels`, one per batch, atomized when
                       split, in `Plan.dags` order, into ONE zeroed J_p
    jab_{la}{lb}       the bra pair class's transform and scatter into J

Each cell is self-contained: every name in its `order` is a file in the
cell's own directory, so a pair kernel two cells share is written in both.
The order is ONE class's dependency order; a whole-molecule driver launches
each `DQ` once per ket pair class, every class's `[p|q]` batches, then each
`JAB` once per bra pair class (j_engine.md, "The J chain as device code").
A batch count the plan refuses is an error unless `--admitted-only`, which
skips it and says so; a class with NO admitted count is still an error.
The ladders (`--L`, `--pair-l`) and the selector are separate paths and are
not combined.

Exit status: 0 written, 2 could not run (bad arguments) -- the tier's rule.
"""

from __future__ import annotations

import argparse
import itertools
import os
import sys
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path

from felizjueves.emit import cuda, hip
from felizjueves.eri.density_fit.kernel_eri3 import build_eri3_kernel, eri3_spec
from felizjueves.eri.density_fit.kernel_hgp import (
    HGP_DF_L_MAX,
    build_heri3_kernel,
    build_hmetric_kernel,
    heri3_spec,
    hmetric_spec,
)
from felizjueves.eri.density_fit.kernel_metric import (
    build_metric_kernel,
    metric_spec,
)
from felizjueves.eri.density_fit.kernel_reri3 import (
    RYS_ERI3_L_MAX,
    build_reri3_kernel,
    reri3_spec,
)
from felizjueves.eri.density_fit.kernel_rmetric import (
    RYS_METRIC_L_MAX,
    build_rmetric_kernel,
    rmetric_spec,
)
from felizjueves.eri.fock.kernel_f import build_f_kernel, f_class_spec
from felizjueves.eri.fock.kernel_frys import build_frys_kernel
from felizjueves.eri.full_eri.kernel_dense import LAYOUTS as DENSE_LAYOUTS
from felizjueves.eri.full_eri.kernel_dense import build_dense_kernel
from felizjueves.eri.full_eri.kernel_eri import build_eri_kernel
from felizjueves.eri.full_eri.kernel_gemv import build_gemv_kernel
from felizjueves.eri.full_eri.kernel_kperm import build_kperm_kernel
from felizjueves.eri.hjk.kernel_hj import build_hj_kernel, hj_class_spec, hj_name
from felizjueves.eri.hjk.kernel_hj import built_class as hj_built_class
from felizjueves.eri.hjk.kernel_hk import build_hk_kernel, hk_class_spec, hk_name
from felizjueves.eri.hjk.kernel_hk import built_class as hk_built_class
from felizjueves.eri.hjk.kernel_rj import build_rj_kernel
from felizjueves.eri.hjk.kernel_rk import build_rk_kernel
from felizjueves.eri.j_coulomb.kernel_dq import build_dq_kernel
from felizjueves.eri.j_coulomb.kernel_jab import build_jab_kernel
from felizjueves.eri.k_exchange.kernel_k import build_k_kernels
from felizjueves.eri.kernel_schwarz import build_schwarz_kernel
from felizjueves.gradient import kernel_grys as GRYS
from felizjueves.gradient.kernel_g1e import GRADIENT_1E, build_g1e_kernel
from felizjueves.gradient.kernel_geri3 import build_geri3_kernel
from felizjueves.gradient.kernel_gf import build_gf_kernel
from felizjueves.gradient.kernel_ggather import J_REFUSED as GJB_REFUSED
from felizjueves.gradient.kernel_ggather import REFUSED as GATHER_REFUSED
from felizjueves.gradient.kernel_ggather import build_gather_kernel
from felizjueves.gradient.kernel_ghk import build_ghk_kernel
from felizjueves.gradient.kernel_ghv import build_ghv_kernel
from felizjueves.gradient.kernel_gjab import PQ_SPLIT, build_gjab_kernel
from felizjueves.gradient.kernel_gk import SPH_REFUSED, build_gk_kernel
from felizjueves.gradient.kernel_gmetric import build_gmetric_kernel
from felizjueves.gradient.kernel_gmu import GRADIENT_MOMENTS, build_gmu_kernel
from felizjueves.gradient.kernel_hgeri3 import build_hgeri3_kernel
from felizjueves.gradient.kernel_hgmetric import build_hgmetric_kernel
from felizjueves.gradient.kernel_hgmu import build_hgmu_kernel
from felizjueves.gradient.kernel_hgquad import build_hgquad_kernel
from felizjueves.gradient.kernel_hgs import build_hgs_kernel
from felizjueves.gradient.kernel_hgt import build_hgt_kernel
from felizjueves.gradient.kernel_hsoeri3 import build_hsoeri3_kernel
from felizjueves.gradient.kernel_hsoj import build_hsoj_kernel
from felizjueves.gradient.kernel_hsok import build_hsok_kernel
from felizjueves.gradient.kernel_ipmetric import build_ipmetric_kernel
from felizjueves.gradient.kernel_rgeri3 import (
    RYS_GRAD_ERI3_L_MAX,
    build_rgeri3_kernel,
)
from felizjueves.gradient.kernel_rgmetric import (
    RYS_GRAD_METRIC_L_MAX,
    build_rgmetric_kernel,
)
from felizjueves.gradient.kernel_rsoeri3 import build_rsoeri3_kernel
from felizjueves.gradient.kernel_rsoj import build_rsoj_kernel
from felizjueves.gradient.kernel_rsok import build_rsok_kernel
from felizjueves.gradient.kernel_rys_grad import TARGETS as RYS_GRAD_TARGETS
from felizjueves.gradient.kernel_rys_grad import build_rys_grad_kernel
from felizjueves.gradient.kernel_soeri3 import build_soeri3_kernel
from felizjueves.gradient.kernel_soj import build_soj_kernel
from felizjueves.gradient.kernel_sok import build_sok_kernel
from felizjueves.gradient.kernel_xeri3 import build_xeri3_kernel
from felizjueves.hessian.kernel_d2dq import build_d2dq_kernel
from felizjueves.hessian.kernel_d2eri3 import build_d2eri3_kernel
from felizjueves.hessian.kernel_d2metric import build_d2metric_kernel
from felizjueves.hessian.kernel_d2mu import HESSIAN_MOMENTS, build_d2mu_kernel
from felizjueves.hessian.kernel_d3jab import build_d3jab_kernel
from felizjueves.hessian.kernel_d3kx import build_d3kx_kernel
from felizjueves.hessian.kernel_dneri3 import build_dneri3_kernel
from felizjueves.hessian.kernel_h1e import HESSIAN_1E, build_h1e_kernel
from felizjueves.hessian.kernel_hd2mu import build_hd2mu_kernel
from felizjueves.hessian.kernel_hdq import build_hdq_kernel
from felizjueves.hessian.kernel_hgd2 import TARGETS as HGD2_TARGETS
from felizjueves.hessian.kernel_hgd2 import build_hgd2_kernel
from felizjueves.hessian.kernel_hgd2eri3 import build_hgd2eri3_kernel
from felizjueves.hessian.kernel_hgd2metric import build_hgd2metric_kernel
from felizjueves.hessian.kernel_hgp2 import (
    HGP2_TARGETS,
    build_d2_kernel,
    d2_spec,
)
from felizjueves.hessian.kernel_hjab import build_hjab_kernel
from felizjueves.hessian.kernel_hkx import SPH_REFUSED as HKX_SPH_REFUSED
from felizjueves.hessian.kernel_hkx import build_hkx_kernel
from felizjueves.hessian.kernel_ip1e import IP1E, build_ip1e_kernel
from felizjueves.hessian.kernel_jx import build_jx_kernel
from felizjueves.hessian.kernel_kx import build_kx_kernel
from felizjueves.ir import Kernel
from felizjueves.ir.lever_ladder import FOCK, LADDER, LadderFlag, flags, unit_name
from felizjueves.mmd.kernel import (
    build_pq_kernel,
    build_pq_kernels,
    build_pq_split,
    k_spec,
    pq_name,
    pq_spec,
)
from felizjueves.one_electron.kernel_hgp import MOMENT_L_MAX as HGP_MU_L_MAX
from felizjueves.one_electron.kernel_hgp import build_hgp_kernel
from felizjueves.one_electron.kernel_mu import (
    build_mu_kernel,
    build_oct_kernel,
    build_quad_kernel,
)
from felizjueves.one_electron.kernel_rys import TARGETS as RYS_ONE_E_TARGETS
from felizjueves.one_electron.kernel_rys import build_rys_kernel
from felizjueves.one_electron.kernel_s import build_s_kernel, s_name
from felizjueves.one_electron.kernel_sx import build_sx_kernel
from felizjueves.one_electron.kernel_t import build_t_kernel, t_name
from felizjueves.one_electron.kernel_v import build_v_kernel, v_name
from felizjueves.performance.device import Arch, Vendor, by_name, from_env
from felizjueves.spec import F12_OPERATORS, Engine, Operator, Spec, Target

BACKENDS = {
    "cuda": (Vendor.NVIDIA, cuda.emit, "cu"),
    "hip": (Vendor.AMD, hip.emit, "hip"),
}
DEFAULT_LS = tuple(range(0, 17))
DEFAULT_PAIR_L = 3  # (ss) through (ff): 10 pair classes, 20 units
PAIR_L_MAX = 8  # (bb) at L = 16, the [p|q] ladder's top
DEFAULT_ONE_E_L = 3  # `--one-e-l` given bare: (ss) through (ff), 30 units
ONE_E_L_MAX = PAIR_L_MAX  # the range the pair ladder accepts
DEFAULT_SCHWARZ_L = 2  # `--schwarz-l` given bare: (ss) through (dd), 6 units
SCHWARZ_L_MAX = 4  # (gg|gg) at L = 16, the [p|q] ladder's top
DEFAULT_ERI_L = 1  # `--eri-l` given bare: s and p, 6 classes + permute + GEMV
ERI_L_MAX = 4  # (gg|gg) at L = 16, the [p|q] ladder's top, low-stack from d
DENSE_ERI_L_MAX = 3  # the dense ladder stays at (ff|ff): g is the packed one's
DEFAULT_DENSE_ERI_L = 1  # `--dense-eri-l` given bare: s and p, 16 x 2 units
DEFAULT_SX_L = 2  # `--sx-l` given bare: every ordered class through d, 9 units
DEFAULT_METRIC_L = 4  # `--metric-l` given bare: lP <= lQ, lP + lQ <= 4, 9 units
DEFAULT_ERI3_L = 4  # `--eri3-l` given bare: la <= lb, la + lb + lP <= 4, 22 units
DEFAULT_HGP_DF_L = HGP_DF_L_MAX  # `--hgp-metric-l` / `--hgp-eri3-l` bare: p
DEFAULT_RYS_METRIC_L = 4  # `--rys-metric-l` bare: (s|s) through (d|d), 9
DEFAULT_RYS_GRAD_METRIC_L = 4  # `--rys-grad-metric-l` bare: 9 units
DEFAULT_RYS_GRAD_ERI3_L = 2  # `--rys-grad-eri3-l` bare: L <= 2, 7 units
DEFAULT_MU_L = 2  # `--mu-l` given bare: (ss) through (dd), 6 units
MU_L_MAX = 3  # #627: the dipole is validated through (ff) only
DEFAULT_QUAD_L = 2  # `--quad-l` given bare: (ss) through (dd), 6 units
QUAD_L_MAX = 2  # the quadrupole is validated through (dd) only
DEFAULT_OCT_L = 2  # `--oct-l` given bare: (ss) through (dd), 18 units
OCT_L_MAX = 3  # the octopole: built and checked through (ff), all 3 engines
DEFAULT_GRAD_L = 2  # `--grad-l` given bare: (ss) through (dd), 24 units
GRAD_L_MAX = 3  # the gradient kernels are validated through (ff) interpreted
DEFAULT_GRAD_J_SPH_L = 2  # `--grad-j-sph-l` given bare: (ss) through (dd)
GRAD_J_SPH_L_MAX = 4  # ssgjab_ / dq_*_sph through (gg) (#795)
DEFAULT_GRAD_MU_L = 2  # `--grad-mu-l` given bare: (ss) through (dd), 12 units
GRAD_MU_L_MAX = 3  # gmu_ / gquad_ are validated through (ff) interpreted
DEFAULT_GRAD_K_L = 1  # `--grad-k-l` given bare: every s / p K class, 16 units
GRAD_K_L_MAX = 3  # kernel_gk is validated through (ff|ff) (#618)
DEFAULT_GRAD_K_SPH_L = 2  # `--grad-k-sph-l` given bare: (ss|ss) to (dd|dd)
GRAD_K_SPH_L_MAX = 4  # ssgk_ through (gg|gg) (#797)
DEFAULT_GRAD_GATHER_L = 2  # `--grad-gather-l` given bare: through (dd|dd)
GRAD_GATHER_L_MAX = 4  # gsxeri_ through (gg|gg) (#798)
DEFAULT_GRAD_HK_L = 1  # `--grad-hk-l` given bare: every s / p K class, 16 units
GRAD_HK_L_MAX = 2  # kernel_ghk is validated through (dd|dd), interpreted
DEFAULT_GRAD_F_L = 1  # `--grad-f-l` given bare: the F classes through (pp|pp), 6 units
GRAD_F_L_MAX = 2  # kernel_gf is validated through (dd|dd) interpreted
DEFAULT_GRAD_RYS_L = 1  # `--grad-rys-l` bare: grj_ / grk_ / grf_ through p, 38 units
GRAD_RYS_L_MAX = 2  # the Rys rule's five nodes: L + 1 <= 9, (dd|dd)
DEFAULT_GRAD_DF_L = 1  # `--grad-df-l` given bare: orbital l <= 1
DEFAULT_GRAD_DF_AUX_L = 2  # `--grad-df-aux-l` bare or omitted: aux l <= 2
GRAD_DF_L_MAX = 3  # orbital l: the DF gradients are validated through f
GRAD_DF_AUX_L_MAX = 6  # aux l: validated through i (#613)
DEFAULT_HESS_L = 1  # `--hess-l` given bare: (ss) (sp) (pp), 6 units
HESS_L_MAX = 3  # hjab / hdq validated through (ff), rolled from floors (#690)
DEFAULT_JX_L = 2  # `--jx-l` given bare: every ordered class through (dd), 9 units
JX_L_MAX = 3  # kernel_jx is validated through (ff) interpreted
DEFAULT_SOJ_L = 1  # `--soj-l` given bare: every ordered s / p class, 4 units
SOJ_L_MAX = 2  # kernel_soj is validated through (dd) interpreted (#819)
DEFAULT_HSOJ_L = 1  # `--hsoj-l` given bare: every ordered s / p class, 16 units
HSOJ_L_MAX = 2  # kernel_hsoj is validated through (dd|dd) interpreted (#822)
DEFAULT_RSOJ_L = 1  # `--rsoj-l` given bare: every ordered s / p class, 16 units
RSOJ_L_MAX = 2  # kernel_rsoj is validated through (dd|dd) interpreted (#825)
DEFAULT_HESS_K_L = 1  # `--hess-k-l` given bare: every s / p K class, 16 units
HESS_K_L_MAX = 3  # kernel_hkx through (ff|ff), on both cards (#691)
DEFAULT_HESS_K_SPH_L = 2  # `--hess-k-sph-l` given bare: (ss|ss) to (dd|dd)
HESS_K_SPH_L_MAX = 4  # sshkx_ through (gg|gg) (#802)
DEFAULT_HESS_KX_L = 1  # `--hess-kx-l` bare: every s / p K class, 32 units
HESS_KX_L_MAX = 3  # kernel_kx is validated through (ff|ff) interpreted
DEFAULT_SOK_L = 1  # `--sok-l` bare: every s / p K class, 16 units
SOK_L_MAX = 2  # kernel_sok is validated through (dd|dd) interpreted
DEFAULT_RSOK_L = 1  # `--rsok-l` bare: every s / p K class, 16 units
RSOK_L_MAX = 2  # kernel_rsok is validated through (dd|dd) interpreted (#826)
DEFAULT_HSOK_L = 1  # `--hsok-l` bare: every s / p K class, 16 units
HSOK_L_MAX = 2  # kernel_hsok is validated through (dd|dd) interpreted (#823)
DEFAULT_HESS_ONE_E_L = 2  # `--hess-one-e-l` bare: (ss) through (dd), 18 units
HESS_ONE_E_L_MAX = 3  # kernel_h1e is validated through (ff) interpreted
DEFAULT_HESS_MU_L = 2  # `--hess-mu-l` bare: (ss) through (dd), 12 units
HESS_MU_L_MAX = 3  # kernel_d2mu is validated through (ff) interpreted
DEFAULT_HESS_HGP_L = 1  # `--hess-hgp-l` bare: the F classes through (pp|pp), 18 units
HESS_HGP_L_MAX = 2  # kernel_hgp2 is validated through (dd|dd) interpreted
DEFAULT_IP_ONE_E_L = 2  # `--ip-one-e-l` bare: (ss) through (dd), 24 units
IP_ONE_E_L_MAX = 3  # kernel_ip1e is validated through (ff) interpreted
DEFAULT_HESS_METRIC_L = 2  # `--hess-metric-l` bare: aux l <= 2, 6 units
HESS_METRIC_L_MAX = 6  # aux l: kernel_d2metric is validated through i (#694)
DEFAULT_IP_METRIC_L = 2  # `--ip-metric-l` bare: lP <= lQ <= 2, 6 units
IP_METRIC_L_MAX = 6  # kernel_ipmetric is validated through (i|i) (#693)
DEFAULT_HESS_ERI3_L = 1  # `--hess-eri3-l` given bare: orbital l <= 1
DEFAULT_HESS_ERI3_AUX_L = 2  # `--hess-eri3-aux-l` bare or omitted: aux l <= 2
HESS_ERI3_L_MAX = 3  # orbital l: kernel_d2eri3 is validated through f (#694)
HESS_ERI3_AUX_L_MAX = 6  # aux l: validated through i (#694)
DEFAULT_D3_JAB_L = 1  # `--d3-jab-l` bare: every s / p bra and ket class
D3_JAB_L_MAX = 2  # kernel_d3jab / kernel_d2dq through (dd) (#809)
DEFAULT_D3_K_L = 1  # `--d3-k-l` bare: every s / p K class, 16 units
D3_K_L_MAX = 2  # kernel_d3kx through (dd|dd) (#809)
DEFAULT_DN_ERI3_L = 1  # `--d3-eri3-l` / `--d4-eri3-l` bare: orbital l <= 1
DEFAULT_DN_ERI3_AUX_L = 2  # `--dn-eri3-aux-l` bare or omitted: aux l <= 2
DN_ERI3_L_MAX = 4  # d3 orbital l: kernel_dneri3 is compiled through g (FJ#789)
DN_ERI3_AUX_L_MAX = 8  # d3 aux l: compiled through l = 8 (FJ#789)
D4_ERI3_L_MAX = 3  # d4 orbital l: compiled through f
D4_ERI3_AUX_L_MAX = 6  # d4 aux l: compiled through i
DEFAULT_HGP_ONE_E_L = 1  # `--hgp-one-e-l` given bare: (ss) (sp) (pp), 12 units
HGP_ONE_E_L_MAX = 1  # kernel_hgp.L_MAX: built and checked for s and p only
# `--hgp-one-e-l`'s targets: the quadrupole is `--hgp-mu-l`'s alone
HGP_ONE_E_TARGETS = (Target.S, Target.T, Target.V, Target.DIPOLE)
DEFAULT_HGP_MU_L = 2  # `--hgp-mu-l` given bare: (ss) through (dd), 12 units
# `--hgp-mu-l`'s targets: the octopole is `--oct-l`'s alone
HGP_MU_TARGETS = (Target.DIPOLE, Target.QUADRUPOLE)
DEFAULT_RYS_ONE_E_L = 3  # `--rys-one-e-l` given bare: (ss) through (ff), 40
RYS_ONE_E_L_MAX = 3  # kernel_rys.L_MAX: built and checked through (ff)
DEFAULT_RYS_QUAD_L = 2  # `--rys-quad-l` given bare: (ss) through (dd), 6 units
RYS_QUAD_L_MAX = 3  # kernel_rys.L_MAX: built and checked through (ff)
DEFAULT_RYS_GRAD_L = 1  # `--rys-grad-l` given bare: rgs_ rgt_ rgv_ (ss)-(pp)
RYS_GRAD_L_MAX = 3  # kernel_rys_grad.L_MAX: interpreted through (ff)
# `--hgp-grad-l` given bare: hgt_, hgs_, ghv_, hgmu_, hgquad_ (ss) (sp) (pp)
DEFAULT_HGP_GRAD_L = 1
# kernel_hgt.L_MAX = kernel_hgs.L_MAX = kernel_ghv.L_MAX = kernel_hgmu.L_MAX
# = kernel_hgquad.L_MAX: interpreted through (ff)
HGP_GRAD_L_MAX = 3
DEFAULT_HGP_HESS_MU_L = 2  # `--hgp-hess-mu-l` bare: (ss) through (dd), 12 units
HGP_HESS_MU_L_MAX = 3  # kernel_hd2mu is validated through (ff) interpreted
# `--hgp-hess-l` given bare: hgd2s_, hgd2t_, hgd2v_ (ss) (sp) (pp)
DEFAULT_HGP_HESS_L = 1
HGP_HESS_L_MAX = 3  # kernel_hgd2.L_MAX: interpreted through (ff)
FOCK_L_MAX = 2  # milestone 12's ladder tops out at (dd|dd) (pin 3)
_FOCK_PAIRS = tuple((a, b) for a in range(FOCK_L_MAX + 1)
                    for b in range(a, FOCK_L_MAX + 1))
# the 21 classes: unordered pairs of canonical pairs, bra <= ket (module
# docstring; == hgp.vrr.CLASSES, held by test/test_emit_fock.py)
FOCK_CLASSES: tuple[Am, ...] = tuple(
    bra + ket for i, bra in enumerate(_FOCK_PAIRS) for ket in _FOCK_PAIRS[i:])
Am = tuple[int, int, int, int]


def source_name(L: int, backend: str) -> str:
    """The file `build_pq_kernel(L)` is written to for `backend`."""
    return f"{pq_name(L)}.{BACKENDS[backend][2]}"


def resolve_arch(backend: str, arch: str | None) -> Arch:
    vendor = BACKENDS[backend][0]
    a = by_name(arch) if arch else from_env(vendor)
    if a.vendor is not vendor:
        raise ValueError(f"arch {a.name} is {a.vendor}, not the {backend} backend's")
    return a


def _write(backend: str, arch: Arch, d: Path, k) -> Path:
    _, emit, ext = BACKENDS[backend]
    path = d / f"{k.name}.{ext}"
    path.write_text(emit(k, arch))
    return path


def generate(backend: str, arch: Arch, out: Path, Ls: Sequence[int]) -> list[Path]:
    """Emit one `[p|q]` translation unit per class into `out`; return the paths."""
    out.mkdir(parents=True, exist_ok=True)
    return [_write(backend, arch, out, build_pq_kernel(L)) for L in Ls]


# ---------------------------------------------------------------------------
# The pair ladder (#156)
# ---------------------------------------------------------------------------


def pair_classes(lmax: int) -> list[tuple[int, int]]:
    """Every pair class `(la, lb)`, `la <= lb <= lmax`, `la` outer."""
    if type(lmax) is not int or not 0 <= lmax <= PAIR_L_MAX:
        raise ValueError(f"--pair-l {lmax!r} is outside 0..{PAIR_L_MAX}")
    return [(la, lb) for la in range(lmax + 1) for lb in range(la, lmax + 1)]


def generate_pairs(backend: str, arch: Arch, out: Path, lmax: int) -> list[Path]:
    """Emit the `DQ` and the `JAB` unit of every pair class through `lmax`
    into `out`; return the paths."""
    classes = pair_classes(lmax)
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for c in classes:
        written.append(_write(backend, arch, out, build_dq_kernel(c)))
        written.append(_write(backend, arch, out, build_jab_kernel(c)))
    return written


# ---------------------------------------------------------------------------
# The one-electron ladder (#242)
# ---------------------------------------------------------------------------

ONE_E_BUILDERS = (build_s_kernel, build_t_kernel, build_v_kernel)
# each builder's name, without building it (#419), in ONE_E_BUILDERS' order
ONE_E_NAMES = (s_name, t_name, v_name)


def one_e_classes(lmax: int) -> list[tuple[int, int]]:
    """Every pair class `(la, lb)`, `la <= lb <= lmax`: `pair_classes`'
    set, over `0..ONE_E_L_MAX`."""
    if type(lmax) is not int or not 0 <= lmax <= ONE_E_L_MAX:
        raise ValueError(f"--one-e-l {lmax!r} is outside 0..{ONE_E_L_MAX}")
    return pair_classes(lmax)


def one_e_kernels(lmax: int) -> list:
    """`s_{la}{lb}`, `t_{la}{lb}`, `v_{la}{lb}` for every class through
    `lmax`, class-major."""
    return [build(c) for c in one_e_classes(lmax) for build in ONE_E_BUILDERS]


def generate_one_e(backend: str, arch: Arch, out: Path, lmax: int) -> list[Path]:
    """Emit the `S`, `T` and `V` unit of every pair class through `lmax`
    into `out`; return the paths."""
    kernels = one_e_kernels(lmax)
    out.mkdir(parents=True, exist_ok=True)
    return [_write(backend, arch, out, k) for k in kernels]


# ---------------------------------------------------------------------------
# The Schwarz ladder
# ---------------------------------------------------------------------------


def schwarz_classes(lmax: int) -> list[tuple[int, int]]:
    """Every pair class `(la, lb)`, `la <= lb <= lmax`, over
    `0..SCHWARZ_L_MAX`."""
    if type(lmax) is not int or not 0 <= lmax <= SCHWARZ_L_MAX:
        raise ValueError(f"--schwarz-l {lmax!r} is outside 0..{SCHWARZ_L_MAX}")
    return [(la, lb) for la in range(lmax + 1) for lb in range(la, lmax + 1)]


def generate_schwarz(backend: str, arch: Arch, out: Path,
                     lmax: int) -> list[Path]:
    """Emit the Schwarz unit of every pair class through `lmax` into `out`;
    return the paths."""
    kernels = [build_schwarz_kernel(c) for c in schwarz_classes(lmax)]
    out.mkdir(parents=True, exist_ok=True)
    return [_write(backend, arch, out, k) for k in kernels]


# ---------------------------------------------------------------------------
# The full-ERI ladder
# ---------------------------------------------------------------------------


def eri_classes(lmax: int) -> list[tuple[int, int, int, int]]:
    """Every full-ERI class over the pair classes `la <= lb <= lmax`, bra
    pair class not after the ket's, over `0..ERI_L_MAX`."""
    if type(lmax) is not int or not 0 <= lmax <= ERI_L_MAX:
        raise ValueError(f"--eri-l {lmax!r} is outside 0..{ERI_L_MAX}")
    pcs = [(la, lb) for la in range(lmax + 1) for lb in range(la, lmax + 1)]
    return [(*x, *y) for i, x in enumerate(pcs) for y in pcs[i:]]


def generate_eri(backend: str, arch: Arch, out: Path,
                 lmax: int, spherical: bool = False) -> list[Path]:
    """Emit the full-ERI unit of every class through `lmax`, with
    `spherical` its `seri_` twin too, the exchange permute's and the
    GEMV's, into `out`; return the paths."""
    kernels = [build_eri_kernel(c) for c in eri_classes(lmax)]
    kernels += [build_eri_kernel(c, spherical=True)
                for c in (eri_classes(lmax) if spherical else ())]
    kernels += [build_kperm_kernel(), build_gemv_kernel()]
    out.mkdir(parents=True, exist_ok=True)
    return [_write(backend, arch, out, k) for k in kernels]


# ---------------------------------------------------------------------------
# The cross-basis overlap ladder
# ---------------------------------------------------------------------------


def sx_classes(lmax: int) -> list[tuple[int, int]]:
    """Every ORDERED pair class `(la, lb)`, `la, lb <= lmax`, over
    `0..ONE_E_L_MAX`."""
    if type(lmax) is not int or not 0 <= lmax <= ONE_E_L_MAX:
        raise ValueError(f"--sx-l {lmax!r} is outside 0..{ONE_E_L_MAX}")
    return [(la, lb) for la in range(lmax + 1) for lb in range(lmax + 1)]


def generate_sx(backend: str, arch: Arch, out: Path, lmax: int) -> list[Path]:
    """Emit the cross-basis overlap unit of every ordered class through
    `lmax` into `out`; return the paths."""
    kernels = [build_sx_kernel(c) for c in sx_classes(lmax)]
    out.mkdir(parents=True, exist_ok=True)
    return [_write(backend, arch, out, k) for k in kernels]


# ---------------------------------------------------------------------------
# The DF metric ladder (#415)
# ---------------------------------------------------------------------------


def metric_classes(lmax: int) -> list[tuple[int, int]]:
    """Every aux class `(lP, lQ)`, `lP <= lQ`, `lP + lQ <= lmax`, `lP`
    outer; any `lmax >= 0` (the builder is arbitrary-L)."""
    if type(lmax) is not int or lmax < 0:
        raise ValueError(f"--metric-l {lmax!r} is not a non-negative int")
    return [(lp, lq) for lp in range(lmax // 2 + 1)
            for lq in range(lp, lmax - lp + 1)]


F12_CHOICES = tuple(str(op) for op in F12_OPERATORS)  # `--f12`'s, #815


def generate_metric(backend: str, arch: Arch, out: Path,
                    lmax: int, operators: Sequence[str] = ()) -> list[Path]:
    """Emit the metric unit of every aux class through total `lmax` into
    `out`, and with `operators` (`--f12`, #815) each F12 operator's twin
    of every class (`metric_{lP}{lQ}_{operator}`); return the paths."""
    kernels = [build_metric_kernel(c) for c in metric_classes(lmax)]
    kernels += [build_metric_kernel(metric_spec(*c, Operator(op)))
                for op in operators for c in metric_classes(lmax)]
    out.mkdir(parents=True, exist_ok=True)
    return [_write(backend, arch, out, k) for k in kernels]


# ---------------------------------------------------------------------------
# The three-center ladder (#445)
# ---------------------------------------------------------------------------


def eri3_classes(lmax: int) -> list[tuple[int, int, int]]:
    """Every class `(la, lb, lP)`, `la <= lb`, `la + lb + lP <= lmax`, `la`
    outer, then `lb`, then `lP`; any `lmax >= 0` (the builder is
    arbitrary-L)."""
    if type(lmax) is not int or lmax < 0:
        raise ValueError(f"--eri3-l {lmax!r} is not a non-negative int")
    return [(la, lb, lp) for la in range(lmax // 2 + 1)
            for lb in range(la, lmax - la + 1)
            for lp in range(lmax - la - lb + 1)]


def dense_eri_classes(lmax: int) -> list[tuple[int, int, int, int]]:
    """Every ORDERED quartet class, each `l` in `0..lmax`, `lmax` in
    `0..DENSE_ERI_L_MAX`."""
    if type(lmax) is not int or not 0 <= lmax <= DENSE_ERI_L_MAX:
        raise ValueError(f"--dense-eri-l {lmax!r} is outside "
                         f"0..{DENSE_ERI_L_MAX}")
    return list(itertools.product(range(lmax + 1), repeat=4))


def generate_dense_eri(backend: str, arch: Arch, out: Path,
                       lmax: int) -> list[Path]:
    """Emit the dense-ERI unit of every ordered class through `lmax`, in
    both layouts, into `out`; return the paths."""
    kernels = [build_dense_kernel(c, lay) for lay in DENSE_LAYOUTS
               for c in dense_eri_classes(lmax)]
    out.mkdir(parents=True, exist_ok=True)
    return [_write(backend, arch, out, k) for k in kernels]


ERI3_F12_MODES = (  # every d0 mode of `(mn|P)` an F12 operator takes (#815)
    {}, {"packed": True}, {"packed": True, "spherical_aux": True},
    {"packed": True, "spherical_aux": True, "spherical_bra": True})


def generate_eri3(backend: str, arch: Arch, out: Path,
                  lmax: int, operators: Sequence[str] = ()) -> list[Path]:
    """Emit the three-center unit of every class through total `lmax` into
    `out`, and with `operators` (`--f12`, #815) each F12 operator's twins
    of every class in every d0 mode (`eri3_`, `peri3_`, `speri3_`,
    `ssperi3_`, each name ending `_{operator}`); return the paths."""
    kernels = [build_eri3_kernel(c) for c in eri3_classes(lmax)]
    kernels += [build_eri3_kernel(eri3_spec(*c, Operator(op)), **mode)
                for op in operators for mode in ERI3_F12_MODES
                for c in eri3_classes(lmax)]
    out.mkdir(parents=True, exist_ok=True)
    return [_write(backend, arch, out, k) for k in kernels]


# ---------------------------------------------------------------------------
# The DF ladders on the HGP engine (`kernel_hgp`)
# ---------------------------------------------------------------------------


def _hgp_df(args: argparse.Namespace) -> bool:
    """Whether a DF ladder on a non-MMD engine is asked: the HGP pair (and the
    HGP `(P|Q)` and `(mn|P)` gradients),
    the Rys metric (`--rys-metric-l`) or the Rys `(mn|P)`
    (`--rys-eri3-l`), or their Rys gradients (`--rys-grad-metric-l`,
    `--rys-grad-eri3-l`), which every other path refuses alike."""
    return (args.hgp_metric_l is not None or args.hgp_eri3_l is not None
            or args.hgp_grad_eri3_l is not None
            or args.hgp_grad_metric_l is not None
            or args.hgp_hess_eri3_l is not None
            or args.hgp_hess_metric_l is not None
            or args.rys_metric_l is not None
            or args.rys_eri3_l is not None
            or args.rys_grad_metric_l is not None
            or args.rys_grad_eri3_l is not None)


def _hgp_df_check(flag: str, lmax: int) -> None:
    if type(lmax) is not int or not 0 <= lmax <= HGP_DF_L_MAX:
        raise ValueError(f"{flag} {lmax!r} is outside 0..{HGP_DF_L_MAX}: the "
                         "HGP DF kernels are tested for s and p shells only")


def hgp_metric_classes(lmax: int) -> list[tuple[int, int]]:
    """Every aux class `(lP, lQ)`, `lP <= lQ <= lmax`, over
    `0..HGP_DF_L_MAX` (LMAX bounds each SHELL, not the total)."""
    _hgp_df_check("--hgp-metric-l", lmax)
    return [(lp, lq) for lp in range(lmax + 1) for lq in range(lp, lmax + 1)]


def hgp_eri3_classes(lmax: int) -> list[tuple[int, int, int]]:
    """Every class `(la, lb, lP)`, `la <= lb <= lmax`, `lP <= lmax`, over
    `0..HGP_DF_L_MAX` (LMAX bounds each SHELL, not the total)."""
    _hgp_df_check("--hgp-eri3-l", lmax)
    return [(la, lb, lp) for la in range(lmax + 1)
            for lb in range(la, lmax + 1) for lp in range(lmax + 1)]


def hgp_grad_eri3_classes(lmax: int) -> list[tuple[int, int, int]]:
    """`hgp_eri3_classes`' classes, for the d1 sibling `hgeri3_`."""
    _hgp_df_check("--hgp-grad-eri3-l", lmax)
    return hgp_eri3_classes(lmax)


def hgp_grad_metric_classes(lmax: int) -> list[tuple[int, int]]:
    """`hgp_metric_classes`' classes, for the d1 sibling `hgmetric_`."""
    _hgp_df_check("--hgp-grad-metric-l", lmax)
    return hgp_metric_classes(lmax)


def hgp_hess_eri3_classes(lmax: int) -> list[tuple[int, int, int]]:
    """`hgp_eri3_classes`' classes, for the d2 sibling `hgd2eri3_`."""
    _hgp_df_check("--hgp-hess-eri3-l", lmax)
    return hgp_eri3_classes(lmax)


def hgp_hess_metric_classes(lmax: int) -> list[tuple[int, int]]:
    """`hgp_metric_classes`' classes, for the d2 sibling `hgd2metric_`."""
    _hgp_df_check("--hgp-hess-metric-l", lmax)
    return hgp_metric_classes(lmax)


def generate_hgp_df(backend: str, arch: Arch, out: Path,
                    metric_l: int | None, eri3_l: int | None,
                    grad_eri3_l: int | None = None,
                    grad_metric_l: int | None = None,
                    hess_eri3_l: int | None = None,
                    hess_metric_l: int | None = None) -> list[Path]:
    """Emit the HGP metric units through `metric_l`, the HGP
    three-center units through `eri3_l`, their d1 siblings through
    `grad_eri3_l` and `grad_metric_l` and their d2 siblings through
    `hess_eri3_l` and `hess_metric_l` (each None: none) into `out`."""
    ops = (Operator.COULOMB, *F12_OPERATORS)  # #816: every class, each one
    kernels = [*(build_hmetric_kernel(hmetric_spec(*c, op)) for op in ops
                 for c in (hgp_metric_classes(metric_l)
                           if metric_l is not None else ())),
               *(build_heri3_kernel(heri3_spec(*c, op)) for op in ops
                 for c in (hgp_eri3_classes(eri3_l)
                           if eri3_l is not None else ())),
               *(build_hgeri3_kernel(c) for c in (
        hgp_grad_eri3_classes(grad_eri3_l) if grad_eri3_l is not None
        else ())),
               *(build_hgmetric_kernel(c) for c in (
        hgp_grad_metric_classes(grad_metric_l) if grad_metric_l is not None
        else ())),
               *(build_hgd2eri3_kernel(c) for c in (
        hgp_hess_eri3_classes(hess_eri3_l) if hess_eri3_l is not None
        else ())),
               *(build_hgd2metric_kernel(c) for c in (
        hgp_hess_metric_classes(hess_metric_l) if hess_metric_l is not None
        else ()))]
    out.mkdir(parents=True, exist_ok=True)
    return [_write(backend, arch, out, k) for k in kernels]


def rys_metric_classes(lmax: int) -> list[tuple[int, int]]:
    """Every aux class `(lP, lQ)`, `lP <= lQ`, `lP + lQ <= lmax`, over
    `0..RYS_METRIC_L_MAX` (LMAX is the class's total L)."""
    if type(lmax) is not int or not 0 <= lmax <= RYS_METRIC_L_MAX:
        raise ValueError(f"--rys-metric-l {lmax!r} is outside "
                         f"0..{RYS_METRIC_L_MAX}: the Rys rule stops at "
                         "N = 5 nodes")
    return [(lp, lq) for lp in range(lmax + 1) for lq in range(lp, lmax + 1)
            if lp + lq <= lmax]


def generate_rys_metric(backend: str, arch: Arch, out: Path,
                        lmax: int) -> list[Path]:
    """Emit the Rys metric unit of every aux class through total `lmax`
    into `out`, for every operator (the Coulomb unit, then its F12 twins,
    #814); return the paths."""
    ops = (Operator.COULOMB, *F12_OPERATORS)
    kernels = [build_rmetric_kernel(rmetric_spec(*c, op))
               for op in ops for c in rys_metric_classes(lmax)]
    out.mkdir(parents=True, exist_ok=True)
    return [_write(backend, arch, out, k) for k in kernels]


def rys_eri3_classes(lmax: int) -> list[tuple[int, int, int]]:
    """`eri3_classes(lmax)` over `0..RYS_ERI3_L_MAX` (LMAX bounds the
    TOTAL L; the Rys rule stops at N = 5)."""
    if type(lmax) is not int or not 0 <= lmax <= RYS_ERI3_L_MAX:
        raise ValueError(f"--rys-eri3-l {lmax!r} is outside "
                         f"0..{RYS_ERI3_L_MAX}: the Rys rule stops at N = 5")
    return eri3_classes(lmax)


def generate_rys_eri3(backend: str, arch: Arch, out: Path,
                      lmax: int) -> list[Path]:
    """Emit the Rys three-center unit of every class through total `lmax`
    into `out`, for every operator (`generate_rys_metric`'s); return the
    paths."""
    ops = (Operator.COULOMB, *F12_OPERATORS)
    kernels = [build_reri3_kernel(reri3_spec(*c, op))
               for op in ops for c in rys_eri3_classes(lmax)]
    out.mkdir(parents=True, exist_ok=True)
    return [_write(backend, arch, out, k) for k in kernels]


def rys_grad_metric_classes(lmax: int) -> list[tuple[int, int]]:
    """Every aux class `(lP, lQ)`, `lP <= lQ`, `lP + lQ <= lmax`, over
    `0..RYS_GRAD_METRIC_L_MAX` (LMAX is the class's total L)."""
    if type(lmax) is not int or not 0 <= lmax <= RYS_GRAD_METRIC_L_MAX:
        raise ValueError(f"--rys-grad-metric-l {lmax!r} is outside "
                         f"0..{RYS_GRAD_METRIC_L_MAX}: the raised class needs "
                         "N <= 5 Rys nodes")
    return [(lp, lq) for lp in range(lmax + 1) for lq in range(lp, lmax + 1)
            if lp + lq <= lmax]


def rys_grad_eri3_classes(lmax: int) -> list[tuple[int, int, int]]:
    """`eri3_classes(lmax)` over `0..RYS_GRAD_ERI3_L_MAX` (LMAX bounds the
    TOTAL L; the raised classes need N <= 5 Rys nodes)."""
    if type(lmax) is not int or not 0 <= lmax <= RYS_GRAD_ERI3_L_MAX:
        raise ValueError(f"--rys-grad-eri3-l {lmax!r} is outside "
                         f"0..{RYS_GRAD_ERI3_L_MAX}: the raised classes need "
                         "N <= 5 Rys nodes")
    return eri3_classes(lmax)


def generate_rys_grad_df(backend: str, arch: Arch, out: Path,
                         metric_l: int | None,
                         eri3_l: int | None) -> list[Path]:
    """Emit the Rys DF gradient units (`rgmetric_`, `rgeri3_`) of every
    class through the given total `l`s into `out`; return the paths."""
    kernels = [
        *(build_rgmetric_kernel(c) for c in (
            rys_grad_metric_classes(metric_l) if metric_l is not None
            else ())),
        *(build_rgeri3_kernel(c) for c in (
            rys_grad_eri3_classes(eri3_l) if eri3_l is not None else ())),
    ]
    out.mkdir(parents=True, exist_ok=True)
    return [_write(backend, arch, out, k) for k in kernels]


# ---------------------------------------------------------------------------
# The dipole ladder (#522)
# ---------------------------------------------------------------------------


def mu_classes(lmax: int) -> list[tuple[int, int]]:
    """Every pair class `(la, lb)`, `la <= lb <= lmax`, over
    `0..MU_L_MAX` (the dipole is validated through (ff) only)."""
    if type(lmax) is not int or not 0 <= lmax <= MU_L_MAX:
        raise ValueError(f"--mu-l {lmax!r} is outside 0..{MU_L_MAX}: the "
                         "dipole is validated through (ff) only")
    return [(la, lb) for la in range(lmax + 1) for lb in range(la, lmax + 1)]


def generate_mu(backend: str, arch: Arch, out: Path, lmax: int) -> list[Path]:
    """Emit the dipole unit of every pair class through `lmax` into `out`;
    return the paths."""
    kernels = [build_mu_kernel(c) for c in mu_classes(lmax)]
    out.mkdir(parents=True, exist_ok=True)
    return [_write(backend, arch, out, k) for k in kernels]


# ---------------------------------------------------------------------------
# The quadrupole ladder (kernel_mu at e = 2)
# ---------------------------------------------------------------------------


def quad_classes(lmax: int) -> list[tuple[int, int]]:
    """Every pair class `(la, lb)`, `la <= lb <= lmax`, over
    `0..QUAD_L_MAX` (the quadrupole is validated through (dd) only)."""
    if type(lmax) is not int or not 0 <= lmax <= QUAD_L_MAX:
        raise ValueError(f"--quad-l {lmax!r} is outside 0..{QUAD_L_MAX}: "
                         "the quadrupole is validated through (dd) only")
    return [(la, lb) for la in range(lmax + 1) for lb in range(la, lmax + 1)]


def generate_quad(backend: str, arch: Arch, out: Path,
                  lmax: int) -> list[Path]:
    """Emit the quadrupole unit of every pair class through `lmax` into
    `out`; return the paths."""
    kernels = [build_quad_kernel(c) for c in quad_classes(lmax)]
    out.mkdir(parents=True, exist_ok=True)
    return [_write(backend, arch, out, k) for k in kernels]


# ---------------------------------------------------------------------------
# The octopole ladder (kernel_mu at e = 3, kernel_hgp, kernel_rys)
# ---------------------------------------------------------------------------


def oct_classes(lmax: int) -> list[tuple[int, int]]:
    """Every pair class `(la, lb)`, `la <= lb <= lmax`, over
    `0..OCT_L_MAX` (the octopole is built and checked through (ff))."""
    if type(lmax) is not int or not 0 <= lmax <= OCT_L_MAX:
        raise ValueError(f"--oct-l {lmax!r} is outside 0..{OCT_L_MAX}: the "
                         "octopole kernels are built for shells through f "
                         "only")
    return pair_classes(lmax)


def oct_kernels(lmax: int) -> list[Kernel]:
    """`oct_` (MMD), `hoct_` (HGP) and `roct_{la}{lb}` (Rys) for every class
    through `lmax`, class-major."""
    return [k for la, lb in oct_classes(lmax) for k in (
        build_oct_kernel((la, lb)),
        build_hgp_kernel((Target.OCTOPOLE, la, lb)),
        build_rys_kernel((Target.OCTOPOLE, la, lb)))]


def generate_oct(backend: str, arch: Arch, out: Path,
                 lmax: int) -> list[Path]:
    """Emit the three octopole units of every pair class through `lmax` into
    `out`; return the paths."""
    kernels = oct_kernels(lmax)
    out.mkdir(parents=True, exist_ok=True)
    return [_write(backend, arch, out, k) for k in kernels]


# ---------------------------------------------------------------------------
# The gradient ladder (felizjueves.gradient)
# ---------------------------------------------------------------------------


def grad_classes(lmax: int) -> list[tuple[int, int]]:
    """Every pair class `(la, lb)`, `la <= lb <= lmax`, over
    `0..GRAD_L_MAX`."""
    if type(lmax) is not int or not 0 <= lmax <= GRAD_L_MAX:
        raise ValueError(f"--grad-l {lmax!r} is outside 0..{GRAD_L_MAX}")
    return [(la, lb) for la in range(lmax + 1) for lb in range(la, lmax + 1)]


def generate_grad(backend: str, arch: Arch, out: Path,
                  lmax: int) -> list[Path]:
    """Emit the d1 units of every pair class through `lmax` into `out`:
    `gs_`, `gt_`, `gv_` and `gjab_{la}{lb}` per class; return the paths."""
    kernels = [k for c in grad_classes(lmax) for k in (
        *(build_g1e_kernel((t, *c)) for t in GRADIENT_1E),
        build_gjab_kernel(c))]
    out.mkdir(parents=True, exist_ok=True)
    return [_write(backend, arch, out, k) for k in kernels]


def grad_mu_classes(lmax: int) -> list[tuple[int, int]]:
    """Every pair class `(la, lb)`, `la <= lb <= lmax`, over
    `0..GRAD_MU_L_MAX`."""
    if type(lmax) is not int or not 0 <= lmax <= GRAD_MU_L_MAX:
        raise ValueError(f"--grad-mu-l {lmax!r} is outside "
                         f"0..{GRAD_MU_L_MAX}")
    return [(la, lb) for la in range(lmax + 1) for lb in range(la, lmax + 1)]


def grad_j_sph_classes(lmax: int) -> list[tuple[int, int]]:
    """Every pair class `(la, lb)`, `la <= lb <= lmax`, over
    `0..GRAD_J_SPH_L_MAX`."""
    if type(lmax) is not int or not 0 <= lmax <= GRAD_J_SPH_L_MAX:
        raise ValueError(f"--grad-j-sph-l {lmax!r} is outside "
                         f"0..{GRAD_J_SPH_L_MAX}")
    return [(la, lb) for la in range(lmax + 1) for lb in range(la, lmax + 1)]


def generate_grad_j_sph(backend: str, arch: Arch, out: Path, lmax: int,
                        max_dens: int = 1) -> list[Path]:
    """Emit `ssgjab_{la}{lb}[_d{max_dens}]` and `dq_{la}_{lb}_sph` of every
    pair class through `lmax` into `out` (#795); return the paths."""
    kernels = [k for c in grad_j_sph_classes(lmax) for k in (
        build_gjab_kernel(c, spherical=True, max_dens=max_dens),
        build_dq_kernel(c, density="sph"))]
    out.mkdir(parents=True, exist_ok=True)
    return [_write(backend, arch, out, k) for k in kernels]


def generate_grad_mu(backend: str, arch: Arch, out: Path,
                     lmax: int) -> list[Path]:
    """Emit the moment d1 units of every pair class through `lmax` into
    `out`: `gmu_` and `gquad_{la}{lb}` per class; return the paths."""
    kernels = [build_gmu_kernel((t, *c)) for c in grad_mu_classes(lmax)
               for t in GRADIENT_MOMENTS]
    out.mkdir(parents=True, exist_ok=True)
    return [_write(backend, arch, out, k) for k in kernels]


def grad_k_classes(lmax: int) -> list[tuple[int, int, int, int]]:
    """Every K class `(la, lc, lb, ld)`, each `l <= lmax`, over
    `0..GRAD_K_L_MAX`, `la` outermost."""
    if type(lmax) is not int or not 0 <= lmax <= GRAD_K_L_MAX:
        raise ValueError(f"--grad-k-l {lmax!r} is outside 0..{GRAD_K_L_MAX}")
    r = range(lmax + 1)
    return [(la, lc, lb, ld) for la in r for lc in r for lb in r for ld in r]


def generate_grad_k(backend: str, arch: Arch, out: Path,
                    lmax: int) -> list[Path]:
    """Emit `gk_{la}{lc}_{lb}{ld}` for every K class through `lmax` into
    `out`; return the paths."""
    kernels = [build_gk_kernel(c) for c in grad_k_classes(lmax)]
    out.mkdir(parents=True, exist_ok=True)
    return [_write(backend, arch, out, k) for k in kernels]


def grad_k_sph_classes(lmax: int) -> list[tuple[int, int, int, int]]:
    """Every K class `(la, lc, lb, ld)`, each `l <= lmax`, over
    `0..GRAD_K_SPH_L_MAX`, `la` outermost, less `kernel_gk.SPH_REFUSED`."""
    if type(lmax) is not int or not 0 <= lmax <= GRAD_K_SPH_L_MAX:
        raise ValueError(f"--grad-k-sph-l {lmax!r} is outside "
                         f"0..{GRAD_K_SPH_L_MAX}")
    r = range(lmax + 1)
    return [(la, lc, lb, ld) for la in r for lc in r for lb in r for ld in r
            if (la, lc, lb, ld) not in SPH_REFUSED]


def generate_grad_k_sph(backend: str, arch: Arch, out: Path,
                        lmax: int) -> list[Path]:
    """Emit `ssgk_{la}{lc}_{lb}{ld}` for every K class through `lmax` into
    `out` (#797); return the paths."""
    kernels = [build_gk_kernel(c, spherical=True)
               for c in grad_k_sph_classes(lmax)]
    out.mkdir(parents=True, exist_ok=True)
    return [_write(backend, arch, out, k) for k in kernels]


def grad_gather_classes(lmax: int) -> list[tuple[int, int, int, int]]:
    """Every full-ERI class `(la, lb, lc, ld)`, `la <= lb`, `lc <= ld`, each
    `l <= lmax`, over `0..GRAD_GATHER_L_MAX`, `la` outermost, less
    `kernel_ggather.REFUSED`."""
    if type(lmax) is not int or not 0 <= lmax <= GRAD_GATHER_L_MAX:
        raise ValueError(f"--grad-gather-l {lmax!r} is outside "
                         f"0..{GRAD_GATHER_L_MAX}")
    r = range(lmax + 1)
    return [(la, lb, lc, ld) for la in r for lb in r for lc in r for ld in r
            if la <= lb and lc <= ld
            and (la, lb, lc, ld) not in GATHER_REFUSED]


def generate_grad_gather(backend: str, arch: Arch, out: Path,
                         lmax: int) -> list[Path]:
    """Emit `gsxeri_{la}{lb}{lc}{ld}` for every class through `lmax` into
    `out` (#798); return the paths."""
    kernels = [build_gather_kernel(c) for c in grad_gather_classes(lmax)]
    out.mkdir(parents=True, exist_ok=True)
    return [_write(backend, arch, out, k) for k in kernels]


def grad_j_b_classes(lmax: int) -> list[tuple[int, int, int, int]]:
    """`grad_gather_classes(lmax)` less `kernel_ggather.J_REFUSED`."""
    if type(lmax) is not int or not 0 <= lmax <= GRAD_GATHER_L_MAX:
        raise ValueError(f"--grad-j-b-l {lmax!r} is outside "
                         f"0..{GRAD_GATHER_L_MAX}")
    r = range(lmax + 1)
    return [(la, lb, lc, ld) for la in r for lb in r for lc in r for ld in r
            if la <= lb and lc <= ld
            and (la, lb, lc, ld) not in GJB_REFUSED]


def generate_grad_j_b(backend: str, arch: Arch, out: Path,
                      lmax: int) -> list[Path]:
    """Emit `gjb_{la}{lb}{lc}{ld}` for every class through `lmax` into
    `out` (#796); return the paths."""
    kernels = [build_gather_kernel(c, density=True)
               for c in grad_j_b_classes(lmax)]
    out.mkdir(parents=True, exist_ok=True)
    return [_write(backend, arch, out, k) for k in kernels]


def pq_split_kernels() -> list:
    """Every kernel of every `kernel_gjab.PQ_SPLIT` class, in its order."""
    out = []
    for (lp, lq), (nb, nc) in sorted(PQ_SPLIT.items()):
        spec = Spec(Operator.COULOMB, 0, (lp, 0, lq, 0), Target.J, (), nb)
        out += list(build_pq_split(spec, nc))
    return out


def generate_pq_split(backend: str, arch: Arch, out: Path) -> list[Path]:
    """Emit `pq_split_kernels()` into `out` (#796); return the paths."""
    out.mkdir(parents=True, exist_ok=True)
    return [_write(backend, arch, out, k) for k in pq_split_kernels()]


def grad_hk_classes(lmax: int) -> list[tuple[int, int, int, int]]:
    """Every K class `(la, lc, lb, ld)`, each `l <= lmax`, over
    `0..GRAD_HK_L_MAX`, `la` outermost (`grad_k_classes`' order)."""
    if type(lmax) is not int or not 0 <= lmax <= GRAD_HK_L_MAX:
        raise ValueError(f"--grad-hk-l {lmax!r} is outside "
                         f"0..{GRAD_HK_L_MAX}")
    r = range(lmax + 1)
    return [(la, lc, lb, ld) for la in r for lc in r for lb in r for ld in r]


def generate_grad_hk(backend: str, arch: Arch, out: Path,
                     lmax: int) -> list[Path]:
    """Emit `ghk_{la}{lc}_{lb}{ld}` for every K class through `lmax` into
    `out`; return the paths."""
    kernels = [build_ghk_kernel(c) for c in grad_hk_classes(lmax)]
    out.mkdir(parents=True, exist_ok=True)
    return [_write(backend, arch, out, k) for k in kernels]


def grad_f_classes(lmax: int) -> list[tuple[int, int, int, int]]:
    """The fused F classes (`fock_classes`, milestone 12's ladder: AO order,
    `la <= lb`, `lc <= ld`, bra pair <= ket pair) whose shells are all
    `l <= lmax`, over `0..GRAD_F_L_MAX`."""
    if type(lmax) is not int or not 0 <= lmax <= GRAD_F_L_MAX:
        raise ValueError(f"--grad-f-l {lmax!r} is outside 0..{GRAD_F_L_MAX}")
    return fock_classes(lmax)


def generate_grad_f(backend: str, arch: Arch, out: Path,
                    lmax: int) -> list[Path]:
    """Emit `gf_{la}{lb}{lc}{ld}` for every F class through `lmax` into
    `out`; return the paths."""
    kernels = [build_gf_kernel(c) for c in grad_f_classes(lmax)]
    out.mkdir(parents=True, exist_ok=True)
    return [_write(backend, arch, out, k) for k in kernels]


def grad_rys_classes(lmax: int) -> dict[str, list[tuple[int, int, int, int]]]:
    """The Rys gradient ladder's classes, each `l <= lmax`, over
    `0..GRAD_RYS_L_MAX`: `grj_` every ORDERED J class (`ghj_`'s one class
    mode), `grk_` every K class (`grad_hk_classes`), `grf_` every F class
    of milestone 12's ladder (`grad_f_classes`)."""
    if type(lmax) is not int or not 0 <= lmax <= GRAD_RYS_L_MAX:
        raise ValueError(f"--grad-rys-l {lmax!r} is outside "
                         f"0..{GRAD_RYS_L_MAX}")
    r = range(lmax + 1)
    return {"j": [(a, b, c, d) for a in r for b in r for c in r for d in r],
            "k": grad_hk_classes(min(lmax, GRAD_HK_L_MAX)),
            "f": grad_f_classes(min(lmax, GRAD_F_L_MAX))}


def generate_grad_rys(backend: str, arch: Arch, out: Path,
                      lmax: int) -> list[Path]:
    """Emit `grj_`, `grk_` and `grf_` (`gradient.kernel_grys`) for every
    class of `grad_rys_classes(lmax)` into `out`, J then K then F; return
    the paths."""
    cls = grad_rys_classes(lmax)
    kernels = [*(GRYS.build_grj_kernel(c) for c in cls["j"]),
               *(GRYS.build_grk_kernel(c) for c in cls["k"]),
               *(GRYS.build_grf_kernel(c) for c in cls["f"])]
    out.mkdir(parents=True, exist_ok=True)
    return [_write(backend, arch, out, k) for k in kernels]


def grad_df_classes(lmax: int, aux_lmax: int = DEFAULT_GRAD_DF_AUX_L
                    ) -> tuple[list[tuple[int, int]], list[tuple[int, int, int]]]:
    """The metric classes `(lP, lQ)`, `lP <= lQ <= aux_lmax`, and the
    three-center classes `(la, lb, lP)`, `la <= lb <= lmax`, `lP <=
    aux_lmax`, over `0..GRAD_DF_L_MAX` and `0..GRAD_DF_AUX_L_MAX` (#613:
    the orbital and aux limits of FreeBreakfast's `df_kernels.py`)."""
    if type(lmax) is not int or not 0 <= lmax <= GRAD_DF_L_MAX:
        raise ValueError(f"--grad-df-l {lmax!r} is outside "
                         f"0..{GRAD_DF_L_MAX}")
    if type(aux_lmax) is not int or not 0 <= aux_lmax <= GRAD_DF_AUX_L_MAX:
        raise ValueError(f"--grad-df-aux-l {aux_lmax!r} is outside "
                         f"0..{GRAD_DF_AUX_L_MAX}")
    r, x = range(lmax + 1), range(aux_lmax + 1)
    return ([(p, q) for p in x for q in x if p <= q],
            [(a, b, p) for a in r for b in r for p in x if a <= b])


def generate_grad_df(backend: str, arch: Arch, out: Path, lmax: int,
                     aux_lmax: int = DEFAULT_GRAD_DF_AUX_L, *,
                     spherical: bool = False) -> list[Path]:
    """Emit the DF d1 units through `lmax` / `aux_lmax` into `out`:
    `gmetric_` per metric class, then `geri3_` per three-center class, and
    with `spherical` its `ssgeri3_` twin too (`--eri3-deriv-spherical`);
    return the paths."""
    metric, eri3 = grad_df_classes(lmax, aux_lmax)
    kernels = [*(build_gmetric_kernel(c) for c in metric),
               *(build_geri3_kernel(c) for c in eri3),
               *(build_geri3_kernel(c, spherical=True)
                 for c in (eri3 if spherical else ()))]
    out.mkdir(parents=True, exist_ok=True)
    return [_write(backend, arch, out, k) for k in kernels]


def grad_dfx_classes(lmax: int, aux_lmax: int = DEFAULT_GRAD_DF_AUX_L
                     ) -> list[tuple[int, int, int]]:
    """`grad_df_classes`' three-center classes, for the uncontracted
    `xeri3_` (#692), under the same limits, spelled with this ladder's
    flags."""
    try:
        return grad_df_classes(lmax, aux_lmax)[1]
    except ValueError as e:
        raise ValueError(str(e).replace("--grad-df-", "--grad-dfx-")) from None


def generate_grad_dfx(backend: str, arch: Arch, out: Path, lmax: int,
                      aux_lmax: int = DEFAULT_GRAD_DF_AUX_L, *,
                      spherical: bool = False) -> list[Path]:
    """Emit `xeri3_` per three-center class through `lmax` / `aux_lmax`
    into `out`, and with `spherical` its `ssxeri3_` twin too; return the
    paths."""
    classes = grad_dfx_classes(lmax, aux_lmax)
    kernels = [*(build_xeri3_kernel(c) for c in classes),
               *(build_xeri3_kernel(c, spherical=True)
                 for c in (classes if spherical else ()))]
    out.mkdir(parents=True, exist_ok=True)
    return [_write(backend, arch, out, k) for k in kernels]


DEFAULT_SO_ERI3_L = 1  # `--so-eri3-l` given bare: every l <= 1
SO_ERI3_L_MAX = 2  # validated (interpreted against host_so) through d (#818)


def so_eri3_classes(lmax: int) -> list[tuple[int, int, int]]:
    """The spin-orbit three-center classes `(la, lb, lP)`, `la <= lb <=
    lmax`, `lP <= lmax`, over `0..SO_ERI3_L_MAX` (#818)."""
    if type(lmax) is not int or not 0 <= lmax <= SO_ERI3_L_MAX:
        raise ValueError(f"--so-eri3-l {lmax!r} is outside "
                         f"0..{SO_ERI3_L_MAX}")
    r = range(lmax + 1)
    return [(a, b, p) for a in r for b in r for p in r if a <= b]


def generate_so_eri3(backend: str, arch: Arch, out: Path,
                     lmax: int) -> list[Path]:
    """Emit `soeri3_` per spin-orbit three-center class through `lmax`
    into `out`; return the paths."""
    kernels = [build_soeri3_kernel(c) for c in so_eri3_classes(lmax)]
    out.mkdir(parents=True, exist_ok=True)
    return [_write(backend, arch, out, k) for k in kernels]


DEFAULT_HGP_SO_ERI3_L = 1  # `--hgp-so-eri3-l` given bare: every l <= 1
HGP_SO_ERI3_L_MAX = 2  # interpreted against host_so through d (#821)


def hgp_so_eri3_classes(lmax: int) -> list[tuple[int, int, int]]:
    """The HGP spin-orbit three-center classes `(la, lb, lP)`, `la <= lb <=
    lmax`, `lP <= lmax`, over `0..HGP_SO_ERI3_L_MAX` (#821)."""
    if type(lmax) is not int or not 0 <= lmax <= HGP_SO_ERI3_L_MAX:
        raise ValueError(f"--hgp-so-eri3-l {lmax!r} is outside "
                         f"0..{HGP_SO_ERI3_L_MAX}")
    r = range(lmax + 1)
    return [(a, b, p) for a in r for b in r for p in r if a <= b]


DEFAULT_RYS_SO_ERI3_L = 1  # `--rys-so-eri3-l` given bare: every l <= 1
RYS_SO_ERI3_L_MAX = 2  # interpreted against host_so and soeri3_ (#824)


def rys_so_eri3_classes(lmax: int) -> list[tuple[int, int, int]]:
    """The Rys spin-orbit three-center classes `(la, lb, lP)`, `la <= lb <=
    lmax`, `lP <= lmax`, over `0..RYS_SO_ERI3_L_MAX` (#824)."""
    if type(lmax) is not int or not 0 <= lmax <= RYS_SO_ERI3_L_MAX:
        raise ValueError(f"--rys-so-eri3-l {lmax!r} is outside "
                         f"0..{RYS_SO_ERI3_L_MAX}")
    r = range(lmax + 1)
    return [(a, b, p) for a in r for b in r for p in r if a <= b]


def generate_hgp_so_eri3(backend: str, arch: Arch, out: Path,
                         lmax: int) -> list[Path]:
    """Emit `hsoeri3_` per spin-orbit three-center class through `lmax`
    into `out`; return the paths."""
    kernels = [build_hsoeri3_kernel(c) for c in hgp_so_eri3_classes(lmax)]
    out.mkdir(parents=True, exist_ok=True)
    return [_write(backend, arch, out, k) for k in kernels]


def generate_rys_so_eri3(backend: str, arch: Arch, out: Path,
                         lmax: int) -> list[Path]:
    """Emit `rsoeri3_` per spin-orbit three-center class through `lmax`
    into `out`; return the paths."""
    kernels = [build_rsoeri3_kernel(c) for c in rys_so_eri3_classes(lmax)]
    out.mkdir(parents=True, exist_ok=True)
    return [_write(backend, arch, out, k) for k in kernels]


# ---------------------------------------------------------------------------
# The Coulomb-Hessian ladder (felizjueves.hessian)
# ---------------------------------------------------------------------------


def hess_classes(lmax: int) -> list[tuple[int, int]]:
    """Every pair class `(la, lb)`, `la <= lb <= lmax`, over
    `0..HESS_L_MAX`."""
    if type(lmax) is not int or not 0 <= lmax <= HESS_L_MAX:
        raise ValueError(f"--hess-l {lmax!r} is outside 0..{HESS_L_MAX}")
    return [(la, lb) for la in range(lmax + 1) for lb in range(la, lmax + 1)]


def generate_hess(backend: str, arch: Arch, out: Path,
                  lmax: int) -> list[Path]:
    """Emit `hdq_{la}{lb}` and `hjab_{la}{lb}` for every pair class through
    `lmax` into `out`; return the paths."""
    kernels = [k for c in hess_classes(lmax)
               for k in (build_hdq_kernel(c), build_hjab_kernel(c))]
    out.mkdir(parents=True, exist_ok=True)
    return [_write(backend, arch, out, k) for k in kernels]


def jx_classes(lmax: int) -> list[tuple[int, int]]:
    """Every ORDERED bra pair class `(la, lb)`, each `l <= lmax`, over
    `0..JX_L_MAX`, `la` outermost."""
    if type(lmax) is not int or not 0 <= lmax <= JX_L_MAX:
        raise ValueError(f"--jx-l {lmax!r} is outside 0..{JX_L_MAX}")
    return [(la, lb) for la in range(lmax + 1) for lb in range(lmax + 1)]


def generate_jx(backend: str, arch: Arch, out: Path,
                lmax: int) -> list[Path]:
    """Emit `jx_{la}{lb}` for every ordered bra pair class through `lmax`
    into `out`; return the paths."""
    kernels = [build_jx_kernel(c) for c in jx_classes(lmax)]
    out.mkdir(parents=True, exist_ok=True)
    return [_write(backend, arch, out, k) for k in kernels]


def soj_classes(lmax: int) -> list[tuple[int, int]]:
    """Every ORDERED bra pair class `(la, lb)`, each `l <= lmax`, over
    `0..SOJ_L_MAX`, `la` outermost."""
    if type(lmax) is not int or not 0 <= lmax <= SOJ_L_MAX:
        raise ValueError(f"--soj-l {lmax!r} is outside 0..{SOJ_L_MAX}")
    return [(la, lb) for la in range(lmax + 1) for lb in range(lmax + 1)]


def generate_soj(backend: str, arch: Arch, out: Path,
                 lmax: int) -> list[Path]:
    """Emit `soj_{la}{lb}` for every ordered bra pair class through `lmax`
    into `out`; return the paths."""
    kernels = [build_soj_kernel(c) for c in soj_classes(lmax)]
    out.mkdir(parents=True, exist_ok=True)
    return [_write(backend, arch, out, k) for k in kernels]


def hsoj_classes(lmax: int) -> list[tuple[int, int, int, int]]:
    """Every ORDERED class `(la, lb, lc, ld)`, each `l <= lmax`, over
    `0..HSOJ_L_MAX`, `la` outermost."""
    if type(lmax) is not int or not 0 <= lmax <= HSOJ_L_MAX:
        raise ValueError(f"--hsoj-l {lmax!r} is outside 0..{HSOJ_L_MAX}")
    r = range(lmax + 1)
    return [(la, lb, lc, ld) for la in r for lb in r for lc in r for ld in r]


def rsoj_classes(lmax: int) -> list[tuple[int, int, int, int]]:
    """Every ORDERED class `(la, lb, lc, ld)`, each `l <= lmax`, over
    `0..RSOJ_L_MAX`, `la` outermost."""
    if type(lmax) is not int or not 0 <= lmax <= RSOJ_L_MAX:
        raise ValueError(f"--rsoj-l {lmax!r} is outside 0..{RSOJ_L_MAX}")
    r = range(lmax + 1)
    return [(la, lb, lc, ld) for la in r for lb in r for lc in r for ld in r]


def generate_hsoj(backend: str, arch: Arch, out: Path,
                  lmax: int) -> list[Path]:
    """Emit `hsoj_{la}{lb}{lc}{ld}` for every ordered class through `lmax`
    into `out`; return the paths."""
    kernels = [build_hsoj_kernel(c) for c in hsoj_classes(lmax)]
    out.mkdir(parents=True, exist_ok=True)
    return [_write(backend, arch, out, k) for k in kernels]


def generate_rsoj(backend: str, arch: Arch, out: Path,
                  lmax: int) -> list[Path]:
    """Emit `rsoj_{la}{lb}{lc}{ld}` for every ordered class through `lmax`
    into `out`; return the paths."""
    kernels = [build_rsoj_kernel(c) for c in rsoj_classes(lmax)]
    out.mkdir(parents=True, exist_ok=True)
    return [_write(backend, arch, out, k) for k in kernels]


def hess_k_classes(lmax: int) -> list[tuple[int, int, int, int]]:
    """Every K class `(la, lc, lb, ld)`, each `l <= lmax`, over
    `0..HESS_K_L_MAX`, `la` outermost."""
    if type(lmax) is not int or not 0 <= lmax <= HESS_K_L_MAX:
        raise ValueError(f"--hess-k-l {lmax!r} is outside 0..{HESS_K_L_MAX}")
    r = range(lmax + 1)
    return [(la, lc, lb, ld) for la in r for lc in r for lb in r for ld in r]


def generate_hess_k(backend: str, arch: Arch, out: Path,
                    lmax: int) -> list[Path]:
    """Emit `hkx_{la}{lc}_{lb}{ld}` for every K class through `lmax` into
    `out`; return the paths."""
    kernels = [build_hkx_kernel(c) for c in hess_k_classes(lmax)]
    out.mkdir(parents=True, exist_ok=True)
    return [_write(backend, arch, out, k) for k in kernels]


def hess_k_sph_classes(lmax: int) -> list[tuple[int, int, int, int]]:
    """Every K class `(la, lc, lb, ld)`, each `l <= lmax`, over
    `0..HESS_K_SPH_L_MAX`, `la` outermost, less `kernel_hkx.SPH_REFUSED`."""
    if type(lmax) is not int or not 0 <= lmax <= HESS_K_SPH_L_MAX:
        raise ValueError(f"--hess-k-sph-l {lmax!r} is outside "
                         f"0..{HESS_K_SPH_L_MAX}")
    r = range(lmax + 1)
    return [(la, lc, lb, ld) for la in r for lc in r for lb in r for ld in r
            if (la, lc, lb, ld) not in HKX_SPH_REFUSED]


def generate_hess_k_sph(backend: str, arch: Arch, out: Path,
                        lmax: int) -> list[Path]:
    """Emit `sshkx_{la}{lc}_{lb}{ld}` for every K class through `lmax` into
    `out` (#802); return the paths."""
    kernels = [build_hkx_kernel(c, spherical=True)
               for c in hess_k_sph_classes(lmax)]
    out.mkdir(parents=True, exist_ok=True)
    return [_write(backend, arch, out, k) for k in kernels]


def hess_kx_classes(lmax: int) -> list[tuple[int, int, int, int]]:
    """Every K class `(la, lc, lb, ld)`, each `l <= lmax`, over
    `0..HESS_KX_L_MAX`, `la` outermost."""
    if type(lmax) is not int or not 0 <= lmax <= HESS_KX_L_MAX:
        raise ValueError(
            f"--hess-kx-l {lmax!r} is outside 0..{HESS_KX_L_MAX}")
    r = range(lmax + 1)
    return [(la, lc, lb, ld) for la in r for lc in r for lb in r for ld in r]


def generate_hess_kx(backend: str, arch: Arch, out: Path,
                     lmax: int) -> list[Path]:
    """Emit `kx1_` and `kxc_{la}{lc}_{lb}{ld}` for every K class through
    `lmax` into `out`; return the paths."""
    kernels = [build_kx_kernel(c, form=t) for c in hess_kx_classes(lmax)
               for t in (Target.KX1, Target.KXC)]
    out.mkdir(parents=True, exist_ok=True)
    return [_write(backend, arch, out, k) for k in kernels]


def sok_classes(lmax: int) -> list[tuple[int, int, int, int]]:
    """Every K class `(la, lc, lb, ld)`, each `l <= lmax`, over
    `0..SOK_L_MAX`, `la` outermost."""
    if type(lmax) is not int or not 0 <= lmax <= SOK_L_MAX:
        raise ValueError(f"--sok-l {lmax!r} is outside 0..{SOK_L_MAX}")
    r = range(lmax + 1)
    return [(la, lc, lb, ld) for la in r for lc in r for lb in r for ld in r]


def generate_sok(backend: str, arch: Arch, out: Path,
                 lmax: int) -> list[Path]:
    """Emit `sok_{la}{lc}_{lb}{ld}` for every K class through `lmax` into
    `out`; return the paths."""
    kernels = [build_sok_kernel(c) for c in sok_classes(lmax)]
    out.mkdir(parents=True, exist_ok=True)
    return [_write(backend, arch, out, k) for k in kernels]


def rsok_classes(lmax: int) -> list[tuple[int, int, int, int]]:
    """`sok_classes`' K classes `(la, lc, lb, ld)` over `0..RSOK_L_MAX`
    (#826)."""
    if type(lmax) is not int or not 0 <= lmax <= RSOK_L_MAX:
        raise ValueError(f"--rsok-l {lmax!r} is outside 0..{RSOK_L_MAX}")
    r = range(lmax + 1)
    return [(la, lc, lb, ld) for la in r for lc in r for lb in r for ld in r]


def hsok_classes(lmax: int) -> list[tuple[int, int, int, int]]:
    """Every K class `(la, lc, lb, ld)`, each `l <= lmax`, over
    `0..HSOK_L_MAX`, `la` outermost."""
    if type(lmax) is not int or not 0 <= lmax <= HSOK_L_MAX:
        raise ValueError(f"--hsok-l {lmax!r} is outside 0..{HSOK_L_MAX}")
    r = range(lmax + 1)
    return [(la, lc, lb, ld) for la in r for lc in r for lb in r for ld in r]


def generate_rsok(backend: str, arch: Arch, out: Path,
                  lmax: int) -> list[Path]:
    """Emit `rsok_{la}{lc}_{lb}{ld}` for every K class through `lmax`
    into `out`; return the paths."""
    kernels = [build_rsok_kernel(c) for c in rsok_classes(lmax)]
    out.mkdir(parents=True, exist_ok=True)
    return [_write(backend, arch, out, k) for k in kernels]


def generate_hsok(backend: str, arch: Arch, out: Path,
                  lmax: int) -> list[Path]:
    """Emit `hsok_{la}{lc}_{lb}{ld}` for every K class through `lmax` into
    `out`; return the paths."""
    kernels = [build_hsok_kernel(c) for c in hsok_classes(lmax)]
    out.mkdir(parents=True, exist_ok=True)
    return [_write(backend, arch, out, k) for k in kernels]


# ---------------------------------------------------------------------------
# The DF metric Hessian ladder (hessian.kernel_d2metric)
# ---------------------------------------------------------------------------


def hess_metric_classes(aux_lmax: int) -> list[tuple[int, int]]:
    """The metric classes `(lP, lQ)`, `lP <= lQ <= aux_lmax`, over
    `0..HESS_METRIC_L_MAX` (#694: the aux `l` per shell)."""
    if type(aux_lmax) is not int or not 0 <= aux_lmax <= HESS_METRIC_L_MAX:
        raise ValueError(f"--hess-metric-l {aux_lmax!r} is outside "
                         f"0..{HESS_METRIC_L_MAX}")
    r = range(aux_lmax + 1)
    return [(p, q) for p in r for q in r if p <= q]


def generate_hess_metric(backend: str, arch: Arch, out: Path,
                         aux_lmax: int) -> list[Path]:
    """Emit `d2metric_{lP}{lQ}` for every metric class through `aux_lmax`
    into `out`; return the paths."""
    kernels = [build_d2metric_kernel(c)
               for c in hess_metric_classes(aux_lmax)]
    out.mkdir(parents=True, exist_ok=True)
    return [_write(backend, arch, out, k) for k in kernels]


# ---------------------------------------------------------------------------
# The uncontracted DF metric derivative ladder (gradient.kernel_ipmetric)
# ---------------------------------------------------------------------------


def ip_metric_classes(lmax: int) -> list[tuple[int, int]]:
    """The metric classes `(lP, lQ)`, `lP <= lQ <= lmax`, over
    `0..IP_METRIC_L_MAX` (each aux shell's l, as `--grad-df-aux-l`)."""
    if type(lmax) is not int or not 0 <= lmax <= IP_METRIC_L_MAX:
        raise ValueError(f"--ip-metric-l {lmax!r} is outside "
                         f"0..{IP_METRIC_L_MAX}")
    return [(p, q) for p in range(lmax + 1) for q in range(p, lmax + 1)]


def generate_ip_metric(backend: str, arch: Arch, out: Path,
                       lmax: int) -> list[Path]:
    """Emit `ipmetric_{lP}{lQ}` for every metric class through `lmax` into
    `out`; return the paths."""
    kernels = [build_ipmetric_kernel(c) for c in ip_metric_classes(lmax)]
    out.mkdir(parents=True, exist_ok=True)
    return [_write(backend, arch, out, k) for k in kernels]


# ---------------------------------------------------------------------------
# The three-center DF Hessian ladder (hessian.kernel_d2eri3)
# ---------------------------------------------------------------------------


def hess_eri3_classes(lmax: int, aux_lmax: int = DEFAULT_HESS_ERI3_AUX_L
                      ) -> list[tuple[int, int, int]]:
    """The three-center classes `(la, lb, lP)`, `la <= lb <= lmax`, `lP <=
    aux_lmax`, over `0..HESS_ERI3_L_MAX` and `0..HESS_ERI3_AUX_L_MAX`
    (#694: `grad_df_classes`' split, one derivative order up)."""
    if type(lmax) is not int or not 0 <= lmax <= HESS_ERI3_L_MAX:
        raise ValueError(f"--hess-eri3-l {lmax!r} is outside "
                         f"0..{HESS_ERI3_L_MAX}")
    if (type(aux_lmax) is not int
            or not 0 <= aux_lmax <= HESS_ERI3_AUX_L_MAX):
        raise ValueError(f"--hess-eri3-aux-l {aux_lmax!r} is outside "
                         f"0..{HESS_ERI3_AUX_L_MAX}")
    r, x = range(lmax + 1), range(aux_lmax + 1)
    return [(a, b, p) for a in r for b in r for p in x if a <= b]


def generate_hess_eri3(backend: str, arch: Arch, out: Path, lmax: int,
                       aux_lmax: int = DEFAULT_HESS_ERI3_AUX_L, *,
                       spherical: bool = False) -> list[Path]:
    """Emit `d2eri3_{la}{lb}{lP}` for every three-center class through
    `lmax` / `aux_lmax` into `out`, and with `spherical` its `ssd2eri3_`
    twin too; return the paths."""
    classes = hess_eri3_classes(lmax, aux_lmax)
    kernels = [*(build_d2eri3_kernel(c) for c in classes),
               *(build_d2eri3_kernel(c, spherical=True)
                 for c in (classes if spherical else ()))]
    out.mkdir(parents=True, exist_ok=True)
    return [_write(backend, arch, out, k) for k in kernels]


# ---------------------------------------------------------------------------
# The three-center DF third- and fourth-derivative ladders
# (hessian.kernel_dneri3)
# ---------------------------------------------------------------------------


def d3_jab_classes(lmax: int) -> list[tuple[int, int]]:
    """Every ordered pair class `(la, lb)`, each `l <= lmax`, over
    `0..D3_JAB_L_MAX`: `d3jab_`'s bra classes and `d2dq_`'s ket classes."""
    if type(lmax) is not int or not 0 <= lmax <= D3_JAB_L_MAX:
        raise ValueError(f"--d3-jab-l {lmax!r} is outside 0..{D3_JAB_L_MAX}")
    return [(la, lb) for la in range(lmax + 1) for lb in range(lmax + 1)]


def generate_d3_jab(backend: str, arch: Arch, out: Path,
                    lmax: int) -> list[Path]:
    """Emit `d3jab_{la}{lb}` and `d2dq_{lc}{ld}` for every ordered class
    through `lmax` into `out`; return the paths."""
    classes = d3_jab_classes(lmax)
    kernels = ([build_d3jab_kernel(c) for c in classes]
               + [build_d2dq_kernel(c) for c in classes])
    out.mkdir(parents=True, exist_ok=True)
    return [_write(backend, arch, out, k) for k in kernels]


def d3_k_classes(lmax: int) -> list[tuple[int, int, int, int]]:
    """Every K class `(la, lc, lb, ld)`, each `l <= lmax`, over
    `0..D3_K_L_MAX`, `la` outermost."""
    if type(lmax) is not int or not 0 <= lmax <= D3_K_L_MAX:
        raise ValueError(f"--d3-k-l {lmax!r} is outside 0..{D3_K_L_MAX}")
    r = range(lmax + 1)
    return [(la, lc, lb, ld) for la in r for lc in r for lb in r for ld in r]


def generate_d3_k(backend: str, arch: Arch, out: Path,
                  lmax: int) -> list[Path]:
    """Emit `d3kx_{la}{lc}_{lb}{ld}` for every K class through `lmax` into
    `out`; return the paths."""
    kernels = [build_d3kx_kernel(c) for c in d3_k_classes(lmax)]
    out.mkdir(parents=True, exist_ok=True)
    return [_write(backend, arch, out, k) for k in kernels]


def dn_eri3_limits(order: int) -> tuple[int, int]:
    """The order-`order` ladder's orbital and aux limits: `DN_ERI3_L_MAX`
    and `DN_ERI3_AUX_L_MAX` at d3, `D4_ERI3_L_MAX` and `D4_ERI3_AUX_L_MAX`
    at d4."""
    return ((DN_ERI3_L_MAX, DN_ERI3_AUX_L_MAX) if order == 3
            else (D4_ERI3_L_MAX, D4_ERI3_AUX_L_MAX))


def dn_eri3_classes(lmax: int, aux_lmax: int = DEFAULT_DN_ERI3_AUX_L,
                    order: int = 3) -> list[tuple[int, int, int]]:
    """Every three-center class `(la, lb, lP)`, `la <= lb <= lmax`, `lP <=
    aux_lmax`, over the order's limits (`dn_eri3_limits`), for the
    order-`order` ladder (`--d3-eri3-l` / `--d4-eri3-l`)."""
    flag = f"--d{order}-eri3-l"
    l_max, aux_max = dn_eri3_limits(order)
    if type(lmax) is not int or not 0 <= lmax <= l_max:
        raise ValueError(f"{flag} {lmax!r} is outside 0..{l_max}")
    if (type(aux_lmax) is not int
            or not 0 <= aux_lmax <= aux_max):
        raise ValueError(f"--dn-eri3-aux-l {aux_lmax!r} is outside "
                         f"0..{aux_max} at d{order}")
    r, x = range(lmax + 1), range(aux_lmax + 1)
    return [(a, b, p) for a in r for b in r for p in x if a <= b]


def generate_dn_eri3(backend: str, arch: Arch, out: Path, order: int,
                     lmax: int, aux_lmax: int = DEFAULT_DN_ERI3_AUX_L, *,
                     spherical: bool = False) -> list[Path]:
    """Emit `d{order}eri3_{la}{lb}{lP}` for every three-center class
    through `lmax` / `aux_lmax` into `out`, and with `spherical` its
    `ssd{order}eri3_` twin too; return the paths."""
    classes = dn_eri3_classes(lmax, aux_lmax, order)
    kernels = [*(build_dneri3_kernel((order, *c)) for c in classes),
               *(build_dneri3_kernel((order, *c), spherical=True)
                 for c in (classes if spherical else ()))]
    out.mkdir(parents=True, exist_ok=True)
    return [_write(backend, arch, out, k) for k in kernels]


# ---------------------------------------------------------------------------
# The one-electron Hessian ladder (hessian.kernel_h1e)
# ---------------------------------------------------------------------------


def hess_one_e_classes(lmax: int) -> list[tuple[int, int]]:
    """Every pair class `(la, lb)`, `la <= lb <= lmax`, over
    `0..HESS_ONE_E_L_MAX`."""
    if type(lmax) is not int or not 0 <= lmax <= HESS_ONE_E_L_MAX:
        raise ValueError(f"--hess-one-e-l {lmax!r} is outside "
                         f"0..{HESS_ONE_E_L_MAX}")
    return [(la, lb) for la in range(lmax + 1) for lb in range(la, lmax + 1)]


def generate_hess_one_e(backend: str, arch: Arch, out: Path,
                        lmax: int) -> list[Path]:
    """Emit `d2s_`, `d2t_` and `d2v_{la}{lb}` for every pair class through
    `lmax` into `out`; return the paths."""
    kernels = [build_h1e_kernel((t, *c)) for c in hess_one_e_classes(lmax)
               for t in HESSIAN_1E]
    out.mkdir(parents=True, exist_ok=True)
    return [_write(backend, arch, out, k) for k in kernels]


# ---------------------------------------------------------------------------
# The moment-Hessian ladder (hessian.kernel_d2mu)
# ---------------------------------------------------------------------------


def hess_mu_classes(lmax: int) -> list[tuple[int, int]]:
    """Every pair class `(la, lb)`, `la <= lb <= lmax`, over
    `0..HESS_MU_L_MAX`."""
    if type(lmax) is not int or not 0 <= lmax <= HESS_MU_L_MAX:
        raise ValueError(f"--hess-mu-l {lmax!r} is outside "
                         f"0..{HESS_MU_L_MAX}")
    return [(la, lb) for la in range(lmax + 1) for lb in range(la, lmax + 1)]


def generate_hess_mu(backend: str, arch: Arch, out: Path,
                     lmax: int) -> list[Path]:
    """Emit the moment d2 units of every pair class through `lmax` into
    `out`: `d2mu_` and `d2quad_{la}{lb}` per class; return the paths."""
    kernels = [build_d2mu_kernel((t, *c)) for c in hess_mu_classes(lmax)
               for t in HESSIAN_MOMENTS]
    out.mkdir(parents=True, exist_ok=True)
    return [_write(backend, arch, out, k) for k in kernels]


# ---------------------------------------------------------------------------
# The HGP two-electron Hessian ladder (hessian.kernel_hgp2)
# ---------------------------------------------------------------------------


def hess_hgp_classes(lmax: int) -> list[Am]:
    """Every F ladder class (`FOCK_CLASSES`) with each `l <= lmax`, over
    `0..HESS_HGP_L_MAX`."""
    if type(lmax) is not int or not 0 <= lmax <= HESS_HGP_L_MAX:
        raise ValueError(f"--hess-hgp-l {lmax!r} is outside "
                         f"0..{HESS_HGP_L_MAX}")
    return [c for c in FOCK_CLASSES if max(c) <= lmax]


def generate_hess_hgp(backend: str, arch: Arch, out: Path,
                      lmax: int) -> list[Path]:
    """Emit `d2f_`, `d2hj_` and `d2hk_` of every class through `lmax` into
    `out`; return the paths."""
    kernels = [build_d2_kernel(d2_spec(t, c)) for c in hess_hgp_classes(lmax)
               for t in HGP2_TARGETS]
    out.mkdir(parents=True, exist_ok=True)
    return [_write(backend, arch, out, k) for k in kernels]


# ---------------------------------------------------------------------------
# The one-electron derivative-matrix ladder (hessian.kernel_ip1e, #687)
# ---------------------------------------------------------------------------


def ip_one_e_classes(lmax: int) -> list[tuple[int, int]]:
    """Every pair class `(la, lb)`, `la <= lb <= lmax`, over
    `0..IP_ONE_E_L_MAX`."""
    if type(lmax) is not int or not 0 <= lmax <= IP_ONE_E_L_MAX:
        raise ValueError(f"--ip-one-e-l {lmax!r} is outside "
                         f"0..{IP_ONE_E_L_MAX}")
    return [(la, lb) for la in range(lmax + 1) for lb in range(la, lmax + 1)]


def generate_ip_one_e(backend: str, arch: Arch, out: Path,
                      lmax: int) -> list[Path]:
    """Emit `ips_`, `ipt_`, `ipv_` and `iprv_{la}{lb}` for every pair class
    through `lmax` into `out`; return the paths."""
    kernels = [build_ip1e_kernel((t, *c, form))
               for c in ip_one_e_classes(lmax) for t, form in IP1E]
    out.mkdir(parents=True, exist_ok=True)
    return [_write(backend, arch, out, k) for k in kernels]


# ---------------------------------------------------------------------------
# The HGP one-electron ladder
# ---------------------------------------------------------------------------


def hgp_one_e_classes(lmax: int) -> list[tuple[int, int]]:
    """Every pair class `(la, lb)`, `la <= lb <= lmax`, over
    `0..HGP_ONE_E_L_MAX` (the HGP one-electron kernels are s and p only)."""
    if type(lmax) is not int or not 0 <= lmax <= HGP_ONE_E_L_MAX:
        raise ValueError(f"--hgp-one-e-l {lmax!r} is outside "
                         f"0..{HGP_ONE_E_L_MAX}: the HGP one-electron "
                         "kernels are built for s and p shells only")
    return pair_classes(lmax)


def hgp_one_e_kernels(lmax: int) -> list[Kernel]:
    """`hs_`, `ht_`, `hv_`, `hmu_{la}{lb}` for every class through `lmax`,
    class-major."""
    return [build_hgp_kernel((t, la, lb)) for la, lb in hgp_one_e_classes(lmax)
            for t in HGP_ONE_E_TARGETS]


def generate_hgp_one_e(backend: str, arch: Arch, out: Path,
                       lmax: int) -> list[Path]:
    """Emit the HGP `S`, `T`, `V` and dipole unit of every pair class
    through `lmax` into `out`; return the paths."""
    kernels = hgp_one_e_kernels(lmax)
    out.mkdir(parents=True, exist_ok=True)
    return [_write(backend, arch, out, k) for k in kernels]


def hgp_mu_classes(lmax: int) -> list[tuple[int, int]]:
    """Every pair class `(la, lb)`, `la <= lb <= lmax`, over
    `0..HGP_MU_L_MAX` (the HGP moments are built and checked through f)."""
    if type(lmax) is not int or not 0 <= lmax <= HGP_MU_L_MAX:
        raise ValueError(f"--hgp-mu-l {lmax!r} is outside "
                         f"0..{HGP_MU_L_MAX}: the HGP dipole and quadrupole "
                         "kernels are built for shells through f only")
    return pair_classes(lmax)


def hgp_mu_kernels(lmax: int) -> list[Kernel]:
    """`hmu_`, `hquad_{la}{lb}` for every class through `lmax`,
    class-major."""
    return [build_hgp_kernel((t, la, lb)) for la, lb in hgp_mu_classes(lmax)
            for t in HGP_MU_TARGETS]


def generate_hgp_mu(backend: str, arch: Arch, out: Path,
                    lmax: int) -> list[Path]:
    """Emit the HGP dipole and quadrupole unit of every pair class through
    `lmax` into `out`; return the paths."""
    kernels = hgp_mu_kernels(lmax)
    out.mkdir(parents=True, exist_ok=True)
    return [_write(backend, arch, out, k) for k in kernels]


# ---------------------------------------------------------------------------
# The HGP one-electron gradient ladder
# ---------------------------------------------------------------------------


def hgp_grad_classes(lmax: int) -> list[tuple[int, int]]:
    """Every pair class `(la, lb)`, `la <= lb <= lmax`, over
    `0..HGP_GRAD_L_MAX` (the HGP gradients are built through f)."""
    if type(lmax) is not int or not 0 <= lmax <= HGP_GRAD_L_MAX:
        raise ValueError(f"--hgp-grad-l {lmax!r} is outside "
                         f"0..{HGP_GRAD_L_MAX}: the HGP gradient "
                         "kernels are built for shells through f only")
    return pair_classes(lmax)


def hgp_grad_kernels(lmax: int) -> list[Kernel]:
    """`hgt_{la}{lb}`, `hgs_{la}{lb}`, `ghv_{la}{lb}`, `hgmu_{la}{lb}` and
    `hgquad_{la}{lb}` for every class through `lmax`, class-major."""
    return [build((la, lb)) for la, lb in hgp_grad_classes(lmax)
            for build in (build_hgt_kernel, build_hgs_kernel,
                          build_ghv_kernel, build_hgmu_kernel,
                          build_hgquad_kernel)]


def generate_hgp_grad(backend: str, arch: Arch, out: Path,
                      lmax: int) -> list[Path]:
    """Emit the HGP kinetic, overlap, nuclear-attraction, dipole and
    quadrupole gradient units of every pair class through `lmax` into `out`; return
    the paths."""
    kernels = hgp_grad_kernels(lmax)
    out.mkdir(parents=True, exist_ok=True)
    return [_write(backend, arch, out, k) for k in kernels]


# ---------------------------------------------------------------------------
# The Rys one-electron gradient ladder (gradient.kernel_rys_grad)
# ---------------------------------------------------------------------------


def rys_grad_classes(lmax: int) -> list[tuple[int, int]]:
    """Every pair class `(la, lb)`, `la <= lb <= lmax`, over
    `0..RYS_GRAD_L_MAX` (the Rys gradients are built through f)."""
    if type(lmax) is not int or not 0 <= lmax <= RYS_GRAD_L_MAX:
        raise ValueError(f"--rys-grad-l {lmax!r} is outside "
                         f"0..{RYS_GRAD_L_MAX}: the Rys one-electron "
                         "gradient kernels are built for shells through f "
                         "only")
    return pair_classes(lmax)


def rys_grad_kernels(lmax: int) -> list[Kernel]:
    """`rgs_`, `rgt_`, `rgv_{la}{lb}` for every class through `lmax`,
    class-major."""
    return [build_rys_grad_kernel((t, la, lb))
            for la, lb in rys_grad_classes(lmax) for t in RYS_GRAD_TARGETS]


def generate_rys_grad(backend: str, arch: Arch, out: Path,
                      lmax: int) -> list[Path]:
    """Emit the Rys `S`, `T`, `V` gradient units of every pair class through
    `lmax` into `out`; return the paths."""
    kernels = rys_grad_kernels(lmax)
    out.mkdir(parents=True, exist_ok=True)
    return [_write(backend, arch, out, k) for k in kernels]


# ---------------------------------------------------------------------------
# The HGP moment-Hessian ladder (hessian.kernel_hd2mu)
# ---------------------------------------------------------------------------


def hgp_hess_mu_classes(lmax: int) -> list[tuple[int, int]]:
    """Every pair class `(la, lb)`, `la <= lb <= lmax`, over
    `0..HGP_HESS_MU_L_MAX`."""
    if type(lmax) is not int or not 0 <= lmax <= HGP_HESS_MU_L_MAX:
        raise ValueError(f"--hgp-hess-mu-l {lmax!r} is outside "
                         f"0..{HGP_HESS_MU_L_MAX}: the HGP moment Hessian "
                         "kernels are built for shells through f only")
    return pair_classes(lmax)


def hgp_hess_mu_kernels(lmax: int) -> list[Kernel]:
    """`hd2mu_`, `hd2quad_{la}{lb}` for every class through `lmax`,
    class-major."""
    return [build_hd2mu_kernel((t, la, lb))
            for la, lb in hgp_hess_mu_classes(lmax) for t in HESSIAN_MOMENTS]


def generate_hgp_hess_mu(backend: str, arch: Arch, out: Path,
                         lmax: int) -> list[Path]:
    """Emit the HGP dipole and quadrupole d2 units of every pair class
    through `lmax` into `out`; return the paths."""
    kernels = hgp_hess_mu_kernels(lmax)
    out.mkdir(parents=True, exist_ok=True)
    return [_write(backend, arch, out, k) for k in kernels]


# ---------------------------------------------------------------------------
# The HGP one-electron Hessian ladder (hessian.kernel_hgd2)
# ---------------------------------------------------------------------------


def hgp_hess_classes(lmax: int) -> list[tuple[int, int]]:
    """Every pair class `(la, lb)`, `la <= lb <= lmax`, over
    `0..HGP_HESS_L_MAX` (the HGP one-electron Hessians are built through
    (ff))."""
    if type(lmax) is not int or not 0 <= lmax <= HGP_HESS_L_MAX:
        raise ValueError(f"--hgp-hess-l {lmax!r} is outside "
                         f"0..{HGP_HESS_L_MAX}: the HGP one-electron "
                         "Hessian kernels are built for shells through f "
                         "only")
    return pair_classes(lmax)


def hgp_hess_kernels(lmax: int) -> list[Kernel]:
    """`hgd2s_`, `hgd2t_`, `hgd2v_{la}{lb}` for every class through `lmax`,
    class-major."""
    return [build_hgd2_kernel((t, la, lb))
            for la, lb in hgp_hess_classes(lmax) for t in HGD2_TARGETS]


def generate_hgp_hess(backend: str, arch: Arch, out: Path,
                      lmax: int) -> list[Path]:
    """Emit the HGP `S`, `T`, `V` Hessian units of every pair class through
    `lmax` into `out`; return the paths."""
    kernels = hgp_hess_kernels(lmax)
    out.mkdir(parents=True, exist_ok=True)
    return [_write(backend, arch, out, k) for k in kernels]


# ---------------------------------------------------------------------------
# The Rys one-electron ladder
# ---------------------------------------------------------------------------


def rys_one_e_classes(lmax: int) -> list[tuple[int, int]]:
    """Every pair class `(la, lb)`, `la <= lb <= lmax`, over
    `0..RYS_ONE_E_L_MAX` (the Rys one-electron kernels are built through
    (ff))."""
    if type(lmax) is not int or not 0 <= lmax <= RYS_ONE_E_L_MAX:
        raise ValueError(f"--rys-one-e-l {lmax!r} is outside "
                         f"0..{RYS_ONE_E_L_MAX}: the Rys one-electron "
                         "kernels are built for shells through f only")
    return pair_classes(lmax)


def rys_one_e_kernels(lmax: int) -> list[Kernel]:
    """`rs_`, `rt_`, `rv_`, `rmu_{la}{lb}` for every class through `lmax`,
    class-major."""
    return [build_rys_kernel((t, la, lb)) for la, lb in rys_one_e_classes(lmax)
            for t in RYS_ONE_E_TARGETS]


def generate_rys_one_e(backend: str, arch: Arch, out: Path,
                       lmax: int) -> list[Path]:
    """Emit the Rys `S`, `T`, `V` and dipole unit of every pair class through `lmax`
    into `out`; return the paths."""
    kernels = rys_one_e_kernels(lmax)
    out.mkdir(parents=True, exist_ok=True)
    return [_write(backend, arch, out, k) for k in kernels]


def rys_quad_classes(lmax: int) -> list[tuple[int, int]]:
    """Every pair class `(la, lb)`, `la <= lb <= lmax`, over
    `0..RYS_QUAD_L_MAX` (the Rys quadrupole is built through (ff))."""
    if type(lmax) is not int or not 0 <= lmax <= RYS_QUAD_L_MAX:
        raise ValueError(f"--rys-quad-l {lmax!r} is outside "
                         f"0..{RYS_QUAD_L_MAX}: the Rys quadrupole kernels "
                         "are built for shells through f only")
    return pair_classes(lmax)


def rys_quad_kernels(lmax: int) -> list[Kernel]:
    """`rquad_{la}{lb}` for every class through `lmax`."""
    return [build_rys_kernel((Target.QUADRUPOLE, la, lb))
            for la, lb in rys_quad_classes(lmax)]


def generate_rys_quad(backend: str, arch: Arch, out: Path,
                      lmax: int) -> list[Path]:
    """Emit the Rys quadrupole unit of every pair class through `lmax` into
    `out`; return the paths."""
    kernels = rys_quad_kernels(lmax)
    out.mkdir(parents=True, exist_ok=True)
    return [_write(backend, arch, out, k) for k in kernels]


# ---------------------------------------------------------------------------
# The Fock path (#287)
# ---------------------------------------------------------------------------


def fock_classes(lmax: int) -> list[Am]:
    """Every ladder class (`FOCK_CLASSES`) whose shells are all `l <=
    lmax`, in ladder order."""
    if type(lmax) is not int or not 0 <= lmax <= FOCK_L_MAX:
        raise ValueError(f"--fock-l {lmax!r} is outside 0..{FOCK_L_MAX}")
    return [c for c in FOCK_CLASSES if max(c) <= lmax]


def fock_selection(lmax: int | None, classes: Sequence[Sequence[int]] = ()
                   ) -> list[Am]:
    """The union of `--fock-l lmax` and the `--fock-class` list, in ladder
    order; a named class off the ladder raises `ValueError`."""
    chosen = set(fock_classes(lmax)) if lmax is not None else set()
    for c in classes:
        c = tuple(c)
        if c not in FOCK_CLASSES:
            raise ValueError(
                f"--fock-class {' '.join(map(str, c))} is not on milestone "
                "12's ladder: AO order, each shell l <= 2, canonical la <= lb, "
                "lc <= ld and bra pair <= ket pair")
        chosen.add(c)
    return [c for c in FOCK_CLASSES if c in chosen]


def generate_fock(backend: str, arch: Arch, out: Path,
                  classes: Sequence[Am], *, rys: bool = False) -> list[Path]:
    """Emit the fused Fock unit `f_{la}{lb}{lc}{ld}` of every class into
    `out` -- or, with `rys`, its Rys twin `fr_{la}{lb}{lc}{ld}`; return the
    paths."""
    out.mkdir(parents=True, exist_ok=True)
    build = build_frys_kernel if rys else build_f_kernel
    return [_write(backend, arch, out, build(tuple(c))) for c in classes]


# ---------------------------------------------------------------------------
# The HGP split J / K path (#407)
# ---------------------------------------------------------------------------

# target -> (its key, its builder, its unit name, the class it builds):
# `kernel_hj` / `kernel_hk`'s entry points, nothing behind them (#292's
# rule: the orbits are read through `built_class`, never `hgp.orbits`).
HGP_TARGETS: dict[str, tuple[Callable[..., Spec], Callable[[Spec], Kernel],
                             Callable[[Spec], str], Callable[[Spec], Am]]] = {
    "j": (hj_class_spec, build_hj_kernel, hj_name, hj_built_class),
    "k": (hk_class_spec, build_hk_kernel, hk_name, hk_built_class),
}


def hgp_ordered_classes(lmax: int) -> list[Am]:
    """Every ORDERED class, each shell `l <= lmax`, lexicographic; any
    `lmax >= 0` (the builders are arbitrary-l). Builds nothing."""
    if type(lmax) is not int or lmax < 0:
        raise ValueError(f"--hgp-j-l / --hgp-k-l {lmax!r} is not an int >= 0")
    r = range(lmax + 1)
    return [(a, b, c, d) for a in r for b in r for c in r for d in r]


def _hgp_check(cls: Sequence[int]) -> Am:
    cls = tuple(cls)
    if len(cls) != 4 or any(type(x) is not int or x < 0 for x in cls):
        raise ValueError(f"--hgp-class {' '.join(map(str, cls))} is not four "
                         "ints >= 0")
    return cls  # type: ignore[return-value]


def hgp_specs(target: str, classes: Sequence[Sequence[int]], *,
              ordered: bool = False) -> list[Spec]:
    """One `Spec` per UNIT the classes need on `target` (`"j"` or `"k"`),
    sorted by the class built, duplicates dropped. Canonical (`ordered`
    False): each class is mapped to its orbit's representative and the
    unit is built from the representative's own key, so two members of one
    orbit are one unit, spelled one way. Ordered: the class itself."""
    key, _, _, built = HGP_TARGETS[target]
    out: dict[Am, Spec] = {}
    for c in classes:
        rep = built(key(*_hgp_check(c), ordered=ordered))
        out.setdefault(rep, key(*rep, ordered=ordered))
    return [out[c] for c in sorted(out)]


def hgp_selection(j_l: int | None, k_l: int | None,
                  classes: Sequence[Sequence[int]] = (), *,
                  ordered: bool = False) -> list[Spec]:
    """The HGP path's units, J then K: `--hgp-j-l` / `--hgp-k-l`'s ladder
    on its own target, and each `--hgp-class` on BOTH targets (module
    docstring), the union per target. Raises `ValueError` on a bad class
    or LMAX."""
    named = [_hgp_check(c) for c in classes]
    specs: list[Spec] = []
    for target, lmax in (("j", j_l), ("k", k_l)):
        want = [*(hgp_ordered_classes(lmax) if lmax is not None else ()),
                *named]
        if want:
            specs += hgp_specs(target, want, ordered=ordered)
    return specs


RYS_J_LMAX = 2  # `--hgp-j-l` with `--rys`: rys.roots' N = 5 reaches (dd|dd)
RYS_K_LMAX = 2  # `--hgp-k-l` with `--rys`: the same rule, the same reach


def hgp_kernel(spec: Spec, *, rys: bool = False) -> Kernel:
    """The unit of one `hgp_specs` key, by its target's builder -- or, with
    `rys`, the key's Rys twin (`kernel_rj` for J, `kernel_rk` for K)."""
    target = "j" if spec.target is Target.J else "k"
    if rys:
        build = build_rj_kernel if target == "j" else build_rk_kernel
        return build(replace(spec, engine=Engine.RYS))
    return HGP_TARGETS[target][1](spec)


def generate_hgp(backend: str, arch: Arch, out: Path,
                 specs: Sequence[Spec], *, rys: bool = False) -> list[Path]:
    """Emit the HGP J / K unit of every key into `out` -- or, with `rys`,
    each key's Rys twin `rj_...` / `rk_...`; return the paths."""
    out.mkdir(parents=True, exist_ok=True)
    return [_write(backend, arch, out, hgp_kernel(s, rys=rys)) for s in specs]


# ---------------------------------------------------------------------------
# The lever ladders (#339): one builder per FAMILY, never per lever
# ---------------------------------------------------------------------------


def _pq_lever_specs(lever: str, Ls: Sequence[int]) -> list[Spec]:
    return [pq_spec(L, levers=(lever,)) for L in Ls]


def _k_lever_specs(lever: str, Ls: Sequence[int]) -> list[Spec]:
    return [replace(k_spec(L), levers=(lever,)) for L in Ls]


def _f_lever_specs(lever: str, lmax: int) -> list[Spec]:
    return [replace(f_class_spec(*c), levers=(lever,))
            for c in fock_classes(lmax)]


# family slot -> (the lever's specs from the flag's argument, the builder):
# `lever_ladder.FAMILIES`' keys exactly (test/test_lever_ladder.py)
# Each builder returns EVERY kernel of its one-batch cell: a lever may fan a
# class out into several (#341's K `split`, `_e{i}_{j}` element kernels).
LEVER_FAMILIES: dict[str, tuple[Callable[..., list[Spec]],
                                Callable[[Spec], Sequence[Kernel]]]] = {
    "j": (_pq_lever_specs, build_pq_kernels),
    "k": (_k_lever_specs, build_k_kernels),
    "f": (_f_lever_specs, lambda s: (build_f_kernel(s),)),
}


def lever_kernels(flag: LadderFlag, arg) -> list[Kernel]:
    """The units one lever flag writes: its family's specs with the lever,
    built (every kernel of each), each named `lever_ladder.unit_name` of its
    literal name. Raises `ValueError` for an argument or a (target, lever)
    the key refuses."""
    specs_of, build = LEVER_FAMILIES[flag.family.slot]
    return [replace(k, name=unit_name(k.name, s.kernel_body_levers()))
            for s in specs_of(flag.lever, arg) for k in build(s)]


def generate_levers(backend: str, arch: Arch, out: Path,
                    kernels: Sequence[Kernel]) -> list[Path]:
    """Emit each lever unit into `out`; return the paths."""
    out.mkdir(parents=True, exist_ok=True)
    return [_write(backend, arch, out, k) for k in kernels]


# ---------------------------------------------------------------------------
# The class selector (#89)
# ---------------------------------------------------------------------------


def class_spec(am: Am, n_batches: int = 1) -> Spec:
    """The real class `(la, lb | lc, ld)` as a generation key -- the key
    `eri.j_coulomb.drive.class_spec` builds (test_ao_j_ondevice.py pins them equal)."""
    return Spec(Operator.COULOMB, 0, tuple(am), Target.J, (), n_batches)


def classes_reached(shell_ls: Sequence[int]) -> list[Am]:
    """Every `(la, lb | lc, ld)` `eri.j_coulomb.j`'s unique sweep launches for a basis
    whose shells, in basis order, have angular momenta `shell_ls`: bra and
    ket shell pairs are `(a, b)` with `b <= a`, taken as `(l_a, l_b)`."""
    ams = sorted({(shell_ls[a], shell_ls[b]) for a in range(len(shell_ls))
                  for b in range(a + 1)})
    return [(*bra, *ket) for bra in ams for ket in ams]


def cell_dir(am: Am, n_batches: int) -> str:
    """The subdirectory one `(class, n_batches)` cell is written to."""
    return "c" + "_".join(map(str, am)) + f"_b{n_batches}"


def chain_kernels(am: Am, n_batches: int) -> list:
    """One class's chain in launch order: the ket pair class's `DQ`, the
    class's `[p|q]` batch kernels, the bra pair class's `JAB`. Raises
    `ValueError` when the plan refuses `n_batches`."""
    la, lb, lc, ld = am
    return [build_dq_kernel((lc, ld)), *build_pq_kernels(class_spec(am, n_batches)),
            build_jab_kernel((la, lb))]


def generate_classes(backend: str, arch: Arch, out: Path, classes: Sequence[Am],
                     batch_counts: Sequence[int], *, admitted_only: bool = False
                     ) -> tuple[dict[tuple[Am, int], list[Path]],
                                list[tuple[Am, int]]]:
    """The selector's writer: `{(am, n): [paths, in chain launch order]}`, and
    the `(am, n)` cells the plan refused (skipped only with `admitted_only`;
    otherwise a refusal raises `ValueError`)."""
    written: dict[tuple[Am, int], list[Path]] = {}
    refused: list[tuple[Am, int]] = []
    for am in classes:
        any_cell = False
        for n in batch_counts:
            try:
                kernels = chain_kernels(am, n)
            except ValueError as e:
                if not admitted_only:
                    raise ValueError(f"class {am} at n_batches = {n}: {e}") from e
                refused.append((am, n))
                continue
            d = out / cell_dir(am, n)
            d.mkdir(parents=True, exist_ok=True)
            paths = [_write(backend, arch, d, k) for k in kernels]
            (d / "order").write_text("".join(f"{p.name}\n" for p in paths))
            written[(am, n)] = paths
            any_cell = True
        if not any_cell:
            raise ValueError(f"class {am}: the plan admits none of n_batches "
                             f"{tuple(batch_counts)}")
    return written, refused


def _main_classes(args: argparse.Namespace, arch: Arch) -> int:
    classes: list[Am] = [tuple(c) for c in args.classes or []]
    if args.shell_ls:
        classes += classes_reached(args.shell_ls)
    classes = list(dict.fromkeys(classes))
    try:
        written, refused = generate_classes(
            args.backend, arch, args.out, classes, args.n_batches,
            admitted_only=args.admitted_only)
    except ValueError as e:
        print(f"emit: {e}", file=sys.stderr)
        return 2
    units = sum(len(v) for v in written.values())
    print(f"emit: {len(written)} (class, n_batches) cell(s), {units} "
          f"{args.backend} translation unit(s) for {arch.name} -> {args.out}")
    for (am, n), paths in written.items():
        print(f"   {cell_dir(am, n)}: " + " ".join(p.name for p in paths))
    for am, n in refused:
        print(f"   {cell_dir(am, n)}: refused by the plan, not written")
    return 0


def _main_hgp(args: argparse.Namespace, other_path: bool) -> int:
    """The HGP J / K path (#407; module docstring): refuses every other
    path's flag, then writes."""
    if (other_path or args.Ls is not None or args.pair_l is not None
            or args.one_e_l is not None or args.schwarz_l is not None
            or args.eri_l is not None
            or args.dense_eri_l is not None
            or args.sx_l is not None or args.metric_l is not None
            or args.eri3_l is not None or args.mu_l is not None
            or args.quad_l is not None
            or args.grad_l is not None or args.grad_k_l is not None
            or args.grad_k_sph_l is not None
            or args.grad_gather_l is not None
            or args.grad_j_b_l is not None or args.pq_split
            or args.grad_j_sph_l is not None
            or args.grad_mu_l is not None
            or args.grad_hk_l is not None
            or args.grad_f_l is not None
            or args.grad_rys_l is not None
            or args.grad_df_l is not None
            or args.grad_dfx_l is not None
            or args.hess_l is not None or args.hess_k_l is not None
            or args.hess_k_sph_l is not None
            or args.hess_kx_l is not None
            or args.sok_l is not None
            or args.rsok_l is not None
            or args.hsok_l is not None
            or args.jx_l is not None
            or args.soj_l is not None
            or args.hsoj_l is not None
            or args.rsoj_l is not None
            or args.hess_one_e_l is not None
            or args.hess_mu_l is not None
            or args.hess_hgp_l is not None
            or args.ip_one_e_l is not None
            or args.hess_metric_l is not None
            or args.ip_metric_l is not None
            or args.hess_eri3_l is not None
            or args.d3_eri3_l is not None or args.d4_eri3_l is not None
            or args.d3_jab_l is not None or args.d3_k_l is not None
            or args.hgp_one_e_l is not None
            or args.hgp_mu_l is not None
            or args.rys_one_e_l is not None
            or args.rys_quad_l is not None
            or args.rys_grad_l is not None
            or args.oct_l is not None
            or args.hgp_grad_l is not None
            or args.hgp_hess_mu_l is not None
            or args.hgp_hess_l is not None
            or _hgp_df(args)):
        print("emit: --hgp-j-l / --hgp-k-l / --hgp-class (and --ordered) is a "
              "separate path from --L / --pair-l / --one-e-l / --schwarz-l / --eri-l / "
              "--dense-eri-l / "
              "--sx-l / --metric-l / --eri3-l / --hgp-metric-l / "
              "--hgp-eri3-l / --hgp-grad-eri3-l / --hgp-grad-metric-l / "
              "--hgp-hess-eri3-l / --hgp-hess-metric-l / "
              "--rys-metric-l / --rys-eri3-l / "
              "--rys-grad-metric-l / --rys-grad-eri3-l / "
              "--mu-l / --quad-l / --grad-l / --grad-j-sph-l / "
              "--grad-mu-l / --grad-k-l / --grad-k-sph-l / "
              "--grad-gather-l / "
              "--grad-j-b-l / --pq-split / "
              "--grad-hk-l / "
              "--grad-f-l / "
              "--grad-rys-l / "
              "--grad-df-l / --grad-dfx-l / --hess-l / --jx-l / "
              "--soj-l / --hsoj-l / --rsoj-l / "
              "--hess-k-l / --hess-k-sph-l / --hess-kx-l / --sok-l / --hsok-l / "
              "--rsok-l / "
              "--hess-one-e-l / --ip-one-e-l / --hess-metric-l / --hess-hgp-l / "
              "--ip-metric-l / "
              "--hess-eri3-l / --d3-eri3-l / --d4-eri3-l / "
              "--d3-jab-l / --d3-k-l / "
              "--hgp-one-e-l / --hgp-mu-l / --rys-one-e-l / --rys-quad-l / "
              "--rys-grad-l / "
              "--oct-l / "
              "--hgp-grad-l / --hgp-hess-mu-l / --hgp-hess-l / "
              "--class / "
              "--shell-ls / "
              "--fock-l / --fock-class and every lever flag; give one",
              file=sys.stderr)
        return 2
    if args.n_batches != [1] or args.admitted_only:
        print("emit: an HGP J / K class is one batch (kernel_hj / kernel_hk: "
              "no Hermite targets to batch); --n-batches / --admitted-only "
              "belong to --class or --shell-ls", file=sys.stderr)
        return 2
    for flag, v in (("--hgp-j-l", args.hgp_j_l), ("--hgp-k-l", args.hgp_k_l)):
        if v is not None and v < 0:
            print(f"emit: {flag} {v} is negative; LMAX bounds each shell's "
                  "l, any value >= 0", file=sys.stderr)
            return 2
    for flag, v, cap in (("--hgp-j-l", args.hgp_j_l, RYS_J_LMAX),
                         ("--hgp-k-l", args.hgp_k_l, RYS_K_LMAX)):
        if args.rys and v is not None and v > cap:
            print(f"emit: {flag} {v} with --rys: the Rys rule stops at "
                  f"N = 5, (dd|dd); LMAX is 0..{cap}", file=sys.stderr)
            return 2
    try:
        arch = resolve_arch(args.backend, args.arch)
        specs = hgp_selection(args.hgp_j_l, args.hgp_k_l,
                              args.hgp_classes or (), ordered=args.ordered)
        if args.rys:
            for s in specs:
                hgp_kernel(s, rys=True)  # the reach refused before writing
    except ValueError as e:
        print(f"emit: {e}", file=sys.stderr)
        return 2
    written = generate_hgp(args.backend, arch, args.out, specs, rys=args.rys)
    mode = "ordered" if args.ordered else "canonical"
    what = "Rys J / K" if args.rys else "HGP J / K"
    print(f"emit: {len(written)} {args.backend} {what} ({mode}) "
          f"translation unit(s) for {arch.name} -> {args.out}")
    for p in written:
        print(f"   {p.name}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    env = os.environ
    ap = argparse.ArgumentParser(prog="python -m felizjueves.emit",
                                 description=__doc__.split("\n\n")[0])
    ap.add_argument("--backend", choices=sorted(BACKENDS),
                    default=env.get("KERNEL_TIER_BACKEND") or None)
    ap.add_argument("--arch", default=env.get("KERNEL_TIER_ARCH") or None)
    ap.add_argument("--out", type=Path, default=env.get("KERNEL_TIER_OUT") or None)
    ap.add_argument("--L", dest="Ls", type=int, nargs="+", default=None)
    ap.add_argument("--pair-l", dest="pair_l", type=int, default=None,
                    metavar="LMAX")
    ap.add_argument("--one-e-l", dest="one_e_l", type=int, nargs="?",
                    const=DEFAULT_ONE_E_L, default=None, metavar="LMAX")
    ap.add_argument("--schwarz-l", dest="schwarz_l", type=int, nargs="?",
                    const=DEFAULT_SCHWARZ_L, default=None, metavar="LMAX")
    ap.add_argument("--eri-l", dest="eri_l", type=int, nargs="?",
                    const=DEFAULT_ERI_L, default=None, metavar="LMAX")
    ap.add_argument("--eri-spherical", dest="eri_spherical",
                    action="store_true",
                    help="beside each --eri-l class, also emit its "
                    "spherical twin (seri_)")
    ap.add_argument("--dense-eri-l", dest="dense_eri_l", type=int,
                    nargs="?", const=DEFAULT_DENSE_ERI_L, default=None,
                    metavar="LMAX")
    ap.add_argument("--sx-l", dest="sx_l", type=int, nargs="?",
                    const=DEFAULT_SX_L, default=None, metavar="LMAX")
    ap.add_argument("--metric-l", dest="metric_l", type=int, nargs="?",
                    const=DEFAULT_METRIC_L, default=None, metavar="LMAX")
    ap.add_argument("--eri3-l", dest="eri3_l", type=int, nargs="?",
                    const=DEFAULT_ERI3_L, default=None, metavar="LMAX")
    ap.add_argument("--f12", dest="f12", nargs="*", choices=F12_CHOICES,
                    default=None, metavar="OP",
                    help="beside each --metric-l / --eri3-l class, also "
                    "emit its F12 twins (#815): OP among yukawa slater, "
                    "both when bare; (mn|P) in every d0 mode (eri3_, "
                    "peri3_, speri3_, ssperi3_)")
    ap.add_argument("--hgp-metric-l", dest="hgp_metric_l", type=int,
                    nargs="?", const=DEFAULT_HGP_DF_L, default=None,
                    metavar="LMAX")
    ap.add_argument("--hgp-eri3-l", dest="hgp_eri3_l", type=int, nargs="?",
                    const=DEFAULT_HGP_DF_L, default=None, metavar="LMAX")
    ap.add_argument("--hgp-grad-eri3-l", dest="hgp_grad_eri3_l", type=int,
                    nargs="?", const=DEFAULT_HGP_DF_L, default=None,
                    metavar="LMAX")
    ap.add_argument("--hgp-grad-metric-l", dest="hgp_grad_metric_l",
                    type=int, nargs="?", const=DEFAULT_HGP_DF_L, default=None,
                    metavar="LMAX")
    ap.add_argument("--hgp-hess-eri3-l", dest="hgp_hess_eri3_l", type=int,
                    nargs="?", const=DEFAULT_HGP_DF_L, default=None,
                    metavar="LMAX")
    ap.add_argument("--hgp-hess-metric-l", dest="hgp_hess_metric_l",
                    type=int, nargs="?", const=DEFAULT_HGP_DF_L, default=None,
                    metavar="LMAX")
    ap.add_argument("--rys-metric-l", dest="rys_metric_l", type=int,
                    nargs="?", const=DEFAULT_RYS_METRIC_L, default=None,
                    metavar="LMAX")
    ap.add_argument("--rys-eri3-l", dest="rys_eri3_l", type=int, nargs="?",
                    const=DEFAULT_ERI3_L, default=None, metavar="LMAX")
    ap.add_argument("--rys-grad-metric-l", dest="rys_grad_metric_l",
                    type=int, nargs="?", const=DEFAULT_RYS_GRAD_METRIC_L,
                    default=None, metavar="LMAX")
    ap.add_argument("--rys-grad-eri3-l", dest="rys_grad_eri3_l", type=int,
                    nargs="?", const=DEFAULT_RYS_GRAD_ERI3_L, default=None,
                    metavar="LMAX")
    ap.add_argument("--mu-l", dest="mu_l", type=int, nargs="?",
                    const=DEFAULT_MU_L, default=None, metavar="LMAX")
    ap.add_argument("--quad-l", dest="quad_l", type=int, nargs="?",
                    const=DEFAULT_QUAD_L, default=None, metavar="LMAX")
    ap.add_argument("--oct-l", dest="oct_l", type=int, nargs="?",
                    const=DEFAULT_OCT_L, default=None, metavar="LMAX")
    ap.add_argument("--grad-l", dest="grad_l", type=int, nargs="?",
                    const=DEFAULT_GRAD_L, default=None, metavar="LMAX")
    ap.add_argument("--grad-j-sph-l", dest="grad_j_sph_l", type=int,
                    nargs="?", const=DEFAULT_GRAD_J_SPH_L, default=None,
                    metavar="LMAX")
    ap.add_argument("--grad-j-max-dens", dest="grad_j_max_dens", type=int,
                    default=None, metavar="N")
    ap.add_argument("--grad-mu-l", dest="grad_mu_l", type=int, nargs="?",
                    const=DEFAULT_GRAD_MU_L, default=None, metavar="LMAX")
    ap.add_argument("--grad-df-l", dest="grad_df_l", type=int, nargs="?",
                    const=DEFAULT_GRAD_DF_L, default=None, metavar="LMAX")
    ap.add_argument("--grad-df-aux-l", dest="grad_df_aux_l", type=int,
                    nargs="?", const=DEFAULT_GRAD_DF_AUX_L, default=None,
                    metavar="AUXMAX")
    ap.add_argument("--grad-dfx-l", dest="grad_dfx_l", type=int, nargs="?",
                    const=DEFAULT_GRAD_DF_L, default=None, metavar="LMAX")
    ap.add_argument("--grad-dfx-aux-l", dest="grad_dfx_aux_l", type=int,
                    nargs="?", const=DEFAULT_GRAD_DF_AUX_L, default=None,
                    metavar="AUXMAX")
    ap.add_argument("--so-eri3-l", dest="so_eri3_l", type=int, nargs="?",
                    const=DEFAULT_SO_ERI3_L, default=None, metavar="LMAX")
    ap.add_argument("--hgp-so-eri3-l", dest="hgp_so_eri3_l", type=int,
                    nargs="?", const=DEFAULT_HGP_SO_ERI3_L, default=None,
                    metavar="LMAX")
    ap.add_argument("--rys-so-eri3-l", dest="rys_so_eri3_l", type=int,
                    nargs="?", const=DEFAULT_RYS_SO_ERI3_L, default=None,
                    metavar="LMAX")
    ap.add_argument("--grad-k-l", dest="grad_k_l", type=int, nargs="?",
                    const=DEFAULT_GRAD_K_L, default=None, metavar="LMAX")
    ap.add_argument("--grad-k-sph-l", dest="grad_k_sph_l", type=int,
                    nargs="?", const=DEFAULT_GRAD_K_SPH_L, default=None,
                    metavar="LMAX")
    ap.add_argument("--grad-gather-l", dest="grad_gather_l", type=int,
                    nargs="?", const=DEFAULT_GRAD_GATHER_L, default=None,
                    metavar="LMAX")
    ap.add_argument("--grad-j-b-l", dest="grad_j_b_l", type=int,
                    nargs="?", const=DEFAULT_GRAD_GATHER_L, default=None,
                    metavar="LMAX")
    ap.add_argument("--pq-split", dest="pq_split", action="store_true")
    ap.add_argument("--grad-hk-l", dest="grad_hk_l", type=int, nargs="?",
                    const=DEFAULT_GRAD_HK_L, default=None, metavar="LMAX")
    ap.add_argument("--grad-f-l", dest="grad_f_l", type=int, nargs="?",
                    const=DEFAULT_GRAD_F_L, default=None, metavar="LMAX")
    ap.add_argument("--grad-rys-l", dest="grad_rys_l", type=int, nargs="?",
                    const=DEFAULT_GRAD_RYS_L, default=None, metavar="LMAX")
    ap.add_argument("--hess-l", dest="hess_l", type=int, nargs="?",
                    const=DEFAULT_HESS_L, default=None, metavar="LMAX")
    ap.add_argument("--jx-l", dest="jx_l", type=int, nargs="?",
                    const=DEFAULT_JX_L, default=None, metavar="LMAX")
    ap.add_argument("--soj-l", dest="soj_l", type=int, nargs="?",
                    const=DEFAULT_SOJ_L, default=None, metavar="LMAX")
    ap.add_argument("--hsoj-l", dest="hsoj_l", type=int, nargs="?",
                    const=DEFAULT_HSOJ_L, default=None, metavar="LMAX")
    ap.add_argument("--rsoj-l", dest="rsoj_l", type=int, nargs="?",
                    const=DEFAULT_RSOJ_L, default=None, metavar="LMAX")
    ap.add_argument("--hess-k-l", dest="hess_k_l", type=int, nargs="?",
                    const=DEFAULT_HESS_K_L, default=None, metavar="LMAX")
    ap.add_argument("--hess-k-sph-l", dest="hess_k_sph_l", type=int,
                    nargs="?", const=DEFAULT_HESS_K_SPH_L, default=None,
                    metavar="LMAX")
    ap.add_argument("--hess-kx-l", dest="hess_kx_l", type=int, nargs="?",
                    const=DEFAULT_HESS_KX_L, default=None, metavar="LMAX")
    ap.add_argument("--sok-l", dest="sok_l", type=int, nargs="?",
                    const=DEFAULT_SOK_L, default=None, metavar="LMAX")
    ap.add_argument("--rsok-l", dest="rsok_l", type=int, nargs="?",
                    const=DEFAULT_RSOK_L, default=None, metavar="LMAX")
    ap.add_argument("--hsok-l", dest="hsok_l", type=int, nargs="?",
                    const=DEFAULT_HSOK_L, default=None, metavar="LMAX")
    ap.add_argument("--hess-one-e-l", dest="hess_one_e_l", type=int,
                    nargs="?", const=DEFAULT_HESS_ONE_E_L, default=None,
                    metavar="LMAX")
    ap.add_argument("--hess-mu-l", dest="hess_mu_l", type=int, nargs="?",
                    const=DEFAULT_HESS_MU_L, default=None, metavar="LMAX")
    ap.add_argument("--hess-hgp-l", dest="hess_hgp_l", type=int, nargs="?",
                    const=DEFAULT_HESS_HGP_L, default=None, metavar="LMAX",
                    help="also emit the HGP two-electron Hessians d2f_, "
                    "d2hj_, d2hk_ of every F ladder class with each l <= "
                    f"LMAX ({DEFAULT_HESS_HGP_L} if bare, at most "
                    f"{HESS_HGP_L_MAX}); never in the default")
    ap.add_argument("--ip-one-e-l", dest="ip_one_e_l", type=int, nargs="?",
                    const=DEFAULT_IP_ONE_E_L, default=None, metavar="LMAX")
    ap.add_argument("--hess-eri3-l", dest="hess_eri3_l", type=int,
                    nargs="?", const=DEFAULT_HESS_ERI3_L, default=None,
                    metavar="LMAX")
    ap.add_argument("--hess-eri3-aux-l", dest="hess_eri3_aux_l", type=int,
                    nargs="?", const=DEFAULT_HESS_ERI3_AUX_L, default=None,
                    metavar="AUXMAX")
    for order in (3, 4):
        ap.add_argument(f"--d{order}-eri3-l", dest=f"d{order}_eri3_l",
                        type=int, nargs="?", const=DEFAULT_DN_ERI3_L,
                        default=None, metavar="LMAX")
    ap.add_argument("--d3-jab-l", dest="d3_jab_l", type=int, nargs="?",
                    const=DEFAULT_D3_JAB_L, default=None, metavar="LMAX")
    ap.add_argument("--d3-k-l", dest="d3_k_l", type=int, nargs="?",
                    const=DEFAULT_D3_K_L, default=None, metavar="LMAX")
    ap.add_argument("--dn-eri3-aux-l", dest="dn_eri3_aux_l", type=int,
                    nargs="?", const=DEFAULT_DN_ERI3_AUX_L, default=None,
                    metavar="AUXMAX")
    ap.add_argument("--eri3-deriv-spherical", dest="eri3_deriv_spherical",
                    action="store_true",
                    help="beside each (mn|P) derivative unit of "
                    "--grad-df-l, --grad-dfx-l, --hess-eri3-l, --d3-eri3-l "
                    "and --d4-eri3-l, also emit its fully spherical twin "
                    "(ssgeri3_, ssxeri3_, ssd2eri3_, ssd3eri3_, ssd4eri3_)")
    ap.add_argument("--hess-metric-l", dest="hess_metric_l", type=int,
                    nargs="?", const=DEFAULT_HESS_METRIC_L, default=None,
                    metavar="AUXMAX")
    ap.add_argument("--ip-metric-l", dest="ip_metric_l", type=int,
                    nargs="?", const=DEFAULT_IP_METRIC_L, default=None,
                    metavar="LMAX")
    ap.add_argument("--hgp-one-e-l", dest="hgp_one_e_l", type=int, nargs="?",
                    const=DEFAULT_HGP_ONE_E_L, default=None, metavar="LMAX")
    ap.add_argument("--hgp-mu-l", dest="hgp_mu_l", type=int, nargs="?",
                    const=DEFAULT_HGP_MU_L, default=None, metavar="LMAX")
    ap.add_argument("--rys-one-e-l", dest="rys_one_e_l", type=int, nargs="?",
                    const=DEFAULT_RYS_ONE_E_L, default=None, metavar="LMAX")
    ap.add_argument("--rys-quad-l", dest="rys_quad_l", type=int, nargs="?",
                    const=DEFAULT_RYS_QUAD_L, default=None, metavar="LMAX")
    ap.add_argument("--rys-grad-l", dest="rys_grad_l", type=int, nargs="?",
                    const=DEFAULT_RYS_GRAD_L, default=None, metavar="LMAX")
    ap.add_argument("--hgp-grad-l", dest="hgp_grad_l", type=int, nargs="?",
                    const=DEFAULT_HGP_GRAD_L, default=None, metavar="LMAX")
    ap.add_argument("--hgp-hess-mu-l", dest="hgp_hess_mu_l", type=int,
                    nargs="?", const=DEFAULT_HGP_HESS_MU_L, default=None,
                    metavar="LMAX")
    ap.add_argument("--hgp-hess-l", dest="hgp_hess_l", type=int, nargs="?",
                    const=DEFAULT_HGP_HESS_L, default=None, metavar="LMAX")
    ap.add_argument("--fock-l", dest="fock_l", type=int, default=None,
                    metavar="LMAX")
    ap.add_argument("--fock-class", dest="fock_classes", type=int, nargs=4,
                    action="append", metavar=("LA", "LB", "LC", "LD"))
    ap.add_argument("--rys", action="store_true")
    ap.add_argument("--hgp-j-l", dest="hgp_j_l", type=int, default=None,
                    metavar="LMAX")
    ap.add_argument("--hgp-k-l", dest="hgp_k_l", type=int, default=None,
                    metavar="LMAX")
    ap.add_argument("--hgp-class", dest="hgp_classes", type=int, nargs=4,
                    action="append", metavar=("L0", "L1", "L2", "L3"))
    ap.add_argument("--ordered", action="store_true")
    ap.add_argument("--class", dest="classes", type=int, nargs=4, action="append",
                    metavar=("LA", "LB", "LC", "LD"))
    ap.add_argument("--shell-ls", type=int, nargs="+", default=None)
    ap.add_argument("--n-batches", type=int, nargs="+", default=[1])
    ap.add_argument("--admitted-only", action="store_true")
    lever_flags = flags()  # #339: the registry, read now
    for lf in lever_flags:
        many = lf.family.metavar == "L"
        ap.add_argument(lf.flag, dest=lf.dest, type=int,
                        nargs="+" if many else None, default=None,
                        metavar=lf.family.metavar, help=lf.family.what)
    try:
        args = ap.parse_args(argv)
    except SystemExit as e:
        return 0 if e.code == 0 else 2
    given = [(lf, getattr(args, lf.dest)) for lf in lever_flags
             if getattr(args, lf.dest) is not None]
    ladder_levers = [(lf, a) for lf, a in given if lf.family.path == LADDER]
    fock_levers = [(lf, a) for lf, a in given if lf.family.path == FOCK]
    if args.backend is None or args.out is None:
        print("emit: --backend and --out are required (or KERNEL_TIER_BACKEND / "
              "KERNEL_TIER_OUT)", file=sys.stderr)
        return 2
    selector = bool(args.classes or args.shell_ls)
    fock = (args.fock_l is not None or bool(args.fock_classes)
            or bool(fock_levers))
    hgp = (args.hgp_j_l is not None or args.hgp_k_l is not None
           or bool(args.hgp_classes))
    if args.ordered and not hgp:
        print("emit: --ordered is the HGP J / K path's class mode; it needs "
              "--hgp-j-l, --hgp-k-l or --hgp-class", file=sys.stderr)
        return 2
    if args.rys and (not (args.fock_l is not None or args.fock_classes
                          or hgp) or fock_levers):
        print("emit: --rys is the fused F path's or the split J / K path's "
              "engine: it needs --fock-l / --fock-class or --hgp-j-l / "
              "--hgp-k-l / --hgp-class, and takes no F lever flag (the f.rys "
              "slot admits none)", file=sys.stderr)
        return 2
    if hgp:
        return _main_hgp(args, bool(given or selector or fock))
    if fock and (selector or args.Ls is not None or args.pair_l is not None
                 or args.one_e_l is not None or args.schwarz_l is not None
            or args.eri_l is not None
            or args.dense_eri_l is not None
                 or args.sx_l is not None or args.metric_l is not None
                 or args.eri3_l is not None or args.mu_l is not None
            or args.quad_l is not None
            or args.grad_l is not None or args.grad_k_l is not None
            or args.grad_k_sph_l is not None
            or args.grad_gather_l is not None
            or args.grad_j_b_l is not None or args.pq_split
            or args.grad_j_sph_l is not None
            or args.grad_mu_l is not None
            or args.grad_hk_l is not None
            or args.grad_f_l is not None
            or args.grad_rys_l is not None
            or args.grad_df_l is not None
            or args.grad_dfx_l is not None
            or args.hess_l is not None or args.hess_k_l is not None
            or args.hess_k_sph_l is not None
            or args.hess_kx_l is not None
            or args.sok_l is not None
            or args.rsok_l is not None
            or args.hsok_l is not None
            or args.jx_l is not None
            or args.soj_l is not None
            or args.hsoj_l is not None
            or args.rsoj_l is not None
            or args.hess_one_e_l is not None
            or args.hess_mu_l is not None
            or args.hess_hgp_l is not None
            or args.ip_one_e_l is not None
            or args.hess_metric_l is not None
            or args.ip_metric_l is not None
            or args.hess_eri3_l is not None
            or args.d3_eri3_l is not None or args.d4_eri3_l is not None
            or args.d3_jab_l is not None or args.d3_k_l is not None
                 or args.hgp_one_e_l is not None
                 or args.hgp_mu_l is not None
                 or args.rys_one_e_l is not None
            or args.rys_quad_l is not None
            or args.rys_grad_l is not None or args.oct_l is not None
            or _hgp_df(args)
                 or args.hgp_grad_l is not None
                 or args.hgp_hess_mu_l is not None
                 or args.hgp_hess_l is not None
                 or ladder_levers):
        print("emit: --fock-l / --fock-class (and an F lever flag) is a "
              "separate path from --L / --pair-l / --one-e-l / --schwarz-l / --eri-l / "
              "--dense-eri-l / "
              "--sx-l / --metric-l / --eri3-l / --hgp-metric-l / "
              "--hgp-eri3-l / --hgp-grad-eri3-l / --hgp-grad-metric-l / "
              "--hgp-hess-eri3-l / --hgp-hess-metric-l / "
              "--rys-metric-l / --rys-eri3-l / "
              "--rys-grad-metric-l / --rys-grad-eri3-l / "
              "--mu-l / --quad-l / --grad-l / --grad-j-sph-l / "
              "--grad-mu-l / --grad-k-l / --grad-k-sph-l / "
              "--grad-gather-l / "
              "--grad-j-b-l / --pq-split / "
              "--grad-hk-l / "
              "--grad-f-l / "
              "--grad-rys-l / "
              "--grad-df-l / --grad-dfx-l / --hess-l / --jx-l / "
              "--soj-l / --hsoj-l / --rsoj-l / "
              "--hess-k-l / --hess-k-sph-l / --hess-kx-l / --sok-l / --hsok-l / "
              "--rsok-l / "
              "--hess-one-e-l / --ip-one-e-l / --hess-metric-l / --hess-hgp-l / "
              "--ip-metric-l / "
              "--hess-eri3-l / --d3-eri3-l / --d4-eri3-l / "
              "--d3-jab-l / --d3-k-l / "
              "--hgp-one-e-l / --hgp-mu-l / --rys-one-e-l / --rys-quad-l / "
              "--rys-grad-l / "
              "--oct-l / "
              "--hgp-grad-l / --hgp-hess-mu-l / --hgp-hess-l / "
              "--class / "
              "--shell-ls and "
              "the J / K "
              "lever flags; give one",
              file=sys.stderr)
        return 2
    if fock and (args.n_batches != [1] or args.admitted_only):
        print("emit: an F class is one batch (spec.py, #272); --n-batches / "
              "--admitted-only belong to --class or --shell-ls",
              file=sys.stderr)
        return 2
    fock_cls: list[Am] = []
    if fock:
        try:
            fock_cls = fock_selection(args.fock_l, args.fock_classes or ())
        except ValueError as e:
            print(f"emit: {e}", file=sys.stderr)
            return 2
    if selector and (args.Ls is not None or args.pair_l is not None
                     or args.one_e_l is not None or args.schwarz_l is not None
            or args.eri_l is not None
            or args.dense_eri_l is not None
                     or args.sx_l is not None or args.metric_l is not None
                     or args.eri3_l is not None or args.mu_l is not None
            or args.quad_l is not None
            or args.grad_l is not None or args.grad_k_l is not None
            or args.grad_k_sph_l is not None
            or args.grad_gather_l is not None
            or args.grad_j_b_l is not None or args.pq_split
            or args.grad_j_sph_l is not None
            or args.grad_mu_l is not None
            or args.grad_hk_l is not None
            or args.grad_f_l is not None
            or args.grad_rys_l is not None
            or args.grad_df_l is not None
            or args.grad_dfx_l is not None
            or args.hess_l is not None or args.hess_k_l is not None
            or args.hess_k_sph_l is not None
            or args.hess_kx_l is not None
            or args.sok_l is not None
            or args.rsok_l is not None
            or args.hsok_l is not None
            or args.jx_l is not None
            or args.soj_l is not None
            or args.hsoj_l is not None
            or args.rsoj_l is not None
            or args.hess_one_e_l is not None
            or args.hess_mu_l is not None
            or args.hess_hgp_l is not None
            or args.ip_one_e_l is not None
            or args.hess_metric_l is not None
            or args.ip_metric_l is not None
            or args.hess_eri3_l is not None
            or args.d3_eri3_l is not None or args.d4_eri3_l is not None
            or args.d3_jab_l is not None or args.d3_k_l is not None
                     or args.hgp_one_e_l is not None
                     or args.hgp_mu_l is not None
                 or args.rys_one_e_l is not None
            or args.rys_quad_l is not None
            or args.rys_grad_l is not None or args.oct_l is not None
            or _hgp_df(args)
                 or args.hgp_grad_l is not None
                 or args.hgp_hess_mu_l is not None
                 or args.hgp_hess_l is not None
                     or ladder_levers):
        print("emit: --L / --pair-l / --one-e-l / --schwarz-l / --eri-l / "
              "--dense-eri-l / --sx-l / "
              "--metric-l / --eri3-l / --hgp-metric-l / --hgp-eri3-l / "
              "--rys-metric-l / --rys-eri3-l / "
              "--rys-grad-metric-l / --rys-grad-eri3-l / "
              "--mu-l / --quad-l / --grad-l / --grad-j-sph-l / "
              "--grad-mu-l / --grad-k-l / --grad-k-sph-l / "
              "--grad-gather-l / "
              "--grad-j-b-l / --pq-split / "
              "--grad-hk-l / "
              "--grad-f-l / "
              "--grad-rys-l / "
              "--grad-df-l / --grad-dfx-l / --hess-l / --jx-l / "
              "--soj-l / --hsoj-l / --rsoj-l / "
              "--hess-k-l / --hess-k-sph-l / --hess-kx-l / --sok-l / --hsok-l / "
              "--rsok-l / "
              "--hess-one-e-l / --ip-one-e-l / --hess-metric-l / --hess-hgp-l / "
              "--ip-metric-l / "
              "--hess-eri3-l / --d3-eri3-l / --d4-eri3-l / "
              "--d3-jab-l / --d3-k-l / "
              "--hgp-one-e-l / --hgp-mu-l / --rys-one-e-l / --rys-quad-l / "
              "--rys-grad-l / "
              "--oct-l / "
              "--hgp-grad-l / --hgp-hess-mu-l / --hgp-hess-l (and a lever "
              "flag) and "
              "--class / --shell-ls are separate paths; give one",
              file=sys.stderr)
        return 2
    if not selector and (args.n_batches != [1] or args.admitted_only):
        print("emit: --n-batches / --admitted-only need --class or --shell-ls",
              file=sys.stderr)
        return 2
    if args.pair_l is not None and not 0 <= args.pair_l <= PAIR_L_MAX:
        print(f"emit: --pair-l {args.pair_l} is outside 0..{PAIR_L_MAX}",
              file=sys.stderr)
        return 2
    if args.one_e_l is not None and not 0 <= args.one_e_l <= ONE_E_L_MAX:
        print(f"emit: --one-e-l {args.one_e_l} is outside 0..{ONE_E_L_MAX}",
              file=sys.stderr)
        return 2
    if (args.schwarz_l is not None
            and not 0 <= args.schwarz_l <= SCHWARZ_L_MAX):
        print(f"emit: --schwarz-l {args.schwarz_l} is outside "
              f"0..{SCHWARZ_L_MAX}", file=sys.stderr)
        return 2
    if args.eri_l is not None and not 0 <= args.eri_l <= ERI_L_MAX:
        print(f"emit: --eri-l {args.eri_l} is outside 0..{ERI_L_MAX}",
              file=sys.stderr)
        return 2
    if (args.dense_eri_l is not None
            and not 0 <= args.dense_eri_l <= DENSE_ERI_L_MAX):
        print(f"emit: --dense-eri-l {args.dense_eri_l} is outside "
              f"0..{DENSE_ERI_L_MAX}", file=sys.stderr)
        return 2
    if args.sx_l is not None and not 0 <= args.sx_l <= ONE_E_L_MAX:
        print(f"emit: --sx-l {args.sx_l} is outside 0..{ONE_E_L_MAX}",
              file=sys.stderr)
        return 2
    if args.metric_l is not None and args.metric_l < 0:
        print(f"emit: --metric-l {args.metric_l} is negative; LMAX is the "
              "class's total L, any value >= 0", file=sys.stderr)
        return 2
    if args.eri3_l is not None and args.eri3_l < 0:
        print(f"emit: --eri3-l {args.eri3_l} is negative; LMAX is the "
              "class's total L, any value >= 0", file=sys.stderr)
        return 2
    if (args.f12 is not None and args.metric_l is None
            and args.eri3_l is None):
        print("emit: --f12 adds the F12 operators' twins to --metric-l and "
              "--eri3-l; give one of them", file=sys.stderr)
        return 2
    for flag, v in (("--hgp-metric-l", args.hgp_metric_l),
                    ("--hgp-eri3-l", args.hgp_eri3_l),
                    ("--hgp-grad-eri3-l", args.hgp_grad_eri3_l),
                    ("--hgp-grad-metric-l", args.hgp_grad_metric_l),
                    ("--hgp-hess-eri3-l", args.hgp_hess_eri3_l),
                    ("--hgp-hess-metric-l", args.hgp_hess_metric_l)):
        if v is not None and not 0 <= v <= HGP_DF_L_MAX:
            print(f"emit: {flag} {v} is outside 0..{HGP_DF_L_MAX}: the HGP "
                  "DF kernels are tested for s and p shells only",
                  file=sys.stderr)
            return 2
    if (args.rys_metric_l is not None
            and not 0 <= args.rys_metric_l <= RYS_METRIC_L_MAX):
        print(f"emit: --rys-metric-l {args.rys_metric_l} is outside "
              f"0..{RYS_METRIC_L_MAX}: the Rys rule stops at N = 5 nodes "
              "(lP + lQ <= 9)", file=sys.stderr)
        return 2
    if (args.rys_eri3_l is not None
            and not 0 <= args.rys_eri3_l <= RYS_ERI3_L_MAX):
        print(f"emit: --rys-eri3-l {args.rys_eri3_l} is outside "
              f"0..{RYS_ERI3_L_MAX}: the Rys rule stops at N = 5",
              file=sys.stderr)
        return 2
    for flag, v, top in (
            ("--rys-grad-metric-l", args.rys_grad_metric_l,
             RYS_GRAD_METRIC_L_MAX),
            ("--rys-grad-eri3-l", args.rys_grad_eri3_l,
             RYS_GRAD_ERI3_L_MAX)):
        if v is not None and not 0 <= v <= top:
            print(f"emit: {flag} {v} is outside 0..{top}: the raised class "
                  "needs N <= 5 Rys nodes", file=sys.stderr)
            return 2
    if args.mu_l is not None and not 0 <= args.mu_l <= MU_L_MAX:
        print(f"emit: --mu-l {args.mu_l} is outside 0..{MU_L_MAX}: the "
              "dipole is validated through (ff) only (#627)",
              file=sys.stderr)
        return 2
    if args.quad_l is not None and not 0 <= args.quad_l <= QUAD_L_MAX:
        print(f"emit: --quad-l {args.quad_l} is outside 0..{QUAD_L_MAX}: the "
              "quadrupole is validated through (dd) only",
              file=sys.stderr)
        return 2
    if (args.grad_j_sph_l is not None
            and not 0 <= args.grad_j_sph_l <= GRAD_J_SPH_L_MAX):
        print(f"emit: --grad-j-sph-l {args.grad_j_sph_l} is outside "
              f"0..{GRAD_J_SPH_L_MAX}: the spherical J gradient is built "
              "through (gg) only", file=sys.stderr)
        return 2
    if args.grad_j_max_dens is not None and (
            args.grad_j_sph_l is None or args.grad_j_max_dens < 1):
        print("emit: --grad-j-max-dens N (N >= 1) is the spherical J "
              "gradient's density count: it needs --grad-j-sph-l",
              file=sys.stderr)
        return 2
    if args.grad_l is not None and not 0 <= args.grad_l <= GRAD_L_MAX:
        print(f"emit: --grad-l {args.grad_l} is outside 0..{GRAD_L_MAX}: the "
              "gradient kernels are validated through (ff) only",
              file=sys.stderr)
        return 2
    if (args.grad_mu_l is not None
            and not 0 <= args.grad_mu_l <= GRAD_MU_L_MAX):
        print(f"emit: --grad-mu-l {args.grad_mu_l} is outside "
              f"0..{GRAD_MU_L_MAX}: the moment gradient kernels are "
              "validated through (ff) only", file=sys.stderr)
        return 2
    if args.grad_k_l is not None and not 0 <= args.grad_k_l <= GRAD_K_L_MAX:
        print(f"emit: --grad-k-l {args.grad_k_l} is outside "
              f"0..{GRAD_K_L_MAX}: the exchange-gradient kernel is validated "
              "through (ff|ff) only", file=sys.stderr)
        return 2
    if (args.grad_k_sph_l is not None
            and not 0 <= args.grad_k_sph_l <= GRAD_K_SPH_L_MAX):
        print(f"emit: --grad-k-sph-l {args.grad_k_sph_l} is outside "
              f"0..{GRAD_K_SPH_L_MAX}: the spherical exchange gradient is "
              "built through (gg|gg) only", file=sys.stderr)
        return 2
    if (args.grad_gather_l is not None
            and not 0 <= args.grad_gather_l <= GRAD_GATHER_L_MAX):
        print(f"emit: --grad-gather-l {args.grad_gather_l} is outside "
              f"0..{GRAD_GATHER_L_MAX}: the Gamma-gather is built through "
              "(gg|gg) only", file=sys.stderr)
        return 2
    if (args.grad_j_b_l is not None
            and not 0 <= args.grad_j_b_l <= GRAD_GATHER_L_MAX):
        print(f"emit: --grad-j-b-l {args.grad_j_b_l} is outside "
              f"0..{GRAD_GATHER_L_MAX}: option (b) is built through "
              "(gg|gg) only", file=sys.stderr)
        return 2
    if (args.grad_hk_l is not None
            and not 0 <= args.grad_hk_l <= GRAD_HK_L_MAX):
        print(f"emit: --grad-hk-l {args.grad_hk_l} is outside "
              f"0..{GRAD_HK_L_MAX}: the HGP exchange-gradient kernel is "
              "validated through (dd|dd) only", file=sys.stderr)
        return 2
    if args.grad_f_l is not None and not 0 <= args.grad_f_l <= GRAD_F_L_MAX:
        print(f"emit: --grad-f-l {args.grad_f_l} is outside "
              f"0..{GRAD_F_L_MAX}: the fused Fock gradient kernel is "
              "validated through (dd|dd) only", file=sys.stderr)
        return 2
    if (args.grad_rys_l is not None
            and not 0 <= args.grad_rys_l <= GRAD_RYS_L_MAX):
        print(f"emit: --grad-rys-l {args.grad_rys_l} is outside "
              f"0..{GRAD_RYS_L_MAX}: the Rys rule stops at five nodes, "
              "L + 1 <= 9, (dd|dd)", file=sys.stderr)
        return 2
    if (args.grad_df_l is not None
            and not 0 <= args.grad_df_l <= GRAD_DF_L_MAX):
        print(f"emit: --grad-df-l {args.grad_df_l} is outside "
              f"0..{GRAD_DF_L_MAX}: the DF gradient kernels are validated "
              "through orbital f only", file=sys.stderr)
        return 2
    if args.grad_df_aux_l is not None and args.grad_df_l is None:
        print("emit: --grad-df-aux-l needs --grad-df-l (the orbital limit)",
              file=sys.stderr)
        return 2
    if (args.grad_df_aux_l is not None
            and not 0 <= args.grad_df_aux_l <= GRAD_DF_AUX_L_MAX):
        print(f"emit: --grad-df-aux-l {args.grad_df_aux_l} is outside "
              f"0..{GRAD_DF_AUX_L_MAX}: the DF gradient kernels are "
              "validated through aux i only", file=sys.stderr)
        return 2
    if (args.grad_dfx_l is not None
            and not 0 <= args.grad_dfx_l <= GRAD_DF_L_MAX):
        print(f"emit: --grad-dfx-l {args.grad_dfx_l} is outside "
              f"0..{GRAD_DF_L_MAX}: the uncontracted (mn|P) derivative "
              "kernels are validated through orbital f only", file=sys.stderr)
        return 2
    if (args.so_eri3_l is not None
            and not 0 <= args.so_eri3_l <= SO_ERI3_L_MAX):
        print(f"emit: --so-eri3-l {args.so_eri3_l} is outside "
              f"0..{SO_ERI3_L_MAX}: the spin-orbit three-center kernels are "
              "validated through d only", file=sys.stderr)
        return 2
    if (args.hgp_so_eri3_l is not None
            and not 0 <= args.hgp_so_eri3_l <= HGP_SO_ERI3_L_MAX):
        print(f"emit: --hgp-so-eri3-l {args.hgp_so_eri3_l} is outside "
              f"0..{HGP_SO_ERI3_L_MAX}: the HGP spin-orbit three-center "
              "kernels are validated through d only", file=sys.stderr)
        return 2
    if (args.rys_so_eri3_l is not None
            and not 0 <= args.rys_so_eri3_l <= RYS_SO_ERI3_L_MAX):
        print(f"emit: --rys-so-eri3-l {args.rys_so_eri3_l} is outside "
              f"0..{RYS_SO_ERI3_L_MAX}: the Rys spin-orbit three-center "
              "kernels are validated through d only", file=sys.stderr)
        return 2
    if args.grad_dfx_aux_l is not None and args.grad_dfx_l is None:
        print("emit: --grad-dfx-aux-l needs --grad-dfx-l (the orbital "
              "limit)", file=sys.stderr)
        return 2
    if (args.grad_dfx_aux_l is not None
            and not 0 <= args.grad_dfx_aux_l <= GRAD_DF_AUX_L_MAX):
        print(f"emit: --grad-dfx-aux-l {args.grad_dfx_aux_l} is outside "
              f"0..{GRAD_DF_AUX_L_MAX}: the uncontracted (mn|P) derivative "
              "kernels are validated through aux i only", file=sys.stderr)
        return 2
    if args.hess_l is not None and not 0 <= args.hess_l <= HESS_L_MAX:
        print(f"emit: --hess-l {args.hess_l} is outside 0..{HESS_L_MAX}: "
              "the Coulomb-Hessian kernels are validated through (ff) only",
              file=sys.stderr)
        return 2
    if args.jx_l is not None and not 0 <= args.jx_l <= JX_L_MAX:
        print(f"emit: --jx-l {args.jx_l} is outside 0..{JX_L_MAX}: the "
              "Coulomb derivative matrix kernels are validated through (ff) "
              "only", file=sys.stderr)
        return 2
    if args.hsoj_l is not None and not 0 <= args.hsoj_l <= HSOJ_L_MAX:
        print(f"emit: --hsoj-l {args.hsoj_l} is outside 0..{HSOJ_L_MAX}: the "
              "HGP spin-orbit Coulomb matrix kernels are validated through "
              "(dd|dd) only", file=sys.stderr)
        return 2
    if args.soj_l is not None and not 0 <= args.soj_l <= SOJ_L_MAX:
        print(f"emit: --soj-l {args.soj_l} is outside 0..{SOJ_L_MAX}: the "
              "spin-orbit Coulomb matrix kernels are validated through (dd) "
              "only", file=sys.stderr)
        return 2
    if args.rsoj_l is not None and not 0 <= args.rsoj_l <= RSOJ_L_MAX:
        print(f"emit: --rsoj-l {args.rsoj_l} is outside 0..{RSOJ_L_MAX}: the "
              "Rys spin-orbit Coulomb matrix kernels are validated through "
              "(dd|dd) only", file=sys.stderr)
        return 2
    if args.hess_k_l is not None and not 0 <= args.hess_k_l <= HESS_K_L_MAX:
        print(f"emit: --hess-k-l {args.hess_k_l} is outside "
              f"0..{HESS_K_L_MAX}: the exchange-Hessian kernels are "
              "validated through (ff|ff) only", file=sys.stderr)
        return 2
    if (args.hess_k_sph_l is not None
            and not 0 <= args.hess_k_sph_l <= HESS_K_SPH_L_MAX):
        print(f"emit: --hess-k-sph-l {args.hess_k_sph_l} is outside "
              f"0..{HESS_K_SPH_L_MAX}: the spherical exchange Hessian is "
              "built through (gg|gg) only", file=sys.stderr)
        return 2
    if (args.hess_kx_l is not None
            and not 0 <= args.hess_kx_l <= HESS_KX_L_MAX):
        print(f"emit: --hess-kx-l {args.hess_kx_l} is outside "
              f"0..{HESS_KX_L_MAX}: the exchange derivative matrix kernels "
              "are validated through (ff|ff) only", file=sys.stderr)
        return 2
    if args.sok_l is not None and not 0 <= args.sok_l <= SOK_L_MAX:
        print(f"emit: --sok-l {args.sok_l} is outside 0..{SOK_L_MAX}: the "
              "spin-orbit exchange kernels are validated through (dd|dd) "
              "only", file=sys.stderr)
        return 2
    if args.rsok_l is not None and not 0 <= args.rsok_l <= RSOK_L_MAX:
        print(f"emit: --rsok-l {args.rsok_l} is outside 0..{RSOK_L_MAX}: "
              "the Rys spin-orbit exchange kernels are validated through "
              "(dd|dd) only", file=sys.stderr)
        return 2
    if args.hsok_l is not None and not 0 <= args.hsok_l <= HSOK_L_MAX:
        print(f"emit: --hsok-l {args.hsok_l} is outside 0..{HSOK_L_MAX}: the "
              "HGP spin-orbit exchange kernels are validated through (dd|dd) "
              "only", file=sys.stderr)
        return 2
    if (args.hess_one_e_l is not None
            and not 0 <= args.hess_one_e_l <= HESS_ONE_E_L_MAX):
        print(f"emit: --hess-one-e-l {args.hess_one_e_l} is outside "
              f"0..{HESS_ONE_E_L_MAX}: the one-electron Hessian kernels are "
              "validated through (ff) only", file=sys.stderr)
        return 2
    if (args.hess_hgp_l is not None
            and not 0 <= args.hess_hgp_l <= HESS_HGP_L_MAX):
        print(f"emit: --hess-hgp-l {args.hess_hgp_l} is outside "
              f"0..{HESS_HGP_L_MAX}: the HGP two-electron Hessian kernels "
              "are validated through (dd|dd) only", file=sys.stderr)
        return 2
    if (args.hess_mu_l is not None
            and not 0 <= args.hess_mu_l <= HESS_MU_L_MAX):
        print(f"emit: --hess-mu-l {args.hess_mu_l} is outside "
              f"0..{HESS_MU_L_MAX}: the moment Hessian kernels are "
              "validated through (ff) only", file=sys.stderr)
        return 2
    if (args.ip_one_e_l is not None
            and not 0 <= args.ip_one_e_l <= IP_ONE_E_L_MAX):
        print(f"emit: --ip-one-e-l {args.ip_one_e_l} is outside "
              f"0..{IP_ONE_E_L_MAX}: the one-electron derivative-matrix "
              "kernels are validated through (ff) only", file=sys.stderr)
        return 2
    if (args.hess_eri3_l is not None
            and not 0 <= args.hess_eri3_l <= HESS_ERI3_L_MAX):
        print(f"emit: --hess-eri3-l {args.hess_eri3_l} is outside "
              f"0..{HESS_ERI3_L_MAX}: the three-center DF Hessian kernels "
              "are validated through orbital f only", file=sys.stderr)
        return 2
    if args.hess_eri3_aux_l is not None and args.hess_eri3_l is None:
        print("emit: --hess-eri3-aux-l needs --hess-eri3-l (the orbital "
              "limit)", file=sys.stderr)
        return 2
    if (args.hess_eri3_aux_l is not None
            and not 0 <= args.hess_eri3_aux_l <= HESS_ERI3_AUX_L_MAX):
        print(f"emit: --hess-eri3-aux-l {args.hess_eri3_aux_l} is outside "
              f"0..{HESS_ERI3_AUX_L_MAX}: the three-center DF Hessian "
              "kernels are validated through aux i only", file=sys.stderr)
        return 2
    for order in (3, 4):
        v = getattr(args, f"d{order}_eri3_l")
        l_max, aux_max = dn_eri3_limits(order)
        if v is not None and not 0 <= v <= l_max:
            print(f"emit: --d{order}-eri3-l {v} is outside "
                  f"0..{l_max}: the three-center DF d{order} kernels are "
                  f"compiled through orbital l = {l_max} only",
                  file=sys.stderr)
            return 2
        if (v is not None and args.dn_eri3_aux_l is not None
                and not 0 <= args.dn_eri3_aux_l <= aux_max):
            print(f"emit: --dn-eri3-aux-l {args.dn_eri3_aux_l} is outside "
                  f"0..{aux_max} at d{order}: the three-center DF "
                  f"d{order} kernels are compiled through aux l = "
                  f"{aux_max} only", file=sys.stderr)
            return 2
    if args.d3_jab_l is not None and not 0 <= args.d3_jab_l <= D3_JAB_L_MAX:
        print(f"emit: --d3-jab-l {args.d3_jab_l} is outside "
              f"0..{D3_JAB_L_MAX}: the Coulomb third-derivative kernels are "
              "validated through (dd) only", file=sys.stderr)
        return 2
    if args.d3_k_l is not None and not 0 <= args.d3_k_l <= D3_K_L_MAX:
        print(f"emit: --d3-k-l {args.d3_k_l} is outside 0..{D3_K_L_MAX}: "
              "the exchange third-derivative kernels are validated through "
              "(dd|dd) only", file=sys.stderr)
        return 2
    if (args.dn_eri3_aux_l is not None and args.d3_eri3_l is None
            and args.d4_eri3_l is None):
        print("emit: --dn-eri3-aux-l needs --d3-eri3-l or --d4-eri3-l (the "
              "orbital limit)", file=sys.stderr)
        return 2
    if args.eri_spherical and args.eri_l is None:
        print("emit: --eri-spherical needs --eri-l (the ladder whose units "
              "it twins)", file=sys.stderr)
        return 2
    if args.eri3_deriv_spherical and all(
            v is None for v in (args.grad_df_l, args.grad_dfx_l,
                                args.hess_eri3_l, args.d3_eri3_l,
                                args.d4_eri3_l)):
        print("emit: --eri3-deriv-spherical needs --grad-df-l, --grad-dfx-l, "
              "--hess-eri3-l, --d3-eri3-l or --d4-eri3-l (the ladders whose "
              "(mn|P) units it twins)", file=sys.stderr)
        return 2
    if (args.hess_metric_l is not None
            and not 0 <= args.hess_metric_l <= HESS_METRIC_L_MAX):
        print(f"emit: --hess-metric-l {args.hess_metric_l} is outside "
              f"0..{HESS_METRIC_L_MAX}: the DF metric Hessian kernels are "
              "validated through aux i only", file=sys.stderr)
        return 2
    if (args.ip_metric_l is not None
            and not 0 <= args.ip_metric_l <= IP_METRIC_L_MAX):
        print(f"emit: --ip-metric-l {args.ip_metric_l} is outside "
              f"0..{IP_METRIC_L_MAX}: the uncontracted metric derivative is "
              "validated through aux i only", file=sys.stderr)
        return 2
    if (args.hgp_one_e_l is not None
            and not 0 <= args.hgp_one_e_l <= HGP_ONE_E_L_MAX):
        print(f"emit: --hgp-one-e-l {args.hgp_one_e_l} is outside "
              f"0..{HGP_ONE_E_L_MAX}: the HGP one-electron kernels are built "
              "for s and p shells only", file=sys.stderr)
        return 2
    if (args.hgp_mu_l is not None
            and not 0 <= args.hgp_mu_l <= HGP_MU_L_MAX):
        print(f"emit: --hgp-mu-l {args.hgp_mu_l} is outside "
              f"0..{HGP_MU_L_MAX}: the HGP dipole and quadrupole kernels are "
              "built for shells through f only", file=sys.stderr)
        return 2
    if (args.rys_one_e_l is not None
            and not 0 <= args.rys_one_e_l <= RYS_ONE_E_L_MAX):
        print(f"emit: --rys-one-e-l {args.rys_one_e_l} is outside "
              f"0..{RYS_ONE_E_L_MAX}: the Rys one-electron kernels are built "
              "for shells through f only", file=sys.stderr)
        return 2
    if (args.rys_quad_l is not None
            and not 0 <= args.rys_quad_l <= RYS_QUAD_L_MAX):
        print(f"emit: --rys-quad-l {args.rys_quad_l} is outside "
              f"0..{RYS_QUAD_L_MAX}: the Rys quadrupole kernels are built "
              "for shells through f only", file=sys.stderr)
        return 2
    if (args.rys_grad_l is not None
            and not 0 <= args.rys_grad_l <= RYS_GRAD_L_MAX):
        print(f"emit: --rys-grad-l {args.rys_grad_l} is outside "
              f"0..{RYS_GRAD_L_MAX}: the Rys one-electron gradient kernels "
              "are built for shells through f only", file=sys.stderr)
        return 2
    if args.oct_l is not None and not 0 <= args.oct_l <= OCT_L_MAX:
        print(f"emit: --oct-l {args.oct_l} is outside 0..{OCT_L_MAX}: the "
              "octopole kernels are built for shells through f only",
              file=sys.stderr)
        return 2
    if (args.hgp_grad_l is not None
            and not 0 <= args.hgp_grad_l <= HGP_GRAD_L_MAX):
        print(f"emit: --hgp-grad-l {args.hgp_grad_l} is outside "
              f"0..{HGP_GRAD_L_MAX}: the HGP gradient kernels are "
              "built for shells through f only", file=sys.stderr)
        return 2
    if (args.hgp_hess_mu_l is not None
            and not 0 <= args.hgp_hess_mu_l <= HGP_HESS_MU_L_MAX):
        print(f"emit: --hgp-hess-mu-l {args.hgp_hess_mu_l} is outside "
              f"0..{HGP_HESS_MU_L_MAX}: the HGP moment Hessian kernels are "
              "validated through (ff) only", file=sys.stderr)
        return 2
    if (args.hgp_hess_l is not None
            and not 0 <= args.hgp_hess_l <= HGP_HESS_L_MAX):
        print(f"emit: --hgp-hess-l {args.hgp_hess_l} is outside "
              f"0..{HGP_HESS_L_MAX}: the HGP one-electron Hessian kernels "
              "are built for shells through f only", file=sys.stderr)
        return 2
    try:
        arch = resolve_arch(args.backend, args.arch)
        lever_units = [k for lf, a in given for k in lever_kernels(lf, a)]
    except ValueError as e:
        print(f"emit: {e}", file=sys.stderr)
        return 2
    if selector:
        return _main_classes(args, arch)
    if fock:
        written = generate_fock(args.backend, arch, args.out, fock_cls,
                                rys=args.rys)
        written += generate_levers(args.backend, arch, args.out, lever_units)
        print(f"emit: {len(written)} {args.backend} Fock translation unit(s) "
              f"for {arch.name} -> {args.out}")
        for p in written:
            print(f"   {p.name}")
        return 0
    if args.Ls is None and args.pair_l is None:  # the default: both J ladders
        Ls, pair_l = DEFAULT_LS, DEFAULT_PAIR_L
    else:
        Ls, pair_l = args.Ls or (), args.pair_l
    written = generate(args.backend, arch, args.out, Ls)
    if pair_l is not None:
        written += generate_pairs(args.backend, arch, args.out, pair_l)
    if args.one_e_l is not None:  # beside the J chain, never by default
        written += generate_one_e(args.backend, arch, args.out, args.one_e_l)
    if args.schwarz_l is not None:  # beside the J chain, never by default
        written += generate_schwarz(args.backend, arch, args.out,
                                    args.schwarz_l)
    if args.eri_l is not None:  # beside the J chain, never by default
        written += generate_eri(args.backend, arch, args.out, args.eri_l,
                                args.eri_spherical)
    if args.dense_eri_l is not None:  # beside the J chain, never by default
        written += generate_dense_eri(args.backend, arch, args.out,
                                      args.dense_eri_l)
    if args.sx_l is not None:  # beside the J chain, never by default
        written += generate_sx(args.backend, arch, args.out, args.sx_l)
    f12 = tuple(args.f12 or F12_CHOICES) if args.f12 is not None else ()
    if args.metric_l is not None:  # beside the J chain, never by default
        written += generate_metric(args.backend, arch, args.out,
                                   args.metric_l, f12)
    if args.eri3_l is not None:  # beside the J chain, never by default
        written += generate_eri3(args.backend, arch, args.out, args.eri3_l,
                                 f12)
    if (args.hgp_metric_l is not None or args.hgp_eri3_l is not None
            or args.hgp_grad_eri3_l is not None
            or args.hgp_grad_metric_l is not None
            or args.hgp_hess_eri3_l is not None
            or args.hgp_hess_metric_l is not None):
        written += generate_hgp_df(args.backend, arch, args.out,
                                   args.hgp_metric_l, args.hgp_eri3_l,
                                   args.hgp_grad_eri3_l,
                                   args.hgp_grad_metric_l,
                                   args.hgp_hess_eri3_l,
                                   args.hgp_hess_metric_l)
    if args.rys_metric_l is not None:  # beside the J chain, never by default
        written += generate_rys_metric(args.backend, arch, args.out,
                                       args.rys_metric_l)
    if args.rys_eri3_l is not None:  # beside the J chain, never by default
        written += generate_rys_eri3(args.backend, arch, args.out,
                                     args.rys_eri3_l)
    if (args.rys_grad_metric_l is not None
            or args.rys_grad_eri3_l is not None):  # never by default
        written += generate_rys_grad_df(args.backend, arch, args.out,
                                        args.rys_grad_metric_l,
                                        args.rys_grad_eri3_l)
    if args.mu_l is not None:  # beside the J chain, never by default
        written += generate_mu(args.backend, arch, args.out, args.mu_l)
    if args.quad_l is not None:  # beside the J chain, never by default
        written += generate_quad(args.backend, arch, args.out, args.quad_l)
    if args.grad_l is not None:  # beside the J chain, never by default
        written += generate_grad(args.backend, arch, args.out, args.grad_l)
    if args.grad_j_sph_l is not None:  # beside the J chain, never by default
        written += generate_grad_j_sph(args.backend, arch, args.out,
                                       args.grad_j_sph_l,
                                       args.grad_j_max_dens or 1)
    if args.grad_mu_l is not None:  # beside the J chain, never by default
        written += generate_grad_mu(args.backend, arch, args.out,
                                    args.grad_mu_l)
    if args.grad_k_l is not None:  # beside the J chain, never by default
        written += generate_grad_k(args.backend, arch, args.out,
                                   args.grad_k_l)
    if args.grad_k_sph_l is not None:  # beside the J chain, never by default
        written += generate_grad_k_sph(args.backend, arch, args.out,
                                       args.grad_k_sph_l)
    if args.grad_gather_l is not None:  # beside the J chain, never by default
        written += generate_grad_gather(args.backend, arch, args.out,
                                        args.grad_gather_l)
    if args.grad_j_b_l is not None:  # beside the J chain, never by default
        written += generate_grad_j_b(args.backend, arch, args.out,
                                     args.grad_j_b_l)
    if args.pq_split:  # beside the J chain, never by default
        written += generate_pq_split(args.backend, arch, args.out)
    if args.grad_hk_l is not None:  # beside the J chain, never by default
        written += generate_grad_hk(args.backend, arch, args.out,
                                    args.grad_hk_l)
    if args.grad_f_l is not None:  # beside the J chain, never by default
        written += generate_grad_f(args.backend, arch, args.out,
                                   args.grad_f_l)
    if args.grad_rys_l is not None:  # beside the J chain, never by default
        written += generate_grad_rys(args.backend, arch, args.out,
                                     args.grad_rys_l)
    if args.grad_df_l is not None:  # beside the J chain, never by default
        written += generate_grad_df(
            args.backend, arch, args.out, args.grad_df_l,
            DEFAULT_GRAD_DF_AUX_L if args.grad_df_aux_l is None
            else args.grad_df_aux_l, spherical=args.eri3_deriv_spherical)
    if args.grad_dfx_l is not None:  # beside the J chain, never by default
        written += generate_grad_dfx(
            args.backend, arch, args.out, args.grad_dfx_l,
            DEFAULT_GRAD_DF_AUX_L if args.grad_dfx_aux_l is None
            else args.grad_dfx_aux_l, spherical=args.eri3_deriv_spherical)
    if args.so_eri3_l is not None:  # beside the J chain, never by default
        written += generate_so_eri3(args.backend, arch, args.out,
                                    args.so_eri3_l)
    if args.hgp_so_eri3_l is not None:  # beside the J chain, never default
        written += generate_hgp_so_eri3(args.backend, arch, args.out,
                                        args.hgp_so_eri3_l)
    if args.rys_so_eri3_l is not None:  # beside the J chain, never default
        written += generate_rys_so_eri3(args.backend, arch, args.out,
                                        args.rys_so_eri3_l)
    if args.hess_l is not None:  # beside the J chain, never by default
        written += generate_hess(args.backend, arch, args.out, args.hess_l)
    if args.jx_l is not None:  # beside the J chain, never by default
        written += generate_jx(args.backend, arch, args.out, args.jx_l)
    if args.soj_l is not None:  # beside the J chain, never by default
        written += generate_soj(args.backend, arch, args.out, args.soj_l)
    if args.hsoj_l is not None:  # beside the J chain, never by default
        written += generate_hsoj(args.backend, arch, args.out, args.hsoj_l)
    if args.rsoj_l is not None:  # beside the J chain, never by default
        written += generate_rsoj(args.backend, arch, args.out, args.rsoj_l)
    if args.hess_k_l is not None:  # beside the J chain, never by default
        written += generate_hess_k(args.backend, arch, args.out,
                                   args.hess_k_l)
    if args.hess_k_sph_l is not None:  # beside the J chain, never by default
        written += generate_hess_k_sph(args.backend, arch, args.out,
                                       args.hess_k_sph_l)
    if args.hess_kx_l is not None:  # beside the J chain, never by default
        written += generate_hess_kx(args.backend, arch, args.out,
                                    args.hess_kx_l)
    if args.sok_l is not None:  # beside the J chain, never by default
        written += generate_sok(args.backend, arch, args.out, args.sok_l)
    if args.rsok_l is not None:  # beside the J chain, never by default
        written += generate_rsok(args.backend, arch, args.out, args.rsok_l)
    if args.hsok_l is not None:  # beside the J chain, never by default
        written += generate_hsok(args.backend, arch, args.out, args.hsok_l)
    if args.hess_one_e_l is not None:  # beside the J chain, never by default
        written += generate_hess_one_e(args.backend, arch, args.out,
                                       args.hess_one_e_l)
    if args.hess_mu_l is not None:  # beside the J chain, never by default
        written += generate_hess_mu(args.backend, arch, args.out,
                                    args.hess_mu_l)
    if args.hess_hgp_l is not None:  # beside the J chain, never by default
        written += generate_hess_hgp(args.backend, arch, args.out,
                                     args.hess_hgp_l)
    if args.ip_one_e_l is not None:  # beside the J chain, never by default
        written += generate_ip_one_e(args.backend, arch, args.out, args.ip_one_e_l)
    if args.hess_metric_l is not None:  # beside the J chain, never by default
        written += generate_hess_metric(args.backend, arch, args.out,
                                        args.hess_metric_l)
    if args.ip_metric_l is not None:  # beside the J chain, never by default
        written += generate_ip_metric(args.backend, arch, args.out,
                                      args.ip_metric_l)
    if args.hess_eri3_l is not None:  # beside the J chain, never by default
        written += generate_hess_eri3(
            args.backend, arch, args.out, args.hess_eri3_l,
            DEFAULT_HESS_ERI3_AUX_L if args.hess_eri3_aux_l is None
            else args.hess_eri3_aux_l, spherical=args.eri3_deriv_spherical)
    for order in (3, 4):  # beside the J chain, never by default
        v = getattr(args, f"d{order}_eri3_l")
        if v is not None:
            written += generate_dn_eri3(
                args.backend, arch, args.out, order, v,
                DEFAULT_DN_ERI3_AUX_L if args.dn_eri3_aux_l is None
                else args.dn_eri3_aux_l,
                spherical=args.eri3_deriv_spherical)
    if args.d3_jab_l is not None:  # beside the J chain, never by default
        written += generate_d3_jab(args.backend, arch, args.out,
                                   args.d3_jab_l)
    if args.d3_k_l is not None:  # beside the J chain, never by default
        written += generate_d3_k(args.backend, arch, args.out, args.d3_k_l)
    if args.hgp_one_e_l is not None:  # beside the J chain, never by default
        written += generate_hgp_one_e(args.backend, arch, args.out,
                                      args.hgp_one_e_l)
    if args.hgp_mu_l is not None:  # beside the J chain, never by default
        written += generate_hgp_mu(args.backend, arch, args.out,
                                   args.hgp_mu_l)
    if args.rys_one_e_l is not None:  # beside the J chain, never by default
        written += generate_rys_one_e(args.backend, arch, args.out,
                                      args.rys_one_e_l)
    if args.rys_quad_l is not None:  # beside the J chain, never by default
        written += generate_rys_quad(args.backend, arch, args.out,
                                     args.rys_quad_l)
    if args.rys_grad_l is not None:  # beside the J chain, never by default
        written += generate_rys_grad(args.backend, arch, args.out,
                                     args.rys_grad_l)
    if args.oct_l is not None:  # beside the J chain, never by default
        written += generate_oct(args.backend, arch, args.out, args.oct_l)
    if args.hgp_grad_l is not None:  # beside the J chain, never by default
        written += generate_hgp_grad(args.backend, arch, args.out,
                                     args.hgp_grad_l)
    if args.hgp_hess_mu_l is not None:  # beside the J chain, never by default
        written += generate_hgp_hess_mu(args.backend, arch, args.out,
                                        args.hgp_hess_mu_l)
    if args.hgp_hess_l is not None:  # beside the J chain, never by default
        written += generate_hgp_hess(args.backend, arch, args.out,
                                     args.hgp_hess_l)
    # #339: the J / K lever ladders, beside the J chain, never by default
    written += generate_levers(args.backend, arch, args.out, lever_units)
    print(f"emit: {len(written)} {args.backend} translation unit(s) for "
          f"{arch.name} -> {args.out}")
    for p in written:
        print(f"   {p.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
