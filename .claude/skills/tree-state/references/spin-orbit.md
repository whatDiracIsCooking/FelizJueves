# Spin-orbit two-electron integrals (milestone 22)

Design and status block: `docs/implementation/spin_orbit.md`.

- **Targets (#817):** `Target.SOJ` (pair `(la, lb)`, `J_k(mn) = SUM_ls D_ls
  W_k(mn|ls)`), `Target.SOK` (K's Hermite pairing `(la, lc, lb, ld)`,
  `K_k(mn) = SUM_ls D_ls W_k(ml|sn)`), `Target.SOERI3` (triple `(la, lb,
  lP)`, `W_k(mn|P)`), operator `COULOMB`, order 0. **Declared and refused on
  every engine** (`spec.SPIN_ORBIT_ISSUES`): `soeri3_` #818, `soj_` #819
  (lifted, below), `sok_` #820 on MMD; `hsoeri3_` #821, `hsoj_` #822 (lifted, below),
  `hsok_` #823 on HGP (lifted, below); `rsoeri3_` #824, `rsoj_` #825, `rsok_` #826 on Rys
  (`rsoj_` and `rsok_` lifted, below).
  Each kernel issue deletes its entry; until then no key of that pair
  exists. Every pre-existing key and kernel text is byte-identical.
- **Host reference (#817):** `gradient/host_so.py` -- `so_quartet`, `so_eri`,
  `so_j`, `so_k`, `so_k_prime`, `so_eri3_block`, `so_eri3` -- shifted-`l`
  classes of the host ERI / `(mn|P)`, nothing mirrored. Held to libcint's
  `int2e_p1vxp1_cart` (one quartet per class through (dd|dd), `J_k`, `K_k`)
  and `int3c2e_pvxp1_cart` (aux s..f) on `h2o_sto3g_d_grad` at 1e-12
  (measured <= 2.4e-14), the pair identities and `K' = -K^T` to rounding
  (`test_so_host.py`).
- **Witness (#817):** `test/oracle/spin_orbit/`, `python -m oracle.generate
  --spin-orbit`, `oracle.manifest.so_witness()`.
- **`soeri3_` (#818, `gradient.kernel_soeri3`, `Target.SOERI3` on MMD,
  refusal lifted):** `X[k, m, n, P - aux0] = W_k(mn|P)` over one aux block,
  `kernel_xeri3`'s layout, block, row window, sub-cells and staging (less
  `eb_ket`); one centre derivative on `m` and one Hermite raise (`U[t +
  1_j]`), the tower of `(la+1, lb+1|lP, 0)`, the `(n, m)` slot the exact
  negation. **Interpreted** every class `la <= lb <= 2`, `lP <= 2` against
  `host_so.so_eri3_block` within 16 eps of the class's max (measured at
  most 13.95 eps, (dd|s)), and against libcint's witness
  (`int3c2e_pvxp1_cart`, through (dd|f)) at `F64_REL` (measured 1.5e-14);
  the block, row window and sub-cells held as `xeri3_`'s
  (`test_kernel_soeri3.py`). **Generated** by `--so-eri3-l [LMAX]` (0..2,
  6 units bare, never default nor `KERNEL_GEN_CMD`), goldens
  `test/golden/{cuda,hip}/soeri3_*` for the bare ladder. **Compiled** by
  nvcc 13.0 (`sm_86`) and hipcc 7.2.4 (`gfx1200`), all 18 classes through
  (dd|d), no warning in generated text (`test_emit_soeri3.py`, device-less
  cloud container, 2026-12-23). **On no card; not measured.** Registry
  `test/registry/spin_orbit.py`.
- **`soj_` (#819), `J_k` on MMD (`gradient/kernel_soj.py`, `--soj-l`):**
  the J chain's bra back-transform with the curl, `J[k,m,n] += s eps_kij
  SUM_t (dA_i E^mn)_t J_{t+1_j}` and its mirror, `Jp` from the d0 `[p|q]`
  with the bra raised by two (`soj_pq_spec`); one rolled form, no `eb_ket`.
  Refusal lifted (MMD only, order 0). **Interpreted** every ordered class
  through (dd) against `host_so` (`so_quartet` per bra pair, a two-centre
  s/p/d basis) at `F64_REL` of max|want| (measured <= 3.0e-15), the chain
  (`Jp` from the interpreted `[p|q]`) on the s, p pair against `so_j`, and
  the whole witness against libcint's `J_k` (1.3e-15, `slow`), 2026-12-23
  (`test_kernel_soj.py`). **nvcc- (13.0, `sm_86`) and hipcc-compiled
  (7.2.4, `gfx1200`)** every ordered class through (dd), 9 + 9 units
  (`test_emit_soj.py`, goldens (ss)..(pp)). **No card, no device test,
  not measured.** The ladder stops at (dd) (`SOJ_L_MAX = 2`): f is
  unvalidated, not refused for a reason.
- **`hsoeri3_` (#821, `gradient.kernel_hsoeri3`, `Target.SOERI3` on HGP,
  refusal lifted):** `soeri3_`'s output, row window, block and sub-cells,
  `kernel_xeri3`'s parameters (`soeri3_`'s plus `eb_ket`); the four shifted
  classes `(x +- 1, y +- 1|lP)` of one HGP VRR (`kernel_hgeri3`'s union
  VRR), each contracted with its primitive weight (`4 xi eta`, `2 xi`,
  `2 eta`, 1) and run through its bra HRR, then the curl; the `(n, m)` slot
  the exact negation. **Interpreted** every class `la <= lb <= 2`, `lP <=
  2` against `host_so.so_eri3_block` at `F64_REL` of the class's max
  (measured at most 36.99 eps, (sd|d): NOT within the MMD twin's 16 eps),
  against `soeri3_` within 32 eps (`kernel_hgeri3`'s cross-engine `2 TOL`;
  measured at most 28.81 eps, (dd|d)), and against libcint's witness
  (through (dd|f)) at `F64_REL` (measured 1.5e-14); the block, row window
  and sub-cells held as `soeri3_`'s (`test_kernel_hsoeri3.py`).
  **Generated** by `--hgp-so-eri3-l [LMAX]` (0..2, 6 units bare, never
  default nor `KERNEL_GEN_CMD`), goldens `test/golden/{cuda,hip}/hsoeri3_*`.
  **Compiled** by nvcc 13.0 (`sm_86`) and hipcc 7.2.4 (`gfx1200`), all 18
  classes through (dd|d), no warning in generated text
  (`test_emit_hsoeri3.py`, device-less cloud container, 2026-12-24).
  **On no card; not measured.** Fully unrolled, one form.
- **`rsoeri3_` (#824, `gradient.kernel_rsoeri3`, `Target.SOERI3` on Rys,
  refusal lifted, `SOERI3` in `spec._RYS_TARGETS`):** `soeri3_`'s `X`,
  parameters, staging and contract; the two gradients on the Rys 2D
  integrals before the quadrature sum (`I_o (Da_i Db_j - Da_j Db_i)` per
  node, `rys.recurrence`'s VRR plus a 2D transfer onto `B`), the rule
  raised to `N = (la + lb + lP + 2) // 2 + 1`, so `la + lb + lP <= 7`.
  **Interpreted** every class `la <= lb <= 2`, `lP <= 2` against
  `host_so.so_eri3_block` within 16 eps at `L = la + lb + lP + 2 <= 4`,
  64 eps above (`rgeri3_`'s Rys bars; measured at most 14.58 eps, (pp|s),
  and 17.23 eps, (dd|s)), against `soeri3_` within 32 eps (measured at
  most 13.18 eps), against libcint's witness through (dd|f) at `F64_REL`
  (measured 1.49e-14) (`test_kernel_rsoeri3.py`). **Generated** by
  `--rys-so-eri3-l [LMAX]` (0..2, 6 units bare, never default nor
  `KERNEL_GEN_CMD`), goldens `test/golden/{cuda,hip}/rsoeri3_*`.
  **Compiled** by nvcc 13.0 (`sm_86`) and hipcc 7.2.4 (`gfx1200`), all 18
  classes through (dd|d), no warning (`test_emit_rsoeri3.py`, device-less
  cloud container, 2026-12-24). **On no card; not measured.** Registry
  `test/registry/spin_orbit.py`.
- **`sok_` (#820, `Target.SOK` on MMD, refusal lifted):**
  `gradient/kernel_sok.py`, `sok_{la}{lc}_{lb}{ld}`, `K_k(ab) = SUM_cd D_cd
  W_k(ac|db)` into `X[3, n_ao, n_ao]` -- `kernel_kx`'s rolled form with the
  curl `S_mn - S_nm` of the bra record's two functions on compact tables
  `(la + 1, lc + 1)`, K's plan two bra orders up (`k_class_spec(la + 1, lc +
  1, lb, ld)`). **Interpreted** every K class through (dd|dd) against
  `host_so.so_quartet` (`test_kernel_sok.py`, bar `F64_REL` of a
  `|.|`-term round-off scale, measured <= 1.2 eps of it; classes above
  L + 2 = 4 `slow`), libcint's 36 witness quartets contracted with its
  density, and the whole `K_k` of a two-atom s, p basis against
  `host_so.so_k` (`slow`). **Compiled** by nvcc 13.0 (`sm_86`) and
  hipcc 7.2.4 (`gfx1200`) at six goldens and (dd|dd) (`test_emit_sok.py`),
  `--sok-l` ladder 0..2. **On no card**, not measured. Its interpreted
  output (`sok_launch` / `sok_matrix` in the test) is what `hsok_` (#823)
  and `rsok_` (#826) compare against.
- **`hsoj_` (#822), `J_k` on HGP (`gradient/kernel_hsoj.py`, `--hsoj-l`):**
  `soj_`'s matrix on `kernel_hj`'s nest, `J[k,m,n] += SUM_cd D_cd eps_kij
  d_A,i d_B,j (mn|cd)`, the four shifted classes `(a+-1, b+-1|cd)` as HRRs
  on one VRR (Boys order `L + 2`) into four weighted contractions (`4 alpha
  beta`, `2 alpha`, `2 beta`, plain), each HRR cut to the targets the curl
  reads. Key `coulomb/d0/(la,lb)/b1/soj.hgp/literal` (the bra pair), one
  unit per ORDERED class `hsoj_{la}{lb}{lc}{ld}` (the ket the builder's
  argument); every ordered quartet once, weight 1, no mirror, no screen, no
  lever (`levers` slot `soj.hgp`). Refusal lifted (HGP only, order 0).
  **Interpreted** every ordered class through (dd|dd) (81) on a three-centre
  s/p/d basis against `host_so.so_quartet` over the class's ordered quartets
  at `F64_REL` of max|want| (measured <= 1.33e-14, (pp|pd)); whole `J_k`
  against `so_j` (s, p pair, 1.0e-15), against the MMD twin `soj_` at the
  cross-engine 1e-12 (1.3e-15 on the pair, 2.9e-15 on the three-centre
  basis, `slow`) and the witness against libcint (5.3e-15, `slow`),
  2026-12-24 (`test_kernel_hsoj.py`). **nvcc- (13.0, `sm_86`) and
  hipcc-compiled (7.2.4, `gfx1200`)** every ordered class through (dd|dd)
  but (dd|dd) itself, 80 + 80 units, no warning in generated text;
  (dd|dd) is left out of the test (nvcc 1,021 s alone, killed for memory
  beside other compiles on a 4-core container; compiled once by hand by
  nvcc and by hipcc, 400 s, both clean) (`test_emit_hsoj.py`,
  goldens (ss|ss) and the four one-p classes). **No card, no device test,
  not measured.** `HSOJ_L_MAX = 2`: f is unvalidated, not refused for a
  reason.
- **`rsok_` (#826, `Target.SOK` on Rys, refusal lifted, `SOK` in
  `spec._RYS_TARGETS`, levers slot `sok.rys` refused by default):**
  `gradient/kernel_rsok.py`, `rsok_{la}{lc}_{lb}{ld}`, `sok_`'s matrix,
  parameters, records and launch (a drop-in: one warp per bra record, the
  kets over `threadIdx.y`, `X[3, n_ao, n_ao]` by `AtomicAdd`); per node
  the Rys 2D integrals (`rys.recurrence`'s rule, VRR from `A` and `B`,
  transfers onto `C` and `D`), the two gradients on two axes, `I_o (Da_i
  Dc_j - Da_j Dc_i)`, the density contracted inside the root loop; the
  rule `n_roots(L + 1)` (the curl cancels the `L + 2` term), so (dd|dd)
  at N = 5. Fully unrolled, one form. **Interpreted** every K class
  through (dd|dd) against `host_so.so_quartet` within 16 eps of `sok_`'s
  `|.|`-term round-off scale at `L + 2 <= 4`, 64 eps above (the Rys
  bars), and against `sok_` within 32 eps (measured at most 1.21 eps of
  the scale against each, (pd|dp) and (dp|dp); 0.82 and 0.74 eps on the
  fast classes), the `L + 1` rule against the `L + 2` one at even `L`
  (<= 0.41 eps), libcint's 36 witness quartets at `F64_REL`, the whole `K_k` of the
  s, p basis against `so_k` (`slow`) (`test_kernel_rsok.py`, 2026-12-24).
  **Compiled** by nvcc 13.0 (`sm_86`) and hipcc 7.2.4 (`gfx1200`), all 81
  classes through (dd|dd) (~0.46 MB the largest unit), no warning in
  generated text (`test_emit_rsok.py`, device-less cloud container).
  `--rsok-l` ladder 0..2, goldens at `sok_`'s six classes plus digests of
  the other 75. **On no card; not measured.** Registry
  `test/registry/spin_orbit.py`.
- **`rsoj_` (#825), `J_k` on Rys (`gradient/kernel_rsoj.py`, `--rsoj-l`):**
  `kernel_hj`'s nest and records with `kernel_ghj`'s exponent staging (the
  HGP twin `hsoj_`'s parameters), one unit per ordered class
  `rsoj_{la}{lb}{lc}{ld}` (the key the bra pair, the ket a builder
  argument); per node the 2D integrals moved onto `B` and `D`, the two
  gradients on two axes, `I_o (Da_i Db_j - Da_j Db_i)`, the density
  contracted inside the root loop, `J[k, m, n] += j_k` by AtomicAdd, no
  mirror, no screen. The rule is `n_roots(L + 1)`, not `L + 2`: the cross
  product cancels the top term, so (dd|dd) is reached at N = 5
  (`RSOJ_L_MAX = 8`). Refusal lifted (Rys only, order 0; levers slot
  `soj.rys` refused by default). **Interpreted** every ordered class
  through (dd|dd) on a three-centre s/p/d basis against `host_so`
  (`so_quartet` per ordered quartet) at `F64_REL` of max|want| (measured
  <= 5.2e-15, (dd|ds)); the `L + 1` rule against the `L + 2` one at even
  L (<= 8.8e-16); the s, p pair whole against `so_j` and `soj_`
  (8.7e-16, 7.2e-16), the three-centre basis whole against `soj_` (9.7e-16,
  `slow`), the witness against libcint's `J_k` (1.5e-15, `slow`),
  2026-12-24 (`test_kernel_rsoj.py`). **nvcc- (13.0, `sm_86`) and
  hipcc-compiled (7.2.4, `gfx1200`)** every ordered class through (dd|dd),
  81 + 81 units, no warning in generated text (9m12s at `-n 2`)
  (`test_emit_rsoj.py`, goldens (ss|ss) and the four one-p classes).
  **No card, no device test, not measured.**
- **`hsok_` (#823), `K_k` on HGP (`gradient/kernel_hsok.py`, `--hsok-l`):**
  `sok_`'s matrix on `kernel_hk`'s nest, `K[k,a,b] += SUM_cd D_cd eps_kij
  d_A,i d_C,j (ac|bd)` -- the curl on the HGP bra pair `(a, c)`, the four
  shifted classes `(a+-1, c+-1|bd)` as HRRs on one VRR (Boys order `L + 2`)
  into four weighted contractions (`4 alpha gamma`, `2 alpha`, `2 gamma`,
  plain), each HRR cut to the targets the curl reads (`hsoj_`'s route, #822,
  on K's pairing). Key `coulomb/d0/(la,lc|lb,ld)/b1/sok.hgp/literal`, one
  unit per K class `hsok_{la}{lc}_{lb}{ld}`; every ordered quartet once,
  weight 1, the curl per `(a, c, b, d)` weighted by `D[c][d]` into a
  thread-private `x_k(a, b)`, `3 na nb` `AtomicAdd`s per quartet, no
  mirror, no screen, no lever (`levers` slot `sok.hgp`). Refusal lifted (HGP
  only, order 0). **Interpreted** every K class through (dd|dd) (81) on a
  three-centre s/p/d basis against `host_so.so_quartet` over the class's
  ordered quartets at `F64_REL` of max|want| (measured <= 188.3 eps, (dp|dp))
  and against the MMD twin `sok_`'s interpreted launch of the same class at
  the cross-engine 1e-12 of the larger max (measured <= 183.3 eps, (dp|dp));
  libcint's 36 witness quartets at `sok_`'s bar (`F64_REL` of the `|.|`-term
  scale, at most 26.3 eps of it; four quartets contract to exactly 0, scale
  too, and the launch gives exactly 0); the
  whole `K_k` of the s, p pair against `so_k` (1.2e-15) and `sok_matrix`
  (8.4e-16), `slow`; 2026-12-24 (`test_kernel_hsok.py`). **nvcc- (13.0,
  `sm_86`) and hipcc-compiled (7.2.4, `gfx1200`)** every K class through
  (dd|dd) but (dd|dd) itself, 80 + 80 units, no warning in generated text
  (slowest nvcc 236 s, (pd|dd)); (dd|dd), a ~6.5 MB unit, is left out
  (`UNCOMPILED`, `hsoj_`'s reason) and never compiled (`test_emit_hsok.py`,
  goldens (ss|ss) and the four one-p classes). **No card, no device test,
  not measured.** `HSOK_L_MAX = 2`: f is unvalidated, not refused for a
  reason.
- **Every (target, engine) pair is now lifted** (#818..#826). None of them is
  on a card or measured. No FreeBreakfast step consumes these yet.
