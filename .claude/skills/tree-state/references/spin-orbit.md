# Spin-orbit two-electron integrals (milestone 22)

Design and status block: `docs/implementation/spin_orbit.md`.

- **Targets (#817):** `Target.SOJ` (pair `(la, lb)`, `J_k(mn) = SUM_ls D_ls
  W_k(mn|ls)`), `Target.SOK` (K's Hermite pairing `(la, lc, lb, ld)`,
  `K_k(mn) = SUM_ls D_ls W_k(ml|sn)`), `Target.SOERI3` (triple `(la, lb,
  lP)`, `W_k(mn|P)`), operator `COULOMB`, order 0. **Declared and refused on
  every engine** (`spec.SPIN_ORBIT_ISSUES`): `soeri3_` #818, `soj_` #819,
  `sok_` #820 on MMD; `hsoeri3_` #821, `hsoj_` #822, `hsok_` #823 on HGP;
  `rsoeri3_` #824, `rsoj_` #825, `rsok_` #826 on Rys. Each kernel issue
  deletes its entry. No key exists; every pre-existing key and kernel text
  is byte-identical.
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
- **Everything else (`soj_`, `sok_`, the HGP and Rys twins):** nothing
  generated, compiled, on a card or measured. No FreeBreakfast step consumes
  these yet.
