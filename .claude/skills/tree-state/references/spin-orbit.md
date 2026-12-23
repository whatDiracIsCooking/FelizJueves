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
- **Generated / compiled / on a card / measured:** nothing. No FreeBreakfast
  step consumes these yet.
