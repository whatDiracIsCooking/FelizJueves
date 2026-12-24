# The two-electron spin-orbit integrals (milestone 22)

**Status: host reference, libcint witness and the three targets declared
(#817). `Target.SOJ`, `SOK` and `SOERI3` exist; each (target, engine) is
refused until its kernel issue (#818..#826) lands. Landed: `soeri3_` on MMD
(#818), generated, interpreted against the host and libcint's witness,
nvcc- and hipcc-compiled through (dd|d), on no card, not measured
("`soeri3_`" below). Everything else: nothing generated, compiled, run on a
card, measured or scored. No FreeBreakfast step consumes these yet: the
emitters are built ahead of one.**

## The integral

The Breit-Pauli two-electron spin-orbit integral is a Coulomb integral with
one gradient (electron 1's coordinate) on each function of electron 1:

    W_k(ab|cd) = ((nabla a x nabla b)_k | cd) = eps_kmn (d_m a d_n b | cd)

real, antisymmetric in `a, b`, symmetric in `c, d`, no symmetry between the
pairs: libcint's `int2e_p1vxp1`, in libcint's sign (no `i`, no
`alpha^2/2`). Every array carries the Cartesian axis `k` outermost: `[3,
...]`, x, y, z. Because the two gradients act on electron coordinates, not
on nuclei, a spin-orbit `Spec` is derivative order 0, operator `COULOMB`.

## The three targets

| Target | Class (`am`) | Quantity | Kernels (MMD / HGP / Rys) |
|---|---|---|---|
| `SOERI3` | triple `(la, lb, lP)` | `W_k(mn\|P) = ((nabla m x nabla n)_k\|P)`, libcint's `int3c2e_pvxp1` | `soeri3_` #818 / `hsoeri3_` #821 / `rsoeri3_` #824 |
| `SOJ` | pair `(la, lb)` (the output pair) | `J_k(mn) = SUM_ls D_ls W_k(mn\|ls)` | `soj_` #819 / `hsoj_` #822 / `rsoj_` #825 |
| `SOK` | quartet, K's Hermite pairing `(la, lc, lb, ld)` | `K_k(mn) = SUM_ls D_ls W_k(ml\|sn)` | `sok_` #820 / `hsok_` #823 / `rsok_` #826 |

`spec.SPIN_ORBIT_ISSUES` maps each `(target, engine)` to its issue and
kernel prefix; the refusal reads `engine <e> on target <t>: the ... is
declared, not built: its kernel <prefix> is #<n> (gradient.host_so is the
host reference it is held to)`. A kernel issue lifts its one refusal by
deleting its entry. The levers' default refusal covers the three slots.

Conventions every kernel follows:

- `D` symmetric. The exchange kernel writes `K_k` itself; the caller forms
  `K_k - K_k^T`. `K'_k(mn) = SUM_ls D_ls W_k(sn|ml) = -K_k(nm)`.
- The cross product removes the term with both gradients on one function,
  so `(nabla m x nabla n)_k = -eps_kmn d_r,n d_A,m (mn)`, `A` the centre of
  `m` and `d_r` the derivative of the whole pair distribution: one centre
  derivative and one raise.

## The host reference: `gradient/host_so.py`

    so_quartet(sa, sb, sc, sd, *, pq)   -> W[3, na, nb, nc, nd]
    so_eri(basis, *, pq)                -> W[3, n, n, n, n]
    so_j(basis, D, *, pq, W=None)       -> J[3, n, n]
    so_k(basis, D, *, pq, W=None)       -> K[3, n, n]
    so_k_prime(basis, D, *, pq, W=None) -> K'[3, n, n]
    so_eri3_block(sa, sb, sP, *, pq)    -> W[3, na, nb, nP]
    so_eri3(basis, aux, *, pq, aux_range=None) -> W[3, n, n, P1 - P0]

By a route independent of the kernels': each gradient acts on its own
function by the Cartesian rule, `d_m phi_i = i_m phi_{i-1_m} - 2 alpha
phi_{i+1_m}`, as shifted-`l` classes of the host ERI (`eri.eri.eri_block`)
and three-center integral (`eri.density_fit.eri3.eri3_block`): four
Cartesian classes `(l_a +- 1, l_b +- 1 | ...)` per quartet. `so_eri` and
`so_eri3` evaluate every ordered shell quartet / pair and mirror nothing, so
the pair symmetries are checks. `[p|q]` is injected (`reference.pq.pq`).
numpy, float64. Pure-Python cost: the whole tensor of the witness (13 AOs,
through d) is ~16 s on a 4-core cloud container.

## The witness

`python -m oracle.generate --spin-orbit` (`so_build`) writes
`test/oracle/spin_orbit/h2o_sto3g_d_grad_so.json` and `..._so3c.json`,
loaded by `oracle.manifest.so_witness()`, its inputs held exactly to the
parent gradient fixture `h2o_sto3g_d_grad` (H2O/STO-3G plus one d on O,
its recorded RHF density):

- `_so`: libcint's `int2e_p1vxp1_cart` as one ordered shell quartet per
  class `la <= lb`, `lc <= ld` through (dd|dd) (36 quartets), and its `J_k`,
  `K_k` with the density (every quartet of the tensor reaches them);
- `_so3c`: `int3c2e_pvxp1_cart` over an inline aux basis (s, p, d, f on O;
  s, p on each H; 28 Cartesian aux AOs) recorded in our convention.

Before writing, `so_build` asserts libcint's own symmetries and that `W_k`
is the cross product of `int2e_ipvip1` / `int3c2e_ipvip1` (`(nabla a nabla
b|.)`) to 1e-12: the sign above is libcint's.

## What was checked (test/test_so_host.py, test/test_spec_spin_orbit.py)

- Every recorded quartet, `J_k`, `K_k` and `W_k(mn|P)` (whole and an aux
  sub-range) against the witness at `oracle.tolerance.F64_REL` (1e-12) of
  the comparison's largest |want|: measured at most 2.4e-14 relative per
  quartet and 1.5e-14 for `W_k(mn|P)`, 2026-12-23. `slow` by `tiers.by_l`
  on the shifted class (`la + lb + 2 + ...`); the (ss|ss)..(sp|ss)-sized
  cases are fast.
- `W_k(ab|cd) = -W_k(ba|cd)`, `W_k(ab|cd) = W_k(ab|dc)`, `W_k(ab|P) =
  -W_k(ba|P)` on independent evaluations, `K' = -K^T` and `J_k = -J_k^T`
  for a symmetric density, to 1e-13 of the larger side, s through d.
- `oracle`: the witness is what PySCF 2.14.0 / libcint 6.1.3 computes today.
- Each `(target, engine)` pair still in `SPIN_ORBIT_ISSUES` is refused
  naming its issue.

## `soeri3_`: `W_k(mn|P)` on MMD (#818, `gradient/kernel_soeri3.py`)

`X[k, m, n, P - aux0] = W_k(mn|P)` over one aux block, in
`kernel_xeri3`'s layout, block, row window, `AtomicAdd` scatter (sub-cells
legal) and staging, less `eb_ket`. Keyed
`coulomb/d0/(la,lb|lP)/b1/soeri3/literal`; emitted by `--so-eri3-l [LMAX]`
(`la <= lb <= LMAX`, `lP <= LMAX`, 0..2, 6 units bare).

THE ROUTE, one centre derivative and one raise: `(d_i m)(d_j n) =
d_j[(d_i m) n] - (d_j d_i m) n`, the second term symmetric in `i, j` and
removed by the cross product, and `d_j Lambda_t = -Lambda_{t+1_j}`, so

    W_k(ab|q) = (-1)^lP s_ab s_aux eps_kij SUM_t (dA_i E^{ab})_t U[t + 1_j]

with `dA_i E = 2 alpha E^{a+1_i,b} - a_i E^{a-1_i,b}` (`xeri3_`'s rule on
the `a` side) and `U[t] = SUM_tau [t + tau]^(0) E^q_tau` read one index up
(`rolled_e_sum(up=j)`). The bra tables are `axis_tables_fragment(la + 1,
lb)`, `U` runs to `|t| <= la + lb + 2`, the tower is the plan's for
`(la+1, lb+1|lP, 0)`. The `(n, m)` slot takes `-W` of the `(m, n)` one
(exact antisymmetry; no second route), a diagonal shell pair the `(m, n)`
slots alone.

Checked (`test/test_kernel_soeri3.py`, `test/test_emit_soeri3.py`,
2026-12-23, a device-less cloud container): interpreted, every class `la
<= lb <= 2`, `lP <= 2` on test_kernel_geri3.py's bases against
`host_so.so_eri3_block` (both orders evaluated by the host) within 16 eps
of the class's max (measured at most 13.95 eps, at (dd|s)); every class of
the witness's system (through (dd|f)) against libcint's
`int3c2e_pvxp1_cart` at `F64_REL` (measured 1.5e-14 of max|W|); the aux
block over a strict subset of cells, the row window (bitwise the whole
tensor's rows) and sub-cells (within 16 eps). All 18 classes through
(dd|d) compiled alone by nvcc 13.0 (`sm_86`) and hipcc 7.2.4 (`gfx1200`)
with no warning in generated text. On no card; not measured. One form: no
compact, block-shared or spherical variant.
