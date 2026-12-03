"""The full Cartesian AO ERI tensor, packed by AO pair; `J` and `K` as GEMVs.

    full_eri.packed       host: the staging, the row range, the packed
                          reference, pack / unpack
    full_eri.kernel_eri   `Target.ERI`: a row range of the packed matrix's
                          lower triangle, one thread per shell-pair quartet,
                          or, from f, the low-stack form (`n_a` threads
                          per quartet, no accumulator block); with
                          `spherical=True` every index in real solid
                          harmonics (`seri_`, the low-stack form from d);
                          `build_scatter_kernel`, one pass of a slab
                          (`sxeri_`: a term, a scale, store or add;
                          `packed`, THE SCATTER PASSES)
    full_eri.kernel_kperm `X_pp`, the exchange-ordered matrix, from `ERI_pp`
    full_eri.kernel_gemv  `J_pp = ERI_pp Dp` and `K_pp = X_pp Dp`, one thread
                          per packed pair
    full_eri.dense        host: the dense layouts' staging, row range and
                          reference
    full_eri.kernel_dense `Target.ERI_DENSE`: a row block of the dense J-layout
                          `M_J[(m,n),(l,s)] = (mn|ls)` or K-layout
                          `M_K[(m,n),(l,s)] = (ml|ns)`, one thread per ORDERED
                          shell quartet (from f, the low-stack form), no
                          symmetry

A small-system path: the packed tensor's triangle is about `n_pp^2 / 2`
doubles, `n_pp = n_ao (n_ao + 1) / 2`, about 0.5 GB at `n_ao = 150`; each
`kernel_eri` launch writes a contiguous row range of it with its int32
bound per launch, so there is no cap on `n_ao` (`packed`, THE ROW RANGE).
`kernel_kperm` and `kernel_gemv` take the whole symmetric `n_pp x n_pp`
matrix (`packed.mirror` of the triangle), `X_pp` as much again.

The dense layouts are the multi-GPU path: no symmetry and no packing, so
`J = M_J vec(D)` and `K = M_K vec(D)` for any `D`, and each launch writes
only a contiguous row block (the shells of `m`), its int32 bound per launch.
"""
