# Native and Pallas WENO flux differ where the dual-energy switch is active (O3)

`astronomix/` is unchanged; pinned by the strict xfails in `pytests/port/test_native_pallas_dual_energy.py`.

## What and where
In a cell with `e_E = E - KE < 1e-3 E` both backends take the pressure from `g`. The energy flux `(E + p) v` then uses
- **native**: `E` rebuilt from that pressure, `g + KE`: `_fluid_equations/_fluxes.py:66` (called from `_weno.py:255`); MHD
  `_fluxes_mhd.py:95`;
- **kernel**: the stored `E`: `_weno_pallas.py:674-677`; MHD `:2147`. The adjoint kernels run the same window functions.

The cell fluxes differ by `(g - e_E) v` in the energy row; the projection on the eigenvectors carries it into the other rows.
Everything else in the flux is equal: with the stored `E` in the native energy flux the two agree to 1e-15 ... 2e-12 (1D/2D/3D,
positivity preservation (PP) on and off). The update of `g`, the switch, the final recovery and the time step are native code
shared by both backends: they differ only through the state. The PP limiter differs only through its input flux. The
adjoint kernel differs from the native gradient (5e-3 to 9e-3, review of PP1) even at `g = e_E`, since `dF/dE` differs.

## Size (float64, max over the cells / largest value)

One flux evaluation in 3D with PP, `g = 1.1 e_E`, Mach 100 (e/E 2e-4): 0 / 1 / 10 / 50 / 100 % switched cells give 1e-15 / 2e-5 /
2e-4 / 2e-3 / 5e-3 in the energy row (mean 5e-17 / 5e-8 / 1e-6 / 9e-6 / 5e-5). 30 % switched, `g/e_E` = 1 / 1.01 / 2 / 10: 3e-14 /
7e-5 / 7e-3 / 7e-2. It scales with `(g - e_E)/E`, so it falls with the Mach number: M 45 / 100 / 1000: 4e-3 / 7e-4 / 4e-6. MHD: 1e-4 to 4e-4.
One LSRK4 or SSPRK54 step of a cold flow: density 1e-3 to 4e-2; pressure 1e-3, up to 0.4 where a cell leaves the switch
in only one run. 100 steps of Mach-30..60 flow: density 1e-3 to 6e-2 (2D/3D), up to 0.5 at shocks in 1D. (Without PP some of these
100-step runs end in NaN, with either formula.)

## Which side is right: the kernel (stored E)

1. The native flux is inconsistent with itself: the splitting `F +- alpha U` and the enthalpy of its eigenvectors
   (`_eigen_hydro.py:228`, `_eigen_mhd.py:285`) use the stored `E`, only the flux uses another one. The rebuild is older than
   the dual energy (Jan 2025, `_euler_flux` takes primitives; there it is an identity).
2. Positivity preservation: forward-Euler update at the proof's step limit, 115200 random strong cells. `e_E <= 0` after the
   update with `g = 4 e_E`: native 1657, stored E 0; with `g = 50 e_E`: 6633 and 325.
3. Accuracy does not decide: 1D Mach-60 flow, smooth and shocked, 64 to 512 cells against 4096 without dual energy: the
   errors of both agree to a few per cent (most to 1 %) and converge alike; the first-order `g` dominates them.
4. Conservation does not decide: both fluxes are single-valued per interface. Periodic box, 1 and 100 steps: the flux update
   conserves E to 1e-16 in both. The drift comes from the reset `E := KE + g` of switched cells at the end of a step and has the same
   size in both (1e-5 to 4e-3 of E in 100 steps of an artificially cold box).
5. Other codes. Cholla's HLLC takes the stored interface energy and the switched pressure, `f_E = (El + pl) vxl` (the kernel's form);
   its reconstruction (`Write_Data`) however builds that `El` from the reconstructed pressure (the native form, unavoidable when
   primitives are reconstructed), so Cholla supports either reading. Enzo (Bryan et al. 2014, 4.1.1): E for the hydrodynamics, `e` only for the pressure where
   E - v^2/2 is unreliable. AthenaPK was not checked.

## Since when, whose code

Upstream's, both sides: Leonard Storcks, `d681e270` (2026-07-31, dual energy with kernels; its docstrings speak of the switched
*pressure* only). Clean upstream `f5639bd4` gives the same numbers; our main shows it too (up to 3 times
larger with its PP rule). In our runs since `cb88a9b5` (2026-10-19). Upstream
met it: `test_pallas_weno_adjoint.py` (`2e74f419`, 2026-10-16) says "the native flux takes a slightly different value in those
cells, so it is not the reference there" and tests the kernel against itself. The comparison
`examples/scripts/validation/weno_stability/pallas_equivalence.py` passes `g = e_E` exactly, where the two formulas coincide; the "5.5e-5" of
the Pallas guide 4.6 comes from a script that is not in the repository. The PP1 tests never meet an active switch.

## Our production runs (all on Pallas: the stored E)

- **Adiabatic A and C: not affected as far as sampled.** xz slices of A 256-2048 and C 512-2048 (N=16, N=1000): no cell below 1e-3 in ~20 frames per
  run (minimum 1.3e-3; radial velocity only, so e/E is an upper limit). Earlier 3D census of A-512: none. D=32 driver run: no active step in
  1082; native = Pallas to float32 rounding (30 Myr: fluxes 1e-5 or better, density 1e-5).
- **With cooling (B, cooled C, chemistry): active, in two places.** Slice fraction at the maximum: B256 6 %, B2048 7 %, chem256
  9 %, cooled C 0.3 %. 3D, chem256 at 35 Myr: 14 % of the volume (median cell: |z| 7 kpc, 770 km/s, the fast cold wind) and 19 % of
  the mass (the cold rotating mid-plane). B256 at the end: 2e-4 of the volume, 18 % of the mass, nearly all disc.
- **Effect.** D=64 driver run of model B from the averaged chem256 state at 35 Myr: 13 % of the cells switched at the start, 1.5 % at 45 Myr,
  |g/e_E - 1| = 1 % in the median. Native against stored E over 10 Myr (~215 steps): mass and energy outflow at 5 and 8 kpc differ by
  5e-6 to 5e-4, at 1 kpc by up to 1e-3 (net flux near zero), mass 1e-7, total energy 1e-5, the temperature histogram by 3e-4 or less; a
  perturbation of rounding size gives 2e-6 to 1e-4. The same at D=32: 1e-2 to 5e-2 in the plane fluxes over 10 Myr, up to 0.25 in the
  almost vanished outflow at 75 Myr; it starts in one violent step after the restart, where the reset adds 0.3 % (native) or 0.8 %
  (stored E) of the total energy. Pallas itself against the native flux with the stored E, same run: 2e-4 or better.
- Energy: the reset adds ~1e-8 of E per step in both; single violent steps up to 3e-5 (D=64), 8e-3 (D=32).
- Not tested: production resolution, a wind-driven phase with a strong outflow, MHD runs, compiled kernels on a GPU.

## The change a fix needs

- **Native (recommended)**: `_euler_flux(..., total_energy=None)`, given the stored `E` by `_weno_flux_x_native` when `g` is given; in
  `_mhd_flux_x` `E = conserved_state[energy_index]` when `g` is given. 3 files, ~15 lines, no kernel regenerated, runs without dual
  energy unchanged. Tried in a scratch copy: all 26 assertions of the new file hold, the xfails included. Pallas forward
  runs do not call the changed code. Native runs and all gradients that use the native tangent change where the switch is active.
- **Kernel**: `energy` -> `pressure / gm1 + 0.5 rho v2` in the two `flux_from_q`; changes every run with cooling, with worse positivity.

## To decide (project lead)
1. Fix the native side as above, and offer it upstream? Until then port and upstream share the mismatch.
2. Confirm that production stays on the stored E, so that no published number changes.
