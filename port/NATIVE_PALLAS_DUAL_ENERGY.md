# Native and Pallas WENO flux differ where the dual-energy switch is active (O3)

**Decided and done (22 Dec 2026):** the native flux now takes the stored `E` with dual energy, as the kernel. No kernel changed;
production stays on the stored `E`. Checked by `pytests/port/test_native_pallas_dual_energy.py`. The sections below describe the state
before the fix (line numbers of `82456d3b`); what was changed and what is left open is at the end.

## What and where
In a cell with `e_E = E - KE < 1e-3 E` both backends take the pressure from `g`. The energy flux `(E + p) v` then uses
- **native**: `E` rebuilt from that pressure, `g + KE`: `_fluid_equations/_fluxes.py:66` (called from `_weno.py:255`); MHD
  `_fluxes_mhd.py:95`;
- **kernel**: the stored `E`: `_weno_pallas.py:674-677`; MHD `:2147`. The adjoint kernels run the same window functions.

The cell fluxes differ by `(g - e_E) v` in the energy row; the projection on the eigenvectors carries it into the other rows.
In hydrodynamics everything else in the flux is equal: with the stored `E` in the native energy flux the two agree to 1e-15 ... 2e-12
(1D/2D/3D, positivity preservation (PP) on and off). The update of `g`, the switch, the final recovery and the time step are native code
shared by both backends: they differ only through the state. The PP limiter differs only through its input flux. The
adjoint kernel differs from the native gradient even at `g = e_E`, since `dF/dE` differs.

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
   An independent test of the review of the late changes agrees (first-order LLF update of 2e6 random cold triples at the step
   limit; cells with `e_E <= 0`, stored / rebuilt E): 0 / 0 up to `g = 1.1 e_E`, 0 / 10 at `4 e_E`, 1 / 458 at `50 e_E`
   (`/export/scratch/bschuber/port_tools/review_late/REVIEW.md` 1(a), `scripts/pos.py`).
3. Accuracy does not decide: 1D Mach-60 flow, smooth and shocked, 64 to 512 cells against 4096 without dual energy: the
   errors of both agree to a few per cent (most to 1 %) and converge alike; the first-order `g` dominates them.
4. Conservation does not decide: both fluxes are single-valued per interface. Periodic box, 1 and 100 steps: the flux update
   conserves E to 1e-16 in both. The drift comes from the reset `E := KE + g` of switched cells at the end of a step and has the same
   size in both (1e-5 to 4e-3 of E in 100 steps of an artificially cold box).
5. Other codes do not decide: Cholla's HLLC takes the stored interface energy and the switched pressure (the kernel's form), but its
   reconstruction builds that energy from the pressure (the native form); Enzo keeps E for the hydrodynamics. AthenaPK: not checked.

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

## The fix

`_euler_flux(..., total_energy=None)` gets the stored `E` from `_weno_flux_x_native` when `g` is given; `_mhd_flux_x` takes
`conserved_state[energy_index]` when `g` is given (marked `# fork:`). Against `82456d3b`:
- Without dual energy: jaxpr, lowered program and final state identical in 22 FD runs (hydro 1D-3D, isothermal, MHD, PP on/off, Riemann
  flux, a gradient; native and Pallas). Also with dual energy on Pallas (hydro and MHD): the forward program is the same.
- Native = kernel to 1e-10 in 1D/2D/3D and MHD without PP, and after one step. Gradients: native against the adjoint kernel to 4e-12 (before: 0.4 to
  1.0 of the largest value).
- Native runs with dual energy change at rounding level where the switch is inactive (`E` is no longer recomputed). The only goldens that
  such runs meet are `shear_rule_main` / `shear_rule_upstream` (`e/E` >= 0.018, switch inactive): the smooth runs were bit-equal, now 4e-16 to
  2.1e-15 (tolerance 1e-12); the strong ones keep their distance to main (7.1e-5, 4.7e-3). No golden changed. Golden
  defaults, wind and cooling goldens have no dual energy or no flux; the chemistry golden with dual energy is the reaction update alone.

**Left open, on the Pallas side:** ideal MHD with PP and dual energy. The recombination behind the kernel (calls of
`mhd_physical_flux` at `_weno_pallas.py:2916`, forward, and `:3646`, adjoint) takes a cell flux with the pressure from
`E`, not the switched one that the kernel's split fluxes have. Its docstring says so. Difference 4e-4 with an active switch; 3e-13 with the switched pressure put in (the review: 1.5e-4 at `g = 1.1 e_E`, 1.3e-2 at
`10 e_E`, and 1.6e-13 with the switched pressure put into that function). Strict xfail. This path is what
MHD runs of `cgols.py` use, so changing it changes their numbers where the switch is active: a decision of its own.

## For the upstream author

In the FD solver with dual_energy the native WENO flux and the Pallas kernels differ in cells where the switch is active: _euler_flux
and _mhd_flux_x rebuild E from the switched pressure for the energy flux, the kernels use the stored E. The stored E is consistent with
the flux splitting and the eigenvectors, and it keeps the PP limiter effective; pallas_equivalence.py misses it because it passes
g = e_E. We now pass the stored E to the native fluxes when g is given (3 files, runs without dual energy trace to the same program).
A second one is open: with MHD + PP + dual energy the Pallas recombination calls mhd_physical_flux with the unswitched pressure.
