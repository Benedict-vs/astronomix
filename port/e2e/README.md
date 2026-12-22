# E1: end-to-end wiring test, main vs port (PORT_SPEC section 5, L1)

The same short run of the production driver `pytests/self_gravity/cgols/cgols.py` on our fork's main and on the
port, each in its own process with its own `PYTHONPATH` and its own scratch run directory, for a fixed number of
steps from a common start state; the full state, the clock, the per-step dt, the step retries, the hard-floor cells
and the driver's diag log are dumped and compared. Results of the CPU runs: `RESULTS.md`.

Files:

- `run_short.py`: one run (one side, one case). The driver runs unmodified, with its own switches; the harness
  wraps `astronomix.time_integration` (start-state injection, frames and TO_DISK off, [diag] monitor on, the fixed
  step) and the library's generic loop `integrate` (exactly N steps; dumps), see its docstring.
- `compare.py`: one main/port pair: per dumped step and variable `max |a-b| / max |a|` and the median cell-wise
  relative difference, the dt chain, retries, floors, diag lines.
- `summary.py`: one row per case, the variants side by side (RESULTS.md section 5).
- `matrix.py`: the case matrix (`prep`: main's driver to 6 Myr for the wind-on start states; `run`: every case,
  adaptive pair first, then the fixed pair with half the smallest dt of main's adaptive run; `table`).

Sides: `main` = `git archive` of our fork's main into `$E1_MAIN_SRC` (default
`/export/scratch/bschuber/port_tools/e1/main_src`, commit in its `MAIN_COMMIT`; never the main checkout, whose
cgols `data/` is a symlink to production data); `port` = this worktree. Each child process checks that it imports
the astronomix of its side (the editable install points at the main checkout).

Output safety: every run writes only below `$E1_ROOT` (default `/export/scratch/bschuber/port_tools/e1`), into a
directory that must not exist (nothing is overwritten or deleted); the driver runs from a symlink in that
directory, so its `data/`, `cgols_logs/`, `figures/` land there; run tags start with `_porte1`; no checkpoints
(`CGOLS_CHECKPOINT_EVERY=0`), no restart switches.

## CPU (what RESULTS.md was made with)

```bash
cd /export/scratch/bschuber/worktrees/port_e1
python port/e2e/matrix.py prep --dims 32 64                       # start states at 6 Myr (main's driver)
E1_STEPS_32=50 python port/e2e/matrix.py run --dims 32            # every case at D=32 (Pallas interpret mode)
python port/e2e/matrix.py table --dims 32 --md /tmp/t.md          # per-variable tables
python port/e2e/summary.py --dims 32 64                           # the side-by-side table of RESULTS.md
# one case by hand:
python port/e2e/run_short.py --side port --model B --dim 32 --mode adaptive --steps 50 --pp 1 \
    --start /export/scratch/bschuber/port_tools/e1/prep/B32/prep_final.npz \
    --out /export/scratch/bschuber/port_tools/e1/runs_manual/B32_wind_adaptive/port --cores 224-231
```

CPU runs set `JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=`, `CGOLS_PALLAS_INTERPRET=1`, `nice -n 10`, `taskset` per
slot (`E1_SLOTS`, default four slots of four cores in 224-239).

## GPU at D=128 / D=256 (for the lead)

One free GPU through gpuq (`CUDA_VISIBLE_DEVICES` set by the queue), compiled Pallas kernels, the two sides one
after the other (`E1_SLOTS=gpu`: a single slot), a fresh root. The start states come from main's driver on the same
GPU (`prep`, run once per grid before the cases). One command per case:

```bash
cd /export/scratch/bschuber/worktrees/port_e1
export E1_ROOT=/export/scratch/bschuber/port_tools/e1_gpu E1_DEVICE=gpu E1_SLOTS=gpu
export E1_MAIN_SRC=/export/scratch/bschuber/port_tools/e1/main_src E1_PRECISIONS=f32
mkdir -p $E1_ROOT
# start states (main, 6 Myr), once per grid:
E1_MODELS="A B C FV" python port/e2e/matrix.py prep --dims 128 256
# the cases (D in 128 256; steps: E1_STEPS_128=30, E1_STEPS_256=20 by default):
python port/e2e/matrix.py run --dims 128 --filter A_d128        # model A, PP-WENO on and off, cold + wind, adaptive + fixed
python port/e2e/matrix.py run --dims 128 --filter B_d128        # model B (KI02 cooling + FUV, operator split)
python port/e2e/matrix.py run --dims 128 --filter C_d128        # model C, full-grid cluster kernel
python port/e2e/matrix.py run --dims 128 --filter Clocal_d128   # model C, local-box kernel
python port/e2e/matrix.py run --dims 128 --filter FV_d128       # FV-A, VL2 + HLLC + SIMPLE_SOURCE gravity
python port/e2e/matrix.py table --dims 128 --md $E1_ROOT/table_d128.md --json $E1_ROOT/table_d128.json
python port/e2e/summary.py --dims 128 --root $E1_ROOT
```

Variants of each FD case (`E1_PP`, default `"1 0 1m 1r"`): the driver default, PP-WENO off, the port with our
main's PP shear rule (`run_short.py --shear-rule main`), and every named upstream change reverted in the port
process (`--shear-rule main-noshift --clock plain`); main's side of the last two reuses main's default run. Expect
(RESULTS.md): 1r bit-identical; 1m equal to rounding for A and FV, U2-sized for B, C, Clocal. For a short GPU
budget: `E1_PP="1 1r" E1_STARTS=wind E1_MODES=adaptive`.

Replace 128 by 256 for the larger grid. Add `E1_PRECISIONS="f32 f64"` for the float64 cases, `E1_STARTS=wind` or
`E1_MODES=adaptive` to cut the matrix. `--filter` matches a substring of the case name
`<model>_d<D>_<f32|f64>[_pp<0|1>]_<cold|wind>_<adaptive|fixed>`; e.g. `--filter A_d256_f32_pp1_wind` runs the
wind-on default case only.
