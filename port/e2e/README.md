# E1: end-to-end wiring test, main vs port (PORT_SPEC section 5, L1)

The same short run of the production driver `pytests/self_gravity/cgols/cgols.py` on our fork's main and on the
port, each in its own process with its own `PYTHONPATH` and its own scratch run directory, for a fixed number of
steps from a common start state; the full state, the clock, the per-step dt, the step retries, the hard-floor cells
and the driver's diag log are dumped and compared. Results of the CPU runs: `RESULTS.md`.

Files:

- `run_short.py`: one run (one side, one case). The driver runs unmodified, with its own switches; the harness
  wraps `astronomix.time_integration` (start-state injection, frames and TO_DISK off, [diag] monitor on, the fixed
  step) and the library's generic loop `integrate` (exactly N steps; dumps), see its docstring. Mode `prep` leaves the
  driver's own loop alone; mode `limits` takes no step and evaluates the CFL estimate and the wind's onset limit.
- `compare.py`: the strict comparison of one main/port pair. "bit-identical" is decided on the bytes; a pair with a
  short run, a missing or empty state, other NaN cells, another dtype or shape can only be called that
  (`pytests/port/test_e2e_compare.py` has one case per failure). Exit code 0 only for bit-identical. `--tree` compares
  every array file of two runs of the driver's own loop.
- `summary.py`: the tables of `RESULTS.md`.
- `revert_fuv_column.py`: main's FUV gas column (U4), for `run_short.py --fuv-column main` and for
  `pytests/port/test_fuv_gas_column.py`.
- `matrix.py`: `prep` (main's driver to 6 Myr: the wind-on start states), `run` (the case matrix), `onset` (cases in
  which the wind's onset limit binds in the FD scheme), `loop` (the driver's own loop with frames, TO_DISK,
  checkpoints), `table`.

## The two sources

- Main: a `git archive` of our fork's main, with its commit in a file `MAIN_COMMIT` (`--main-src` or `E1_MAIN_SRC`;
  default `/export/scratch/bschuber/port_tools/e1/main_src`, commit `3f5b3df4`). Never the main checkout: its cgols
  `data/` is a symlink to production data.
- Port: **always named explicitly** (`--port-src` or `E1_PORT_SRC`), a clean worktree at the commit under test or a
  `git archive` of it with the commit in a file `COMMIT`. There is no default, so an old worktree cannot be tested by
  accident.

`matrix.py` prints both sources with their commits before it starts anything, and stops if they are not at
`--expect-main` / `--expect-port` or have uncommitted changes in the library or the driver. Each run stores source and
commit in its `meta.json`, and each child process stops unless the astronomix it imported is the one of its side (the
editable install points at the main checkout).

Output safety: every run writes only below `$E1_ROOT` (default `/export/scratch/bschuber/port_tools/e1`), into a
directory that must not exist (nothing is overwritten or deleted); the driver runs from a symlink in that
directory, so its `data/`, `cgols_logs/`, `figures/`, checkpoints and frames land there; run tags start with
`_porte1`; no restart switches.

## Variants (`E1_VARIANTS`, default `pp1 pp0 pp1m own pp1r`)

U1-U3 are upstream's changes, U4 (the FUV gas column counts the cells of the box only, and its sums are added in a
fixed order) is ours; it acts in the models with FUV heating, B and Ccool. Every variant but `pp1` and `u4` has U4
reverted in the port process (`--fuv-column main`), so that it shows what it is named for.

| variant | the port's side | what a correct port gives |
|---|---|---|
| `pp1` | the driver default | differs by U1 (RESULTS.md section 3) in FD, B and Ccool also by U4; FV: rounding in float32 |
| `pp0`, `pp0plain` | `CGOLS_PP_WENO=0` on both sides; `plain`: and main's clock on the port | float64 / `plain`: bit-identical |
| `pp1m` | main's PP shear rule patched into the port process | rounding for A, U2-sized for B, C, Clocal, Ccool |
| `own` | the same rule through the port's switch `CGOLS_PP_SHEAR=own` | bit-identical to `pp1m` |
| `pp1r` | U1, U2, U3, U4 reverted in the port process (FV: the plain clock) | **bit-identical to main on the CPU** |
| `u4` | U1, U2, U3 reverted, U4 not (B, Ccool) | the size of U4 alone (RESULTS.md section 5.5); A, C: bit-identical |
| `nolimit` | `pp1r` with the onset limit off: a deliberate error | differs where the limit binds (used by `onset`) |
| `main-main`, `port-port` | controls: two processes of the same source | bit-identical on the CPU; on a GPU: the reference |

## CPU (what RESULTS.md was made with)

```bash
cd <worktree or archive of the commit under test>
export E1_ROOT=/export/scratch/bschuber/port_tools/<fresh folder> E1_PORT_SRC=$PWD
export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=
python port/e2e/matrix.py prep --dims 32                   # start states at 6 Myr (main's driver)
python port/e2e/matrix.py run --dims 32                    # every case at D=32 (Pallas interpret mode), 50 steps
python port/e2e/matrix.py onset                            # the onset limit in FD: C at D=32 from t=0, A at D=64
python port/e2e/matrix.py onset --filter A256_onset        # the production IC at D=256 (E1_SLOTS with >= 8 cores each)
python port/e2e/matrix.py loop                             # the driver's own loop, one device and four CPU devices
E1_VARIANTS="pp1 main-main port-port" E1_PRECISIONS=f32 E1_STARTS=wind E1_MODES=adaptive \
    python port/e2e/matrix.py run --dims 32                # the controls
python port/e2e/summary.py --root $E1_ROOT --dims 32       # the table of the matrix
python port/e2e/summary.py --pairs $E1_ROOT/onset          # the table of the onset pairs
# one case by hand:
python port/e2e/run_short.py --side port --model B --dim 32 --mode adaptive --steps 50 \
    --start $E1_ROOT/prep/B32/prep_final.npz --out $E1_ROOT/runs_manual/B32_wind_adaptive/port --cores 224-231
```

CPU runs set `JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=`, `CGOLS_PALLAS_INTERPRET=1`, `nice -n 10`, `taskset` per
slot (`E1_SLOTS`, default four slots of four cores in 224-239).

## GPU at D=128 / D=256 (for the lead)

Not run yet; the commands were only checked for what they start (sources, tags, output paths) with the CPU as the
device. One free GPU through gpuq (`CUDA_VISIBLE_DEVICES` set by the queue; the harness stops without it), compiled
Pallas kernels, one run after the other (`E1_SLOTS=gpu`), a fresh root.

First the sources: an archive of the commit under test (the harness runs from it, too). `PORT` is the commit that
main would be switched to, **not** the old worktree `port_e1` (`68b778bb`).

```bash
PORT=<commit under test>
MAIN=3f5b3df41c698bc2cbd8df3ba0852121c25bc47d           # the main the port is compared with
export E1_ROOT=/export/scratch/bschuber/port_tools/e1_gpu_${PORT:0:8}
mkdir "$E1_ROOT" "$E1_ROOT/port_src" "$E1_ROOT/main_src"  # fails if the root exists: take a fresh one
REPO=/export/home/bschuber/astronomix                    # read only: git archive
git -C $REPO archive "$PORT" | tar -x -C "$E1_ROOT/port_src" && git -C $REPO rev-parse "$PORT" > "$E1_ROOT/port_src/COMMIT"
git -C $REPO archive "$MAIN" | tar -x -C "$E1_ROOT/main_src" && echo "$MAIN" > "$E1_ROOT/main_src/MAIN_COMMIT"
```

Then, in the GPU job (`PORT`, `MAIN`, `E1_ROOT` as above):

```bash
cd "$E1_ROOT/port_src"
export E1_PORT_SRC=$E1_ROOT/port_src E1_MAIN_SRC=$E1_ROOT/main_src E1_DEVICE=gpu E1_SLOTS=gpu
export E1_PRECISIONS=f32 E1_MODES=adaptive
M="python port/e2e/matrix.py"; CHECK="--expect-port ${PORT:0:12} --expect-main ${MAIN:0:12}"
S="python port/e2e/summary.py --root $E1_ROOT"

# 1. start states (main, 6 Myr) of every model, model C with cooling (Ccool) included
$M prep $CHECK --dims 128
# 2. the controls and the main result, wind on, every model: two processes of main, two of the port, main against pp1r
E1_STARTS=wind E1_VARIANTS="pp1 pp1r main-main port-port" $M run $CHECK --dims 128
$S --dims 128
# 3. the wind's onset limit at D=256 from t=0 (A and B, 140 steps through the onset; production needs the limit there),
#    with the negative control
$M onset $CHECK
python port/e2e/summary.py --pairs $E1_ROOT/onset
# 4. the port's switch for main's shear rule against the patch
E1_STARTS=wind E1_VARIANTS="pp1m own" $M run $CHECK --dims 128
# 5. the driver's own loop with frames, emission maps, TO_DISK and checkpoints (float64, D=32)
$M loop $CHECK
# 6. the rest, if there is time: cold starts, PP off, the larger grid
E1_STARTS=cold E1_VARIANTS="pp1 pp1r" $M run $CHECK --dims 128
$M prep $CHECK --dims 256 && E1_STARTS=wind E1_VARIANTS="pp1 pp1r main-main" $M run $CHECK --dims 256
```

Reading the result: `pp1r` is bit-identical on the CPU. On a GPU separately compiled programs can round differently
(the GPU smoke saw emission maps differ between two processes of the same code), so read `main-main` and `port-port`
first. If they are bit-identical, `pp1r` must be, too. If not, a `pp1r` difference is a finding only when it is larger
than those of the controls; repeating both with `XLA_FLAGS=--xla_gpu_autotune_level=0` removes one source of such
differences. `nolimit` must differ from main from the onset step on: if it does not, the case did not test the limit.

Steps: `E1_STEPS_128` (30), `E1_STEPS_256` (20). `--filter` matches a substring of the case name
`<model>_d<D>_<f32|f64>_<variant>_<cold|wind>_<adaptive|fixed>` (FV default: without the variant), e.g.
`--filter Ccool_d128`; `E1_MODELS="A FV"` restricts `prep`, `run` and `loop` to some models.
