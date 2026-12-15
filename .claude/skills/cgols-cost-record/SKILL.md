---
name: cgols-cost-record
description: Save the cost of a finished CGOLS run or benchmark (steps, s/step, wall time, GPU type and count, memory per GPU, checkpoint/frame sizes) so the CGOLS run-cost table and calculator (pytests/self_gravity/cgols/cost/) can use it. Use whenever a CGOLS run, leg series or fixed-step benchmark finishes, crashes or is abandoned on any machine (HoreKa H200/B200, compgpu12, JUPITER), or when the user asks to "record the run cost", "save the timing / s/step / memory", "add this run to the cost table", or to ingest pending cost records.
---

# Record a CGOLS run's cost

The cost table `pytests/self_gravity/cgols/cost/cgols_cost_table.json` feeds the
command-line calculator (`cgols_cost_calc.py`) and the single-file page
(`cgols_cost_calculator.html`). Every number in it carries a flag (MEASURED /
BENCHMARKED / EXTRAPOLATED) and a source. To keep it that way:

- **Never edit `cgols_cost_table.json`, `COST_TABLE.md` or the HTML by hand.**
- Every session that finishes a run **records** it: one JSON file per run in
  `pytests/self_gravity/cgols/cost/incoming/`, written by `cgols_cost_calc.py record`
  from the run's own logs. Separate files, so sessions never clash.
- Right after recording, the same session runs the **automatic ingest** (step 2): clean, complete runs go
  into the table and the artifact at once; anything that needs judgement is held in `incoming/` and the
  user is told in one line.

Run everything on compgpu12 (CPU only, seconds). HoreKa logs must be pulled to compgpu12 first,
never parse them on a HoreKa login node (one-shot rsync only, see the memory note
`horeka-login-node-ai-policy`).

## 1. Record (after every finished, crashed or benchmark run)

Collect:
- **Logs**: the console log (`cgols_logs/run<tag>_console.log`) or the Slurm `.out` of
  **every leg, in order**. The parser sums `time_integration wall time` over them and takes
  GPU count, split, resolution, scheme (VL2 line = FV), cooling on/off and compiled memory per
  GPU (`Total size: ... MB`, which is MiB) from them.
- **Diag log** `cgols_logs/cgols_diag_<tag without leading _>.log`, one `[diag] t=` line per
  step (the console prints only every 1 %). It is found automatically when it sits next to the
  first log; otherwise pass `--diag`. Steps repeated after a restart are dropped.
- **The CGOLS_* settings** of the run as one string (`--env`), from the sbatch/queue line:
  at least `CGOLS_SOLVER`, `CGOLS_COOLING`, `CGOLS_NUM_CLUSTERS` + `CGOLS_CLUSTER_KERNEL` (model C), `CGOLS_COOLING_PALLAS`, `CGOLS_FEEDBACK`,
  `CGOLS_X64`, `CGOLS_CHEMISTRY` + `CGOLS_CHEM_SOLVER` (chemistry), `CGOLS_RIEMANN`/`CGOLS_FV_FOFC` if set, and `CGOLS_BENCH_STEPS` for a
  benchmark (the step count then comes from it; no diag log is needed).
- **Model** (`-m a|b|c`): not printed in the logs. Model C = cluster feedback. The parser
  refuses a model that contradicts the cooling line (B = cooling on).
- **GPU type** (`H200`, `B200`, `H100`) and **platform** (`horeka`, `horeka_b200`, `compgpu12`).
- Optional but valuable: `--job` (all leg ids), `--commit` (code commit/copy the run used),
  `--smi-gib` (peak nvidia-smi GiB per GPU, e.g. from a gpu_<job>.csv), `--ckpt-gb` (one
  checkpoint, decimal GB, e.g. from `du -sb` or a transfer manifest), `--frames-gb` (all frames),
  `--notes` (anything unusual: restarts, shared GPU, variant config).

```bash
cd /export/home/bschuber/astronomix/pytests/self_gravity/cgols/cost
python cgols_cost_calc.py record \
    ../cgols_logs/horeka/cgols_134333.out ../cgols_logs/horeka/cgols_134334.out \
    --diag ../cgols_logs/cgols_diag_B2048.log \
    --tag _B2048 -m b --gpu-type H200 --platform horeka \
    --env "CGOLS_SOLVER=fd CGOLS_COOLING=1 CGOLS_COOLING_PALLAS=1 CGOLS_COOLING_SUBCYCLES=32" \
    --job 134333 134334 --commit 20abca6 --ckpt-gb 365.2 --notes "8 nodes, split (1,8,4,1)"
```

It prints a one-line summary (status, GPUs, steps, s/step, hours, memory) and writes
`incoming/<date>_<tag>_job<id>.json`. Check the summary against what you know of the run:
- status is detected: `complete` (reached 75 Myr), `crashed` (the "stopped at t = ..." warning),
  `partial` (stopped earlier, e.g. timeout or CGOLS_END_FRACTION), `bench`. Override with
  `--status` if the detection is wrong.
- A run that **shared its GPU** with another job has spoiled timings: record it with
  `--notes "shared GPU"` and tell the user instead of ingesting it.

Then commit the record on main (the user's usual rules: main only, the session's commit
trailers):
```bash
git add pytests/self_gravity/cgols/cost/incoming/<file>.json
git commit -m "cgols cost: record <tag> (<status>, <gpus> x <gpu type>)"
```

## 2. Automatic ingest (every time, right after recording)

```bash
cd /export/home/bschuber/astronomix
git pull --rebase                      # another session may have ingested meanwhile
cd pytests/self_gravity/cgols/cost
python cgols_cost_calc.py ingest --auto
```
`--auto` applies a record only when no judgement is needed: a **complete** 75 Myr run whose action is
ADD / REPLACE (or a new chemistry / C + cooling cell), or a **benchmark** that fills a GPU type the setup has
no data for at all and whose s/step excludes compilation (it goes in as BENCHMARKED, never MEASURED) - in
both cases only if it does not make more GPUs slower than fewer.
A record equal to the table's value within 10 % is archived as NO CHANGE. Everything else stays in
`incoming/` as **HELD**: crashed / partial / benchmark runs, other cooling curves or non-Pallas model B,
fp64 non-chemistry runs, a value more than 10 % off the table's measured one, a "more GPUs but slower"
conflict.

Held records are listed on the artifact page under "Waiting for review" (marked NOT INCLUDED, with the
reason), so the page changes whenever a record is added, applied or held. If the last line says
`ARTIFACT PAGE CHANGED`:
1. Republish the artifact (the link must show the new numbers): Artifact tool, `action: "publish"`,
   `file_path` = `/export/home/bschuber/astronomix/pytests/self_gravity/cgols/cost/cgols_cost_artifact.html`,
   `url` = **https://claude.ai/artifact/445nCQuuZ8s7W7imYsZ4r2** (do `action: "read"` on that url first if
   this session has not published it).
2. Commit `cgols_cost_table.json`, `COST_TABLE.md`, `cgols_cost_calculator.html`, `cgols_cost_artifact.html`
   and the records moved to `incoming/ingested/` in one commit; push as usual.

Tell the user in one or two lines: what was recorded, what was APPLIED (with the new number), and what
is HELD and why. Held records wait for the user; do not force them in.

## 3. Manual ingest (only when the user asks, e.g. for held records)

```bash
cd /export/home/bschuber/astronomix/pytests/self_gravity/cgols/cost
python cgols_cost_calc.py ingest           # dry run: one line per record
python cgols_cost_calc.py ingest --apply   # update table, rebuild COST_TABLE.md + HTML, archive
```

What the rules do (show the dry run to the user before `--apply`; `--auto` uses the same rules):
- `complete` -> MEASURED layout (GPU count x GPU type); `bench` -> BENCHMARKED.
- A new layout is ADDED; an existing one is REPLACED only if the new flag is better
  (MEASURED beats BENCHMARKED beats EXTRAPOLATED); otherwise KEEP with the % difference, worth
  mentioning if it is large (>10 %).
- A MEASURED record also sets the cell's step count if that was not measured yet.
- Chemistry runs (KROME, `CGOLS_CHEMISTRY=1`, fp64) are model B with the KROME network in place of
  the KI02 cooling curve: record them with `-m b` (the parser accepts B without a cooling-curve line
  for them); they are their own model `Bchem` (e.g. `FD|Bchem|512`, shown as "B + chemistry"); a
  complete one creates its cell if missing. `ingest --only TAG...` folds in only the given runs. Fill in
  memory if the record has none (it prints `WARNING memory unknown`) - ask the recording session.
- Model C with radiative cooling (`CGOLS_FEEDBACK=clusters` + `CGOLS_COOLING=1`; record it with `-m c --force`)
  is its own model `Ccool` ("C + KI02 cooling"); a complete KI02 + Pallas-cooling run creates its cell. Other
  curves (e.g. CIE) or non-Pallas cooling are skipped, as for model B.
- Model C cells are split by **cluster count** (`CGOLS_NUM_CLUSTERS`, default 16; always pass it in `--env`):
  `C` / `Ccool` = 16 clusters, other counts get the suffix `n<count>` (`FD|Cn1000|2048`, `FD|Ccooln128|512`).
  A complete run with a new count creates its cell; the page has a Clusters selector and column.
  `estimate`/`compare` take `--clusters N`.
- Chemistry cells are split by **reaction solver** (`CGOLS_CHEM_SOLVER`, default `kernel`; always pass it in `--env`):
  `Bchem` = kernel, `Bchem_hybrid`, `Bchem_emulator`. A complete run with a solver the table lacks at that resolution
  creates its cell (record it as `complete`, not `partial`). `estimate`/`compare` take `--chem-solver`.
- SKIPPED automatically: other fp64 runs, model B without Pallas cooling, cells not in the table.
- `crashed`/`partial`: REPORT ONLY; stays in `incoming/`. Changing a cell's status (e.g.
  `fails`) or note is a decision for the user.
- Every setup has both an H200 and a B200 value: `build` converts the GPU type a setup was not run on
  (`derived: "gpu"`, EXTRAPOLATED; B200 = H200 / 1.5 for hydro, / 1.2 for chemistry, `GPU_RATIO` in
  `cgols_cost_calc.py`). A real record of that GPU count and type replaces the conversion; a benchmark still counts
  as filling a missing GPU type for `--auto`.
- B200/H100 layouts only show up when that platform is chosen in the calculator; the H200
  packing factors (several small runs per GPU) are not applied to other GPU types.

To look at the result: `python cgols_cost_calc.py compare -s fd fv -m b -r 256 512 --platform horeka
horeka_b200 -n 100 -N 8 --sort` (all combinations side by side), or the "Compare" section of the
HTML page (pinned setups + cost-vs-resolution chart, H200 vs B200 view).

After `--apply`: republish the artifact and commit exactly as in step 2, then offer to report the change
to the status-page manager (`/cgols-status-report`).
