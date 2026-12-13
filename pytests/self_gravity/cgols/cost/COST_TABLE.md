# CGOLS run cost table (H200)

Generated from `cgols_cost_table.json` (updated 2026-12-13) by `python cgols_cost_calc.py build`; do not edit by hand.

One run, box N²×2N, to 75 Myr. M = measured full run, B = benchmarked, E = extrapolated (flag of steps / of s/step). Wall and GPU-h include compile and I/O.

| scheme | model | N | GPU | GPUs | steps | s/step | wall | GPU-h | GPU-h/Myr | GiB/GPU | frames GB | ckpt GB | flags | status / note | source |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| FD | A | 128 | H200 | 1 | 4,964 | 0.0198 | 2 min | 0.03 | 0.000364 | 0.66 | 0.03 | 0.09 | M/M |  | _A128s1 local, no ckpts: cgols_logs/diagnostics/run_A128s1_console.log (s2, s3 identical) |
| FD | A | 256 | H200 | 1 | 10,306 | 0.112 | 19 min | 0.32 | 0.00428 | 4.79 | 0.25 | 0.71 | M/M |  | _A256s1 local, no ckpts: cgols_logs/diagnostics/run_A256s1_console.log; steps from _A256 (run_A256_console.log) |
| FD | A | 512 | H200 | 1 | 20,831 | 1.003 | 5.8 h | 5.80 | 0.0774 | ~27 | 1.98 | 5.63 | M/M |  | _A512 local, 60 ckpts: run_A512_console.log:20880 (5.81 h) |
| FD | A | 512 | H200 | 2 | 20,831 | 0.559 | 3.2 h | 6.47 | 0.0863 | ~14 | 1.98 | 5.63 | M/M |  | _A512s1 HoreKa job 117181 (1,2,1,1): 3.23 h, 6.46 GPU-h |
| FD | A | 1024 | H200 | 4 | 42,341 | 2.434 | 28.6 h | 114.51 | 1.53 | ~75.5 | 7.93 | 45.3 | M/E |  | C1024 4-GPU bench (HoreKa pre-test 133267, 17 Nov, current code: 2.48 s/step, 77,307 MiB) x A/C per step on 8 GPUs (1.314/1.339 = 0.981); replaces the 15 Oct bench 78397 (2.10 s/step), which predates the PP-WENO / dual-energy / WENO-Z numerics |
| FD | A | 1024 | H200 | 8 | 42,341 | 1.314 | 15.5 h | 123.64 | 1.65 | 69 | 7.93 | 45.3 | M/M |  | _A1024 HoreKa job 93951 (8 GPUs, 1 node): 15.46 h, 123.7 GPU-h; nvidia-smi 66-71 GiB (gpu_93951.csv); seed rerun 127497 (2 nodes) 1.295 s/step |
| FD | A | 2048 | H200 | 32 | 92,826 | 2.777 | 3.0 d | 2,291.36 | 30.6 | ~76 | 31.7 | 362.5 | M/M |  | _A2048 HoreKa legs 96655+96657 (8 nodes, 1,8,4,1): 71.6 h, 2,292 GPU-h (+780 lost to a failed leg); steps cgols_diag_A2048.log, wall from memory note cgols-a2048-plan / cgols_fvfd_synthesis.py:196 |
| FV | A | 128 | H200 | 1 | 3,820 | 0.0094 | 36 s | 0.01 | 0.000133 | 0.62 | 0.03 | 0.08 | M/M |  | _A128fvs1 local, no ckpts: cgols_logs/diagnostics/run_A128fvs1_console.log |
| FV | A | 256 | H200 | 1 | 7,823 | 0.0254 | 3 min | 0.06 | 0.000736 | 4.91 | 0.25 | 0.6 | M/M |  | _A256fvs1 local, no ckpts: cgols_logs/diagnostics/run_A256fvs1_console.log |
| FV | A | 512 | H200 | 1 | 16,281 | 0.219 | 59 min | 0.99 | 0.0132 | ~39 | 1.98 | 4.76 | M/M |  | _A512fvf32 local, 15 ckpts: run_A512fvf32_console.log:16332 (0.99 h) |
| FV | A | 1024 | H200 | 4 | 33,359 | 0.523 | 4.8 h | 19.39 | 0.258 | 89.6 | 7.93 | 38.3 | M/M |  | _A1024fv HoreKa job 106337 (1,2,2,1): 4.85 h, 19.4 GPU-h; reruns 112110/117180/127474/127475 within 1%; memory 91,768 MiB bench |
| FV | A | 2048 | H200 | 32 | 68,952 | 0.572 | 11.0 h | 350.58 | 4.67 | ~90 | 31.7 | 305.6 | M/M |  | _A2048fv HoreKa job 112293 (8 nodes): 10.95 h, 350 GPU-h; seed rerun 127485 11.21 h |
| FD | B | 128 | H200 | 1 | 2,151 | 0.0272 | 59 s | 0.02 | 0.000217 | 0.66 | 0.03 | 0.09 | M/M |  | _B128cost compgpu12 2026-12-05, Pallas cooling, no ckpts: 58.5 s / 2,151 steps; cgols_logs/run_B128cost_console.log, cgols_diag_B128cost.log |
| FD | B | 256 | B200 | 1 | 8,534 | 0.07584 | 11 min | 0.18 | 0.0024 | 5.1 | 0.25 | 0.72 | M/M |  | _B256b200t1 horeka_b200 jobs [143854] (20abca6 (astronomix-bseries-b200 copy)), 647.2 s / 8,534 steps; record incoming/ingested/2026-12-05_B256b200t1_job143854.json |
| FD | B | 256 | H200 | 1 | 8,534 | 0.1157 | 16 min | 0.27 | 0.00366 | 4.8 | 0.25 | 0.72 | M/M |  | _B256cost compgpu12 2026-12-05, Pallas cooling, no ckpts: 987.2 s / 8,534 steps; cgols_logs/run_B256cost_console.log |
| FD | B | 512 | H200 | 1 | 20,052 | 1.03 | 5.7 h | 5.74 | 0.0765 | ~38 | 1.98 | 5.71 | M/E |  | Pallas cooling: FD-A512 1-GPU (1.003 s/step) x B256cost/A256 per step (1.03); memory = B256cost x 8 |
| FD | B | 512 | H200 | 2 | 20,052 | 0.576 | 3.2 h | 6.42 | 0.0856 | ~19 | 1.98 | 5.71 | M/E |  | Pallas cooling: FD-A512 2-GPU (0.559 s/step, job 117181) x 1.03 |
| FD | B | 1024 | H200 | 4 | 41,911 | 2.53 | 29.5 h | 117.82 | 1.57 | ~116 | 7.93 | 45.6 | M/M |  | _B1024 (KI02, Pallas cooling) HoreKa job 130591: 29.5 h, ~118 GPU-h (memory note only); memory = 2 x the 8-GPU smoke |
| FD | B | 1024 | H200 | 8 | 41,911 | 1.27 | 14.8 h | 118.28 | 1.58 | 57.8 | 7.93 | 45.6 | M/B |  | 2-node smoke 134332 (1,309 steps to 6.2 Myr, early time only) x measured steps; 59,207 MiB compiled |
| FD | B | 2048 | B200 | 32 | 85,958 | 1.87747 | 44.8 h | 1,434.52 | 19.1 | 101.3 | 31.7 | 344 | M/M |  | _B2048 horeka_b200 jobs [144754, 146535] (20abca6 + horeka2arm + token workspace check + 5dd4a0f (astronomix-bseries-b200)), 161,383.3 s / 85,958 steps; record incoming/ingested/2026-12-09_B2048_job144754.json |
| FD | B | 2048 | H200 | 32 | 85,958 | 3.117 | 3.1 d | 2,381.61 | 31.8 | ~116 | 31.7 | 344 | M/E |  | measured B2048 on 32 GB200 (1.877 s/step, whole run) x the measured H200/GB200 per-step ratio 1.66 from identical 1024^3 2-node tests (H200 smoke 134332 1.35 s/step vs GB200 repeat 0.81 s/step, busy span, first ~6-8 Myr); the earlier value 2.54 (2 x the H200 smoke alone) missed the late-time slowdown |
| FD | C | 128 | H200 | 1 | 5,650 | 0.0198 | 2 min | 0.03 | 0.000414 | ~0.7 | 0.03 | 0.09 | E/E | not recommended | FD-A128 x C/A ratio |
| FD | C | 256 | H200 | 1 | 11,547 | 0.179 | 34 min | 0.57 | 0.00766 | ~5 | 0.25 | 0.73 | M/M |  | _C256 local: steps cgols_diag_C256.log, wall 0.573 h from memory note cgols-model-c-todo |
| FD | C | 512 | H200 | 1 | 24,179 | 0.914 | 6.1 h | 6.14 | 0.0819 | ~28 | 1.98 | 5.73 | M/M |  | _C512 local, 15 ckpts: run_C512_console.log:24280 (6.14 h) |
| FD | C | 1024 | B200 | 4 | 51,737 | 1.3967 | 20.1 h | 80.29 | 1.07 | 90.1 | 7.93 | 46 | M/B |  | _nbench_n1000a horeka_b200 jobs [154662] (90c26e6), 164.3 s / 100 steps; record incoming/ingested/2026-12-11_nbench_n1000a_job154662.json |
| FD | C | 1024 | H200 | 4 | 51,737 | 2.48 | 35.6 h | 142.56 | 1.9 | 75.5 | 7.93 | 46 | M/B |  | HoreKa pre-test 133267 (77,307 MiB) x measured steps |
| FD | C | 1024 | H200 | 8 | 51,737 | 1.339 | 19.2 h | 153.95 | 2.05 | ~69 | 7.93 | 46 | M/M |  | _C1024 HoreKa job 112298 (8 GPUs, 1 node): 19.24 h, 153.9 GPU-h; N=1000 local-kernel variant 1.338 s/step |
| FD | C | 2048 | H200 | 32 | 115,859 | 3.03461 | 4.1 d | 3,125.22 | 41.7 | ~105 | 31.7 | 365 | M/M |  | _C2048 horeka jobs [134238, 134239, 154424] (90c26e6), 351,586 s / 115,859 steps (344,400 s of it ESTIMATED: legs 1-2 ended at the 48 h limit and print no wall time; estimated as 2 x (48 h - 10 min start-up)). The time of the steps redone after the two restarts (~1.25 Myr each) is included, the steps are not, so s/step is ~2-3 % high; record incoming/ingested/2026-12-12_C2048_job134238.json |
| FV | B | 128 | H200 | 1 | 6,899 | 0.0109 | 1 min | 0.02 | 0.000279 | 0.62 | 0.03 | 0.08 | E/M | fails | _B128fvcost compgpu12 2026-12-05 (Pallas cooling): 47.4 s / 4,351 steps to 47 Myr; cgols_logs/run_B128fvcost_console.log |
| FV | B | 256 | H200 | 1 | 25,996 | 0.0325 | 14 min | 0.23 | 0.00313 | 4.91 | 0.25 | 0.6 | E/M | fails | _B256fvcost compgpu12 2026-12-05 (Pallas cooling): 507.3 s / 15,632 steps to 45 Myr; cgols_logs/run_B256fvcost_console.log |
| FV | B | 512 | H200 | 1 | 15,670 | 0.33 | 1.4 h | 1.44 | 0.0192 | ~40 | 1.98 | 4.8 | E/E | fails | placeholder (FV-A x FD B/A ratios); FV-B never ran this far - it crashed at 128/256 |
| FV | B | 1024 | H200 | 4 | 33,020 | 0.63 | 5.8 h | 23.11 | 0.308 | ~90 | 7.93 | 38.3 | E/E | fails | placeholder (FV-A x FD B/A ratios); FV-B never ran this far - it crashed at 128/256 |
| FV | B | 2048 | H200 | 32 | 68,260 | 0.69 | 13.1 h | 418.66 | 5.58 | ~90 | 31.7 | 305.6 | E/E | fails | placeholder (FV-A x FD B/A ratios); FV-B never ran this far - it crashed at 128/256 |
| FV | C | 128 | H200 | 1 | 4,350 | 0.0094 | 41 s | 0.01 | 0.000151 | ~0.7 | 0.03 | 0.08 | E/E | not recommended | FV-A128 x C/A |
| FV | C | 256 | H200 | 1 | 8,760 | 0.0333 | 5 min | 0.08 | 0.00108 | ~5 | 0.25 | 0.6 | E/E | never run | FV-A256 x C/A |
| FV | C | 512 | H200 | 1 | 18,890 | 0.219 | 1.1 h | 1.15 | 0.0153 | ~40 | 1.98 | 4.8 | E/E | never run | FV-A512 x C/A |
| FV | C | 1024 | H200 | 4 | 40,700 | 0.533 | 6.0 h | 24.10 | 0.321 | ~90 | 7.93 | 38.3 | E/E | never run | FV-A1024 x C/A |
| FV | C | 2048 | H200 | 32 | 84,100 | 0.583 | 13.6 h | 435.82 | 5.81 | ~90 | 31.7 | 305.6 | E/E | never run | FV-A2048 x C/A |
| FD | Bchem | 256 | H200 | 1 | 8,156 | 5.75462 | 13.0 h | 13.04 | 0.174 | ~57.2 | 1.28 | 5.41 | M/M |  | _chem256fuv_v3 compgpu12 jobs - (6bbf78f), 46,934.7 s / 8,156 steps; record incoming/ingested/2026-12-05_chem256fuv_v3.json; memory = 48,300 MiB compiled (5-step bench of the same code, per the record's note) + ~10 GiB Warp buffers outside XLA; GPU sharing after the start not checked |
| FD | Bchem | 512 | B200 | 4 | 20,234 | 6.86123 | 38.6 h | 154.26 | 2.06 | 91.1 | 5.2 | 40.8 | M/M |  | _chem512 horeka_b200 jobs [144775, 146725, 149055] (b8c84e4 + runner a4ec3e8 (astronomix-chem copy)), 138,830.1 s / 20,234 steps; record incoming/ingested/2026-12-10_chem512_job144775.json |
| FD | Ccool | 512 | H100 | 1 | 23,803 | 1.29695 | 8.6 h | 8.58 | 0.114 | ~47.7 | 1.983 | 5.766 | M/M |  | _C512cool horeka jobs [157865] (a4ec3e8+fuv_clusters_central.diff), 31,968.5 s / 24,649 steps; record incoming/ingested/2026-12-11_C512cool_job157865.json |
| FD | Ccool | 512 | H200 | 1 | 23,803 | 0.90695 | 6.0 h | 6.00 | 0.08 | 47.7 | 1.983 | 5.766 | M/M |  | _C512n128cool compgpu12 jobs - (a4ec3e8+fuv_clusters_central.diff), 21,588.2 s / 23,803 steps; record incoming/ingested/2026-12-06_C512n128cool.json |
| FD | Ccool | 128 | H200 | 1 | 5,562 | 0.0196 | 2 min | 0.03 | 0.000404 | ~0.7 | 0.03 | 0.09 | E/E | not recommended | model C at 128^3 (extrapolated, 1 x H200, 0.0198 s/step) x the C+cooling / C per-step ratio measured at 512^3 (0.992) |
| FD | Ccool | 256 | B200 | 1 | 11,443 | 0.087 | 17 min | 0.28 | 0.00369 | ~5 | 0.496 | 0.731 | M/M |  | _C256cool horeka_b200 jobs [157864] (a4ec3e8+fuv_clusters_central.diff), 995.5 s / 11,443 steps; record incoming/ingested/2026-12-11_C256cool_job157864.json |
| FD | Ccool | 256 | H200 | 1 | 11,443 | 0.1776 | 34 min | 0.56 | 0.00753 | ~5 | 0.496 | 0.731 | M/E |  | model C at 256^3 (measured, 1 x H200, 0.179 s/step) x the C+cooling / C per-step ratio measured at 512^3 (0.992) |
| FD | Ccool | 1024 | B200 | 4 | 50,932 | 1.3859 | 19.6 h | 78.43 | 1.05 | ~90.1 | 7.93 | 46 | E/E |  | model C at 1024^3 (benchmarked, 4 x B200, 1.3967 s/step) x the C+cooling / C per-step ratio measured at 512^3 (0.992) |
| FD | Ccool | 1024 | H200 | 4 | 50,932 | 2.4609 | 34.8 h | 139.27 | 1.86 | ~75.5 | 7.93 | 46 | E/E |  | model C at 1024^3 (benchmarked, 4 x H200, 2.48 s/step) x the C+cooling / C per-step ratio measured at 512^3 (0.992) |
| FD | Ccool | 1024 | H200 | 8 | 50,932 | 1.3287 | 18.8 h | 150.39 | 2.01 | ~69 | 7.93 | 46 | E/E |  | model C at 1024^3 (measured, 8 x H200, 1.339 s/step) x the C+cooling / C per-step ratio measured at 512^3 (0.992) |
| FD | Ccool | 2048 | H200 | 32 | 114,057 | 3.0112 | 4.0 d | 3,052.88 | 40.7 | ~105 | 31.7 | 365 | E/E |  | model C at 2048^3 (measured, 32 x H200, 3.03461 s/step) x the C+cooling / C per-step ratio measured at 512^3 (0.992) |
