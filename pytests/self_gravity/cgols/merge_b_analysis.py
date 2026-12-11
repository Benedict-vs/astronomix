"""Merge per-process caches of the model-B checkpoint analyses (run_horeka_b_analysis.sh).

  python merge_b_analysis.py emission out.npz part0.npz part1.npz ... [--map-time-myr 60]
  python merge_b_analysis.py coollen  out.npz part0.npz part1.npz ...
  python merge_b_analysis.py wind     out.npz part0.npz part1.npz ...   (cgols_b_wind.py step ranges)

emission: per_snapshot__* arrays concatenated in snapshot order; the full maps
(map__*) come from the part whose map snapshot is closest to the requested map
time (--map-time-myr, default 60 as in cgols_emission.py; meta__map_time_myr is the
stored snapshot's own time) (every part stores the maps of its own closest snapshot); meta__* from it.
coollen: step / time_myr / histogram concatenated in step order; the map<step>__*
arrays of every part kept (each part has those of its own map steps).
"""
import os
import sys

import numpy as np


def emission(out, parts, target=60.0):
    data = [dict(np.load(p)) for p in parts if os.path.exists(p)]
    if len(data) != len(parts):
        raise SystemExit(f"missing parts: {[p for p in parts if not os.path.exists(p)]}")
    index = np.concatenate([d["snapshot_index"] for d in data])
    order = np.argsort(index)
    if len(np.unique(index)) != len(index):
        raise SystemExit("duplicate snapshots across parts")

    def map_distance(d):
        i = int(d["meta__map_snapshot_index"])
        t = d["per_snapshot__time_myr"][list(d["snapshot_index"]).index(i)]
        return abs(t - target)

    best = min(data, key=map_distance)
    merged = {k: v for k, v in best.items() if k.startswith(("map__", "meta__"))}
    merged["snapshot_index"] = index[order]
    for key in data[0]:
        if key.startswith("per_snapshot__"):
            merged[key] = np.concatenate([d[key] for d in data])[order]
    np.savez(out, **merged)
    print(f"merged {len(order)} snapshots -> {out}; maps of snapshot {int(best['meta__map_snapshot_index'])}")


def coollen(out, parts):
    data = [dict(np.load(p)) for p in parts]
    order = np.argsort(np.concatenate([d["step"] for d in data]))
    merged = dict(data[0])
    for key in ("step", "time_myr", "histogram"):
        merged[key] = np.concatenate([d[key] for d in data])[order]
    for d in data[1:]:
        merged.update({k: v for k, v in d.items() if k.startswith("map")})
    np.savez(out, **merged)
    print(f"merged {len(order)} snapshots -> {out}; maps {sorted({k.split('__')[0] for k in merged if k.startswith('map')})}")


def wind(out, parts):
    data = [dict(np.load(p)) for p in parts]
    step = np.concatenate([d["step"] for d in data])
    if len(np.unique(step)) != len(step):
        raise SystemExit("duplicate steps across parts")
    order = np.argsort(step)
    merged = {k: np.concatenate([d[k] for d in data])[order] for k in data[0]}
    np.savez(out, **merged)
    print(f"merged {len(order)} checkpoints -> {out}")


if __name__ == "__main__":
    args = sys.argv[3:]
    if sys.argv[1] == "emission" and "--map-time-myr" in args:
        i = args.index("--map-time-myr")
        emission(sys.argv[2], args[:i] + args[i + 2:], float(args[i + 1]))
    else:
        {"emission": emission, "coollen": coollen, "wind": wind}[sys.argv[1]](sys.argv[2], args)
