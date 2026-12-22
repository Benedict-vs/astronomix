#!/bin/bash
# Copy the CGOLS chemistry runs to JARVIS ~/asgard/chemistry/<res>/<tag>/{checkpoints,frames}:
# _chem512 from the HoreKa workspace (streamed through compgpu12, nothing staged here) and the local
# 256^3 runs from compgpu12. One stream; every item verified by file names and sizes at both ends.
# Log: progress.log, MANIFEST lines: manifest.tsv (same columns as ~/asgard/MANIFEST.txt).
set -u
HK="ssh -o ControlPath=$HOME/.ssh/cm-hd_ah321@hk2-x86.scc.kit.edu-compgpu12 hd_ah321@hk2-x86.scc.kit.edu"
JV="ssh -o ControlPath=$HOME/.ssh/cm-jarvis -o ControlMaster=auto -o ControlPersist=4h jarvis"
WS=/hfs2/work/workspace/scratch/hd_ah321-cgols
DEST=/home/bschuber/asgard/chemistry
HERE=$(cd "$(dirname "$0")" && pwd)
LOG=$HERE/progress.log; MAN=$HERE/manifest.tsv; DONE=$HERE/done.txt
touch "$DONE"
listing() { find "$1" -type f -printf '%P %s\n' | sort; }

copy() {  # label, source side (hk|local), source dir, destination dir
    local label=$1 side=$2 src=$3 dst=$4 t0 t1 a b n bytes
    grep -qxF "$label" "$DONE" && return 0
    t0=$(date +%s.%N)
    if [ "$side" = hk ]; then
        $HK "tar -C '$src' -cf - ." | $JV "mkdir -p '$dst' && tar -C '$dst' -xf -" || { echo "$(date '+%F %T') FAILED $label" >> "$LOG"; return 1; }
        a=$($HK "cd '$src' && find . -type f -printf '%P %s\n' | sort")
    else
        tar -C "$src" -cf - . | $JV "mkdir -p '$dst' && tar -C '$dst' -xf -" || { echo "$(date '+%F %T') FAILED $label" >> "$LOG"; return 1; }
        a=$(cd "$src" && find . -type f -printf '%P %s\n' | sort)
    fi
    t1=$(date +%s.%N)
    b=$($JV "cd '$dst' && find . -type f -printf '%P %s\n' | sort")
    n=$(echo "$a" | grep -c .); bytes=$(echo "$a" | awk '{s += $2} END {print s}')
    if [ "$a" = "$b" ]; then ok=yes; echo "$label" >> "$DONE"; else ok=NO; fi
    printf '%s\t%s:%s\tjarvis:%s\t%s\t%s\t%s\t%s\tname+size\n' "$label" "$side" "$src" "$dst" "$n" "$bytes" \
        "$(echo "$t1 - $t0" | bc)" "$ok" >> "$MAN"
    echo "$(date '+%F %T') $label $n files $bytes bytes verified=$ok" >> "$LOG"
}

copy_record() {  # source side (hk|local), checkpoint dir, destination checkpoint dir: the switches of the run's legs
    # (<checkpoint dir>.numerics.json, written by cgols.py beside the checkpoints; older runs have none)
    local side=$1 src=$2.numerics.json dst=$3.numerics.json read_record record
    read_record="[ ! -e '$src' ] || cat '$src'"
    if [ "$side" = hk ]; then record=$($HK "$read_record"); else record=$(bash -c "$read_record"); fi \
        || { echo "$(date '+%F %T') FAILED $src" >> "$LOG"; return 1; }
    [ -n "$record" ] || return 0
    if printf '%s' "$record" | $JV "mkdir -p '$(dirname "$dst")' && cat > '$dst'" \
            && [ "$($JV "cat '$dst'")" = "$record" ]; then
        echo "$(date '+%F %T') $src copied, content verified" >> "$LOG"
    else
        echo "$(date '+%F %T') FAILED $src" >> "$LOG"; return 1
    fi
}

echo "$(date '+%F %T') start" >> "$LOG"
# 512^3 chemistry run (HoreKa): frames, then the 18 kept checkpoints
copy chem512/frames hk "$WS/frames/cgols_snapshots_chem512" "$DEST/512/chem512/frames"
for k in $($HK "ls $WS/cgols_checkpoints_chem512" | sort -n); do
    copy "chem512/ckpt/$k" hk "$WS/cgols_checkpoints_chem512/$k" "$DEST/512/chem512/checkpoints/$k"
done
copy_record hk "$WS/cgols_checkpoints_chem512" "$DEST/512/chem512/checkpoints"
# 256^3 chemistry runs (compgpu12): frames of v3, v2 (field per cell) and v2 (one Draine field); v3 checkpoints
copy chem256fuv_v3/frames local /export/scratch/bschuber/frames/cgols_snapshots_chem256fuv_v3 "$DEST/256/chem256fuv_v3/frames"
copy chem256fuv_v2/frames local /export/scratch/bschuber/frames/cgols_snapshots_chem256fuv_v2 "$DEST/256/chem256fuv_v2/frames"
copy chem256_v2/frames local /export/scratch/bschuber/frames/cgols_snapshots_chem256_v2 "$DEST/256/chem256_v2/frames"
for k in $(ls /export/scratch/bschuber/cgols_checkpoints_chem256fuv_v3 | sort -n); do
    copy "chem256fuv_v3/ckpt/$k" local "/export/scratch/bschuber/cgols_checkpoints_chem256fuv_v3/$k" "$DEST/256/chem256fuv_v3/checkpoints/$k"
done
copy_record local /export/scratch/bschuber/cgols_checkpoints_chem256fuv_v3 "$DEST/256/chem256fuv_v3/checkpoints"
echo "$(date '+%F %T') ALL DONE ($(grep -c . "$DONE") items verified)" >> "$LOG"
