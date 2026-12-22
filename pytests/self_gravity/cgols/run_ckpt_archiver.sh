#!/bin/bash
#SBATCH --job-name=ckpt_archiver
#SBATCH --account=hk-project-pai00101
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=1-02:00:00
#SBATCH --output=ckpt_archiver_%j.out

# Keep every checkpoint of a run that prunes to its newest CGOLS_CHECKPOINT_KEEP:
# hardlink each completed step dir of cgols_checkpoints<TAG> into
# cgols_checkpoints<TAG>_archive (cp -al: no data copied, no extra space until
# the run deletes its own entry). Polls every 5 min while the watched jobs are
# queued or running, then does a final pass and exits. A step counts as
# completed once Orbax has written its _CHECKPOINT_METADATA (it commits by
# renaming a temporary dir, so a digit-only dir is final). The record of the
# legs' switches beside the run's checkpoints (<checkpoint dir>.numerics.json,
# written by cgols.py; older runs have none) is copied along on every pass: a
# leg replaces it when it starts.
#   sbatch --export=ALL,ARCHIVE_TAG=_B2048,ARCHIVE_WATCH_JOBS=144754 run_ckpt_archiver.sh
TAG="${ARCHIVE_TAG:?set ARCHIVE_TAG}"
JOBS="${ARCHIVE_WATCH_JOBS:?set ARCHIVE_WATCH_JOBS}"
W=/hfs2/work/workspace/scratch/hd_ah321-cgols
C="$W/cgols_checkpoints$TAG"
A="${C}_archive"
mkdir -p "$A"

archive_once() {
    local d
    for d in $(ls "$C" 2>/dev/null | grep -x '[0-9][0-9]*'); do
        [ -e "$A/$d" ] && continue
        [ -e "$C/$d/_CHECKPOINT_METADATA" ] || continue
        if cp -al "$C/$d" "$A/.$d.tmp" && mv "$A/.$d.tmp" "$A/$d"; then
            echo "$(date -Is) archived $d"
        else
            echo "$(date -Is) FAILED to archive $d" >&2
            rm -rf "$A/.$d.tmp"
        fi
    done
    if [ -e "$C.numerics.json" ]; then
        cp -p "$C.numerics.json" "$A.numerics.json" || echo "$(date -Is) FAILED to copy $C.numerics.json" >&2
    fi
}

echo "$(date -Is) watching jobs $JOBS, $C -> $A"
while true; do
    archive_once
    active=$(squeue -h -j "$JOBS" -t PD,R,CG 2>/dev/null | wc -l)
    [ "$active" -eq 0 ] && break
    sleep 300
done
archive_once
echo "$(date -Is) watched jobs gone; archive: $(ls "$A" | grep -cx '[0-9][0-9]*') step dirs"
