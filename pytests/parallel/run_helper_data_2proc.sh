#!/usr/bin/env bash
# Two-process CPU run of the sharded helper-data build (_helper_data_two_processes.py): two JAX processes on
# localhost with one CPU device each, gloo collectives.
#
#   pytests/parallel/run_helper_data_2proc.sh LOGBASE REFERENCE.npz
#
# REFERENCE.npz holds the single-process build (written by test_helper_data_two_processes.py). Each process gets
# its own few cores (CORES_0 / CORES_1, default the first four and the next four cores this shell may use) and a
# time limit (TIMEOUT seconds, default 300; killed 30 s later if it does not stop), so a hang ends. The logs are
# written to LOGBASE.proc0.log and LOGBASE.proc1.log; process 0's is printed. Exit code: non-zero if either process
# fails or times out, or a FAIL line appears.
set -u

if [ $# -ne 2 ]; then
    echo "usage: $0 LOGBASE REFERENCE.npz" >&2
    exit 2
fi
LOGBASE=$1
REFERENCE=$2
mkdir -p "$(dirname "$LOGBASE")"
TIMEOUT=${TIMEOUT:-300}
PYTHON=${PYTHON:-python}
if [ -z "${CORES_0:-}" ] || [ -z "${CORES_1:-}" ]; then
    # the first eight cores this shell may use (inside a `taskset -c` range), four per process
    read -r CORES_0 CORES_1 < <("$PYTHON" -c "import os; c = sorted(os.sched_getaffinity(0)); \
print(','.join(map(str, c[:4])), ','.join(map(str, c[4:8] or c[:4])))")
fi
SCRIPT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_helper_data_two_processes.py"

export JAX_PLATFORMS=cpu
export CUDA_VISIBLE_DEVICES=
PORT=$("$PYTHON" -c "import socket; s = socket.socket(); s.bind(('localhost', 0)); print(s.getsockname()[1])")

LOGS=()
PIDS=()
for ID in 0 1; do
    CORES_VAR="CORES_$ID"
    LOG="$LOGBASE.proc$ID.log"
    LOGS+=("$LOG")
    timeout --kill-after=30 "$TIMEOUT" nice -n 10 taskset -c "${!CORES_VAR}" \
        "$PYTHON" "$SCRIPT" --reference "$REFERENCE" --coordinator "localhost:$PORT" \
        --num-processes 2 --process-id "$ID" > "$LOG" 2>&1 &
    PIDS+=($!)
done

STATUS=0
for ID in 0 1; do
    wait "${PIDS[$ID]}"
    CODE=$?
    if [ "$CODE" -ne 0 ]; then
        echo "process $ID exited with $CODE$([ "$CODE" -eq 124 ] || [ "$CODE" -eq 137 ] && echo ' (timeout)') -- log ${LOGS[$ID]}" >&2
        STATUS=1
    fi
done

cat "${LOGS[0]}"
if grep -q "^FAIL" "${LOGS[@]}"; then
    STATUS=1
fi
if ! grep -q "^PASS: all checks" "${LOGS[0]}"; then
    echo "no summary line from process 0" >&2
    STATUS=1
fi
exit $STATUS
