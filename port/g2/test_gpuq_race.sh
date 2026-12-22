#!/bin/bash
# Test of gpuq.sh's holder race check with a fake nvidia-smi and a fake python (no GPU, no JAX).
# GPU 0: always 5000 MiB used (never free). GPU 1 (GPU-1111): free unless an app is registered on it.
# Apps are lines "<uuid>, <pid>" in $F/apps; only live PIDs are listed. The fake python registers the holder
# on the GPU of CUDA_VISIBLE_DEVICES; if $F/race exists, it also moves the intruder line from it into apps
# (someone takes the card at the moment our holder starts).
set -u
G=/export/scratch/bschuber/port_tools/g2
W=${GPUQ_UNDER_TEST:-/export/scratch/bschuber/worktrees/port_g2/pytests/self_gravity/cgols/gpuq}
F=${GPUQ_TEST_DIR:-$G/gpuq_race}
[ -e "$F" ] && { echo "$F exists: use a fresh folder"; exit 2; }
mkdir -p "$F/bin"
touch "$F/apps"
cat > "$F/bin/nvidia-smi" <<'EOS'
#!/bin/bash
F=${GPUQ_TEST_DIR:-/export/scratch/bschuber/port_tools/g2/gpuq_race}
live(){ while IFS=', ' read -r u p; do [ -n "$p" ] && kill -0 "$p" 2>/dev/null && echo "$u, $p"; done < "$F/apps"; }
case "$*" in
  *query-compute-apps=gpu_uuid,pid*) live ;;
  *query-compute-apps=gpu_uuid*) live | cut -d, -f1 ;;
  *query-gpu=index,uuid,memory.used*) echo "0, GPU-0000, 5000"
     if live | grep -q GPU-1111; then echo "1, GPU-1111, 600"; else echo "1, GPU-1111, 3"; fi ;;
  *query-gpu=index,uuid*) echo "0, GPU-0000"; echo "1, GPU-1111" ;;
esac
EOS
cat > "$F/bin/python" <<'EOS'
#!/bin/bash
F=${GPUQ_TEST_DIR:-/export/scratch/bschuber/port_tools/g2/gpuq_race}
case "${1:-}" in
  */holder.py)
    uuid=$([ "$CUDA_VISIBLE_DEVICES" = 1 ] && echo GPU-1111 || echo GPU-0000)
    echo "$uuid, $$" >> "$F/apps"
    echo "$$" >> "$F/holders"
    if [ -e "$F/race" ]; then cat "$F/race" >> "$F/apps"; rm -f "$F/race"; fi
    sleep 1; touch "$GPUQ_READY_FILE"
    exec sleep 600 ;;
  *) exec /usr/bin/python3 "$@" ;;
esac
EOS
chmod +x "$F/bin/"*
export PATH="$F/bin:$PATH" FREE_GPUS_POLL=1 GPUQ_CTX_TIMEOUT=20
pass=0; fail=0
check(){ if eval "$2"; then echo "PASS $1"; pass=$((pass+1)); else echo "FAIL $1"; fail=$((fail+1)); fi; }
newq(){ Q=$F/q_$1; mkdir -p "$Q/pending"; printf 'echo "job ran on GPU $CUDA_VISIBLE_DEVICES"\n' > "$Q/pending/010_job.sh"; }
holders_alive(){ local n=0 p; for p in $(cat "$F/holders" 2>/dev/null); do kill -0 "$p" 2>/dev/null && n=$((n+1)); done; echo $n; }

# 1. fixed GPU 1, no race: the job runs, the holder is gone afterwards
newq fixed_ok
GPUQ_DIR=$Q GPU=1 timeout 60 bash "$W/gpuq.sh"; rc=$?
check "fixed GPU, free card: rc 0" '[ $rc = 0 ]'
check "fixed GPU, free card: job ran on GPU 1" 'grep -q "job ran on GPU 1" $Q/logs/010_job.log'
check "fixed GPU, free card: only-holder line logged" 'grep -q "holder pid .* is the only compute process" $Q/gpuq.log'
check "fixed GPU, free card: no holder left" '[ "$(holders_alive)" = 0 ]'

# 2. fixed GPU 1, race: someone takes the card as our holder starts -> holder stopped, exit 3, job not run
newq fixed_race
sleep 30 & intruder=$!; echo "GPU-1111, $intruder" > "$F/race"
GPUQ_DIR=$Q GPU=1 timeout 60 bash "$W/gpuq.sh" 2> "$F/fixed_race.err"; rc=$?
check "fixed GPU, race: rc 3" '[ $rc = 3 ]'
check "fixed GPU, race: clear message" 'grep -q "shared with another compute process" $F/fixed_race.err'
check "fixed GPU, race: RACE logged with both pids" 'grep -q "RACE: GPU 1 (GPU-1111) has other compute processes" $Q/gpuq.log'
check "fixed GPU, race: holder stopped by pid (logged)" 'grep -q "stopping holder pid" $Q/gpuq.log'
check "fixed GPU, race: job NOT run" '[ -e $Q/pending/010_job.sh ] && [ ! -e $Q/logs/010_job.log ]'
check "fixed GPU, race: no holder left" '[ "$(holders_alive)" = 0 ]'
check "fixed GPU, race: intruder untouched" 'kill -0 $intruder'
kill "$intruder"; wait "$intruder" 2>/dev/null

# 3. waiter (GPU=auto), race on the first try: back to waiting while the intruder holds the card,
#    then the card is free again -> holder verified -> job runs on GPU 1
newq auto_race
sleep 6 & intruder=$!; echo "GPU-1111, $intruder" > "$F/race"
GPUQ_DIR=$Q GPU=auto timeout 90 bash "$W/gpuq.sh"; rc=$?
check "waiter, race: rc 0" '[ $rc = 0 ]'
check "waiter, race: RACE logged" 'grep -q "RACE: GPU 1" $Q/gpuq.log'
check "waiter, race: back to waiting" 'grep -q "back to waiting" $Q/gpuq.log'
check "waiter, race: two holder starts" '[ "$(grep -c "holder started pid" $Q/gpuq.log)" = 2 ]'
check "waiter, race: job ran on GPU 1 after the intruder left" 'grep -q "job ran on GPU 1" $Q/logs/010_job.log'
check "waiter, race: job started only after verification" \
  '[ "$(grep -n "only compute process" $Q/gpuq.log | cut -d: -f1)" -lt "$(grep -n "start 010_job" $Q/gpuq.log | cut -d: -f1)" ]'
check "waiter, race: no holder left" '[ "$(holders_alive)" = 0 ]'
wait "$intruder" 2>/dev/null

# 4. handover: our own process holds GPU 1; the holder starts, our process exits, then the check passes
newq handover
sleep 3 & ours=$!; echo "GPU-1111, $ours" >> "$F/apps"
GPUQ_DIR=$Q GPU=1 timeout 60 bash "$W/gpuq.sh" "$ours"; rc=$?
check "handover: rc 0" '[ $rc = 0 ]'
check "handover: checked after our pid exited" \
  '[ "$(grep -n "pid $ours exited" $Q/gpuq.log | cut -d: -f1)" -lt "$(grep -n "only compute process" $Q/gpuq.log | cut -d: -f1)" ]'
check "handover: job ran" 'grep -q "job ran on GPU 1" $Q/logs/010_job.log'

# 5. handover, but a stranger is on the card too when our process exits -> exit 3, no job
newq handover_race
sleep 3 & ours=$!; sleep 30 & stranger=$!
printf 'GPU-1111, %s\nGPU-1111, %s\n' "$ours" "$stranger" >> "$F/apps"
GPUQ_DIR=$Q GPU=1 timeout 60 bash "$W/gpuq.sh" "$ours" 2> /dev/null; rc=$?
check "handover with a stranger: rc 3" '[ $rc = 3 ]'
check "handover with a stranger: job NOT run" '[ ! -e $Q/logs/010_job.log ]'
check "handover with a stranger: no holder left" '[ "$(holders_alive)" = 0 ]'
kill "$stranger"; wait "$stranger" 2>/dev/null

# 6. fixed GPU 0 (busy): refused before any holder starts
newq busy
before=$(wc -l < "$F/holders")
GPUQ_DIR=$Q GPU=0 timeout 30 bash "$W/gpuq.sh" 2> /dev/null; rc=$?
check "busy card: refused (rc 1), no holder started" '[ $rc = 1 ] && [ "$(wc -l < $F/holders)" = "$before" ]'

echo "$pass passed, $fail failed"
[ "$fail" = 0 ]
