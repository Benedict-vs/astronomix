#!/bin/bash
# GPU hold queue for the SHARED compgpu12 node (8x H200): run a series of
# single-GPU jobs back to back on ONE fully free GPU without losing the card
# to another user between jobs.
#
# HOUSE RULE: we normally do NOT reserve GPUs. Use this only when the user has
# explicitly authorised holding a GPU for a defined set of jobs, take only a
# FULLY free card (no compute process, <1 GB used; this script refuses
# otherwise), and release it as soon as the jobs are done (the default: the
# queue exits and frees the GPU when pending/ is empty). Never piggyback on a
# busy card. See the memory note gpu-hold-queue.
#
# How it works: a tiny idle JAX process (holder.py, ~0.5 GB, preallocation
# off) keeps a compute context on the GPU for the whole lifetime of the
# queue, so "no compute process" checks (autocvd and friends) see the card as
# busy between our jobs. Jobs are bash scripts dropped into $GPUQ_DIR/pending/
# and run one at a time in name order with CUDA_VISIBLE_DEVICES=$GPU and
# GPUQ_GPU=$GPU; their output goes to $GPUQ_DIR/logs/<job>.log, and they move
# to done/ or failed/ by exit code. The event log is $GPUQ_DIR/gpuq.log.
#
#   GPU=2 setsid nohup bash gpuq.sh > /dev/null 2>&1 < /dev/null &
#   cp myjob.sh $GPUQ_DIR/pending/010_myjob.sh      # before or while it runs
#
# To wait for a card, start it with GPU=auto: it waits with free_gpus.sh --wait
# (polls every 30 s like autocvd and takes the first fully free card at once).
#
# Race check: a free card can be taken by someone else between the free check
# and our holder's CUDA context. Once the holder has its context (it touches
# a ready file), the card must show exactly ONE compute process, the holder
# (nvidia-smi --query-compute-apps by GPU uuid). Otherwise the holder is stopped
# by its PID, the event is logged, and gpuq goes back to waiting (GPU=auto) or
# exits with status 3 (fixed GPU). No job ever runs on a shared card. The same
# check runs when a dead holder is restarted between jobs.
#
#   GPU          index of the (fully free) GPU to hold, or auto  (required)
#   GPUQ_DIR     queue state dir, default $HOME/.gpuq/gpu$GPU  (NOT in the repo;
#                with GPU=auto: $HOME/.gpuq/gpuauto)
#   GPUQ_CTX_TIMEOUT  seconds to wait for the holder's context (default 300)
#   HOLD=1       keep the GPU while pending/ is empty (discouraged; pair it with
#                idle_release.sh, and remove $GPUQ_DIR/HOLD to release)
#   $1           optional PID of OUR process that currently uses the GPU: wait
#                for it to exit instead of requiring a free card (handover)
#
# Jobs inside the queue must NOT select a GPU themselves: autocvd would wait
# forever on our own holder. Put autocvd_shim/ first on PYTHONPATH (no-op
# autocvd) - CUDA_VISIBLE_DEVICES is already set. 512^3 CGOLS runs near the
# H200 limit also want XLA_PYTHON_CLIENT_PREALLOCATE=false
# XLA_PYTHON_CLIENT_ALLOCATOR=cuda_async XLA_PYTHON_CLIENT_MEM_FRACTION=0.98.
# Several queues on several GPUs can share a job list safely if each job takes
# an atomic lock first:  mkdir "$LOCKS/<run>" 2>/dev/null || exit 0
HERE=$(dirname "$(readlink -f "$0")")
GPU=${GPU:?set GPU=<index> or GPU=auto}; WAITPID=${1:-}
WAITER=0; [ "$GPU" = auto ] && WAITER=1
Q=${GPUQ_DIR:-$HOME/.gpuq/gpu$GPU}
mkdir -p "$Q"/{pending,running,done,failed,logs}
[ "${HOLD:-0}" = 1 ] && touch "$Q/HOLD"
log(){ echo "$(date -Is) $*" >> "$Q/gpuq.log"; }
[ "$WAITER" = 1 ] && [ -n "$WAITPID" ] && { echo "a handover PID needs a fixed GPU" >&2; exit 2; }

HOLDER=
start_holder(){
  READY="$Q/holder.ready"; rm -f "$READY"
  CUDA_VISIBLE_DEVICES=$GPU XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda GPUQ_READY_FILE="$READY" \
    setsid python "$HERE/holder.py" >> "$Q/logs/holder.log" 2>&1 < /dev/null & HOLDER=$!
  log "holder started pid $HOLDER on GPU $GPU"; }
stop_holder(){ [ -n "$HOLDER" ] || return 0; kill "$HOLDER" 2>/dev/null; wait "$HOLDER" 2>/dev/null; HOLDER=; }
gpu_uuid(){ nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F', *' -v g="$GPU" '$1 == g {print $2}'; }
compute_pids(){ nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader \
  | awk -F', *' -v u="$1" '$1 == u {print $2}' | sort -u | tr '\n' ' ' | sed 's/ $//'; }
# 0 when the holder has its context and is the only compute process on the card
verify_holder(){
  local uuid pids t=0
  uuid=$(gpu_uuid)
  [ -n "$uuid" ] || { log "GPU $GPU: no uuid from nvidia-smi"; return 1; }
  until [ -e "$READY" ]; do
    kill -0 "$HOLDER" 2>/dev/null || { log "holder pid $HOLDER died before its CUDA context"; return 1; }
    [ "$t" -ge "${GPUQ_CTX_TIMEOUT:-300}" ] && { log "holder pid $HOLDER: no CUDA context after ${t} s"; return 1; }
    sleep 1; t=$((t + 1))
  done
  for t in $(seq 1 30); do   # nvidia-smi may list the new context a moment later
    pids=$(compute_pids "$uuid")
    if [ "$pids" = "$HOLDER" ]; then log "GPU $GPU ($uuid): holder pid $HOLDER is the only compute process"; return 0; fi
    if [ -n "$(echo "$pids" | tr ' ' '\n' | grep -vx "$HOLDER")" ]; then
      log "RACE: GPU $GPU ($uuid) has other compute processes [$pids] besides holder pid $HOLDER"; return 1
    fi
    sleep 1
  done
  log "GPU $GPU ($uuid): holder pid $HOLDER not listed by nvidia-smi (compute pids [$pids])"; return 1
}
# get the card: on return the holder runs on $GPU and is its only compute process
acquire(){
  while true; do
    if [ "$WAITER" = 1 ]; then
      log "waiting for a fully free GPU (free_gpus.sh --wait)"
      GPU=$("$HERE/free_gpus.sh" --wait) || { log "free_gpus.sh failed"; exit 1; }
      log "GPU $GPU is fully free"
    elif [ -z "$WAITPID" ] && ! "$HERE/free_gpus.sh" | grep -qx "$GPU"; then
      log "GPU $GPU is not fully free - refusing to start"; echo "GPU $GPU is not fully free" >&2; exit 1
    fi
    start_holder
    if [ -n "$WAITPID" ]; then
      log "waiting for pid $WAITPID to free GPU $GPU"
      while kill -0 "$WAITPID" 2>/dev/null; do sleep 1; done; log "pid $WAITPID exited"; WAITPID=
    fi
    verify_holder && return 0
    log "stopping holder pid $HOLDER: GPU $GPU is not ours alone"; stop_holder
    if [ "$WAITER" = 0 ]; then
      echo "gpuq: GPU $GPU is shared with another compute process; holder stopped, no job run (see $Q/gpuq.log)" >&2
      exit 3
    fi
    log "back to waiting"
  done
}
trap 'stop_holder; log "gpuq exit, holder stopped, GPU $GPU released"' EXIT
acquire
while true; do
  kill -0 "$HOLDER" 2>/dev/null || { log "holder died, restarting"; HOLDER=; [ "$WAITER" = 1 ] || WAITPID=; acquire; }
  job=$(ls "$Q/pending" 2>/dev/null | sort | head -1)
  if [ -n "$job" ]; then
    mv "$Q/pending/$job" "$Q/running/$job" || continue
    log "start $job on GPU $GPU"
    CUDA_VISIBLE_DEVICES=$GPU GPUQ_GPU=$GPU bash "$Q/running/$job" > "$Q/logs/${job%.sh}.log" 2>&1; rc=$?
    if [ $rc -eq 0 ]; then mv "$Q/running/$job" "$Q/done/"; else mv "$Q/running/$job" "$Q/failed/"; fi
    log "end $job rc=$rc"
  elif [ -e "$Q/HOLD" ]; then sleep 5
  else log "queue empty, releasing GPU $GPU"; exit 0; fi
done
