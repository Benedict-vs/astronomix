#!/bin/bash
# Print the indices of FULLY free GPUs: no compute process (of anyone) and
# < 1000 MiB used. --wait blocks like autocvd: it polls every 30 s
# (FREE_GPUS_POLL) and prints the first fully free card the moment it sees one
# (no second confirmation check: on a busy node a card freed by a handover is
# taken by the next waiter within seconds). nvidia-smi only, local node.
list(){ local busy; busy=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | sort -u)
  nvidia-smi --query-gpu=index,uuid,memory.used --format=csv,noheader,nounits | while IFS=', ' read -r i u m; do
    grep -q "$u" <<< "$busy" && continue; [ "$m" -lt 1000 ] && echo "$i"; done; }
[ "${1:-}" = "--wait" ] || { list; exit 0; }
while true; do
  a=$(list | head -1)
  [ -n "$a" ] && { echo "$a"; exit 0; }
  sleep "${FREE_GPUS_POLL:-30}"
done
