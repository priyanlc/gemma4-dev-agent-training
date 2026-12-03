#!/bin/bash
# Every 15 min: delete CPU-node /tmp/grpo31b-* rollout work dirs that do not belong to the running cpu_rollouts_pod2.sh.
for i in $(seq 1 110); do
  ssh -o ConnectTimeout=15 root@CPU_NODE_HOST -p 43913 -i ~/.ssh/id_ed25519_runpod '
    A=$(pgrep -f "[c]pu_rollouts_pod2.sh" | head -1); n=0
    for d in /tmp/grpo31b-iter1-* /tmp/grpo31b-iter3-*; do
      [ -d "$d" ] || continue
      [ -n "$(find "$d" -maxdepth 0 -mmin -10)" ] && continue   # just created: may belong to a starting phase
      if [ -n "$A" ]; then case "$d" in *-"$A") continue;; esac; fi
      rm -rf -- "$d" && n=$((n+1))
    done
    echo "$(date -u +%H:%M) active=${A:-none} removed=$n free=$(df -h / | awk "NR==2{print \$4}")"' 2>/dev/null
  sleep 900
done
