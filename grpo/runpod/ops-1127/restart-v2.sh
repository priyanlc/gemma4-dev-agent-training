#!/bin/bash
# 26 Nov 2026 (user: "schedule the re-start after the current step is completed"): when run 1125a has saved step_016
# and started the next rollouts, stop it, clear its rollouts and adapters from the CPU node / pod 2's vLLM, and launch
# run 1126a from step_016 with the short-solve penalty (code-shortpen, --short-penalty 0.05).  Runs on pod 1 under
# nohup; status lines in /workspace/grpo/logs/restart-shortpen.status (last line DONE ... or FAILED ...).
set -u
OLD=RTX6000-pilot-grpo31b-1125a; NEW=RTX6000-pilot-grpo31b-1126a; STEP=step_016
L=/workspace/grpo/logs; ST=$L/restart-shortpen.status
say(){ echo "$(date -u +%FT%TZ) $*" >> $ST; }
C(){ ssh -n -i /root/.ssh/id_ed25519_cpunode -p 43913 -o StrictHostKeyChecking=accept-new -o ConnectTimeout=20 root@CPU_NODE_HOST "$@"; }
A=/opt/grpo/runs/$OLD/adapters/$STEP/adapter_model.safetensors
M=/workspace/grpo/runs/$OLD/adapters/$STEP/adapter_model.safetensors
# the log is shared by all runs: only read from this run's first rollout line on
START=$(grep -n "rollouts step000 started" $L/grpo31b-2pod.log | tail -1 | cut -d: -f1)
say "armed: waiting for $STEP of $OLD (log from line $START)"
while :; do
  pgrep -f "grpo31b.py --rollout-pod2 --run-name $OLD" >/dev/null || { say "FAILED trainer gone before $STEP; nothing stopped, nothing launched"; exit 1; }
  if [ -s $A ] && [ -s $M ] && [ "$(stat -c %s $A)" = "$(stat -c %s $M)" ] \
     && tail -n +$START $L/grpo31b-2pod.log | grep -q "rollouts step017 started with $STEP"; then break; fi
  sleep 30
done
sleep 45
[ "$(wc -l < /opt/grpo/runs/$OLD/train_log.jsonl)" -ge 16 ] || say "note: train_log has $(wc -l < /opt/grpo/runs/$OLD/train_log.jsonl) lines"
cmp -s $A $M || { say "FAILED mirror of $STEP differs; nothing stopped, nothing launched"; exit 1; }
say "$STEP saved and mirrored; stopping $OLD"
W=$(pgrep -f "bash -c .*grpo31b.py --rollout-pod2 --run-name $OLD" | head -1); P=$(pgrep -f "python .*grpo31b.py --rollout-pod2 --run-name $OLD" | head -1)
[ -n "$W" ] && kill -TERM $W; [ -n "$P" ] && kill -INT $P
for i in $(seq 30); do kill -0 $P 2>/dev/null || break; sleep 2; done
kill -0 $P 2>/dev/null && { kill -TERM $P; sleep 20; }
kill -0 $P 2>/dev/null && { kill -KILL $P; sleep 5; }
pkill -f "rsync .*$OLD" 2>/dev/null
echo "$(date -u +%FT%TZ) stopped after update 16 for the restart with the short-solve penalty (user, 26 Nov); continued as $NEW" > /opt/grpo/runs/$OLD/STOPPED
cp /opt/grpo/runs/$OLD/STOPPED /workspace/grpo/runs/$OLD/STOPPED 2>/dev/null
C "pkill -TERM -f 'grpo31b-1125[a]'; sleep 10; pkill -KILL -f 'grpo31b-1125[a]'; sleep 2; echo left \$(pgrep -fc 'grpo31b-1125[a]')" >> $ST 2>&1
C 'for i in $(seq -w 0 17); do bash /workspace/gemma4/pod2_lora.sh unload step_0$i >/dev/null 2>&1; done; echo unloaded' >> $ST 2>&1
sleep 10
G=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
N=$(pgrep -fc "grpo31b.py --rollout-pod2")
say "after stop: trainer processes $N, pod 1 GPU ${G} MiB"
[ "$N" = 0 ] && [ "$G" -lt 3000 ] || { say "FAILED stop incomplete; not launching"; exit 1; }
[ -e /opt/grpo/runs/$NEW ] && { say "FAILED $NEW exists already; not launching"; exit 1; }
LN=$(wc -l < $L/grpo31b-2pod.log)
bash /workspace/grpo/code-shortpen/runpod/pod2/run_grpo31b_2pod.sh --run-name $NEW \
  --bundle shell36-S1-9min-t6144 --train-ids /workspace/grpo/ids/train31b_1126a.txt --step-offset 0 \
  --reward v3s --speed-weight 0.10 --speed-knee 10000 --speed-floor 4000 5000 --short-penalty 0.05 \
  --mask-capped --token-budget 15500 --max-row-tokens 18000 \
  --init-adapter /workspace/grpo/runs/$OLD/adapters/$STEP \
  --tasks-per-step 12 --episodes 8 --lr 2.5e-4 --warmup 0 --scheduler constant --max-grad-norm 0.1 --lora-targets mlp \
  --is-mode sequence_truncate --is-clip-min 0.33 --concurrency 16 --max-minutes 18 \
  --cpu-script cpu_rollouts_pod2_1125.sh --trim-padding --profile --max-hours 1000 --max-steps 44 >> $ST 2>&1
ok=no
for i in $(seq 80); do   # up to 40 min: model load, then the first rollouts
  sleep 30
  pgrep -f "grpo31b.py --rollout-pod2 --run-name $NEW" >/dev/null || break
  tail -n +$LN $L/grpo31b-2pod.log | grep -q "rollouts step000 started" && { ok=yes; break; }
done
if [ $ok = yes ]; then say "DONE $NEW running, first rollouts started"
else say "FAILED $NEW not running or no rollouts 40 min after launch"; fi
