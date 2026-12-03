#!/bin/bash
# 27 Nov 2026 (user: "stop the run after the current step"): when run 1126b has saved and mirrored step_006, stop it and
# clear its rollouts and adapters from the CPU node / pod 2's vLLM. Nothing is launched, nothing is deleted.
# Runs on pod 1 under nohup; status lines in /workspace/grpo/logs/stop-1126b.status (last line DONE or FAILED).
set -u
OLD=RTX6000-pilot-grpo31b-1126b; STEP=step_006
L=/workspace/grpo/logs; ST=$L/stop-1126b.status
say(){ echo "$(date -u +%FT%TZ) $*" >> $ST; }
C(){ ssh -n -i /root/.ssh/id_ed25519_cpunode -p 43913 -o StrictHostKeyChecking=accept-new -o ConnectTimeout=20 root@CPU_NODE_HOST "$@"; }
A=/opt/grpo/runs/$OLD/adapters/$STEP/adapter_model.safetensors
M=/workspace/grpo/runs/$OLD/adapters/$STEP/adapter_model.safetensors
PY="^/opt/grpo/train-venv/bin/python .*grpo31b.py --rollout-pod2 --run-name $OLD"   # the trainer itself, not its wrapper
ANY="grpo31b.py --rollout-pod2 --run-name $OLD"
say "armed: waiting for $STEP of $OLD"
while :; do
  pgrep -f "$PY" >/dev/null || { say "FAILED trainer gone before $STEP; nothing stopped"; exit 1; }
  if [ -s $A ] && [ -s $M ] && [ "$(stat -c %s $A)" = "$(stat -c %s $M)" ]; then break; fi
  sleep 30
done
sleep 45
cmp -s $A $M || { say "FAILED mirror of $STEP differs; nothing stopped"; exit 1; }
say "$STEP saved and mirrored; stopping $OLD"
P=$(pgrep -f "$PY" | head -1)
for w in $(pgrep -f "$ANY"); do [ "$w" != "$P" ] && kill -TERM $w; done
[ -n "$P" ] && kill -INT $P
for i in $(seq 30); do kill -0 $P 2>/dev/null || break; sleep 2; done
kill -0 $P 2>/dev/null && { kill -TERM $P; sleep 20; }
kill -0 $P 2>/dev/null && { kill -KILL $P; sleep 5; }
pkill -f "rsync .*$OLD" 2>/dev/null
echo "$(date -u +%FT%TZ) stopped after update 6 on the user's request (27 Nov)" > /opt/grpo/runs/$OLD/STOPPED
cp /opt/grpo/runs/$OLD/STOPPED /workspace/grpo/runs/$OLD/STOPPED 2>/dev/null
C "pkill -TERM -f 'grpo31b-1126[b]'; sleep 10; pkill -KILL -f 'grpo31b-1126[b]'; sleep 2; echo left \$(pgrep -fc 'grpo31b-1126[b]')" >> $ST 2>&1
C 'for i in $(seq -w 0 7); do bash /workspace/gemma4/pod2_lora.sh unload step_00$i >/dev/null 2>&1; done; echo unloaded' >> $ST 2>&1
sleep 10
G=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
N=$(pgrep -fc "grpo31b.py --rollout-pod2")
say "after stop: trainer processes $N, pod 1 GPU ${G} MiB"
[ "$N" = 0 ] && [ "$G" -lt 3000 ] && say "DONE $OLD stopped after $STEP" || say "FAILED stop incomplete"
