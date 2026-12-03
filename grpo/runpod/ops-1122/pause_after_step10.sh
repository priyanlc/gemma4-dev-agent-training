#!/bin/zsh
# Pause 1121a after step 10 (user, 22 Nov 13:05 UTC): wait until the trainer has saved, probed and mirrored step_010
# (the log line "rollouts step011 started" comes after all three), check the mirrored adapter, then stop the trainer
# (PID 76517, verified by its command line) and the step-011 rollouts on the CPU node. Pod 2's vLLM is left running.
P1=(ssh -o ConnectTimeout=15 root@GPU_POD_HOST -p 54829 -i ~/.ssh/id_ed25519_runpod)
CPU=(ssh -o ConnectTimeout=15 root@CPU_NODE_HOST -p 43913 -i ~/.ssh/id_ed25519_runpod)
R=/workspace/grpo/runs/RTX6000-pilot-grpo31b-1121a
for i in $(seq 1 90); do
  hit=$($P1 'tail -n 400 /workspace/grpo/logs/grpo31b-2pod.log | grep -c "rollouts step011 started"')
  [ "${hit:-0}" -gt 0 ] && break
  dead=$($P1 'test -e /workspace/grpo/logs/grpo31b-2pod.done && cat /workspace/grpo/logs/grpo31b-2pod.done')
  [ -n "$dead" ] && { echo "$(date -u +%H:%M) trainer already exited before step 11: $dead"; exit 1; }
  sleep 120
done
[ "${hit:-0}" -gt 0 ] || { echo "$(date -u +%H:%M) timed out waiting for step 10"; exit 1; }
sleep 60
echo "$(date -u +%H:%M) step 10 done; checking the mirrored adapter"
$P1 "ls -l $R/adapters/step_009/adapter_model.safetensors $R/adapters/step_010/adapter_model.safetensors | awk '{print \$5, \$9}'"
ok=$($P1 "test \$(stat -c %s $R/adapters/step_010/adapter_model.safetensors) -eq \$(stat -c %s $R/adapters/step_009/adapter_model.safetensors) && echo same")
[ "$ok" = same ] || { echo "step_010 adapter missing or a different size; not stopping"; exit 1; }
cmd=$($P1 'ps -o args= -p 76517')
case "$cmd" in
  *code-2pod/runpod/grpo31b.py*RTX6000-pilot-grpo31b-1121a*) $P1 'kill 76517' && echo "$(date -u +%H:%M) trainer 76517 stopped" ;;
  *) echo "PID 76517 is not the 1121a trainer any more; not stopping"; exit 1 ;;
esac
sleep 20
$CPU 'pkill -f "[R]TX6000-pilot-grpo31b-1121a/step011"; sleep 5; echo "left on CPU node: $(ps -eo args | grep -c "[R]TX6000-pilot-grpo31b-1121a/step011")"'
$P1 'ps -o pid=,args= -p 76516,76517 2>/dev/null | cut -c1-80; cat /workspace/grpo/logs/grpo31b-2pod.done 2>/dev/null; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader'
echo "$(date -u +%H:%M) paused after step 10"
