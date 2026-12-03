#!/bin/zsh
# After the 1121a pause: (1) step_010 bundle on the CPU node for the screen; (2) once the v3s replay test has finished,
# pod 1's vLLM with step_010 (the screen's endpoint B). Prints only statuses, never vLLM log lines.
P1=(ssh -o ConnectTimeout=15 root@GPU_POD_HOST -p 54829 -i ~/.ssh/id_ed25519_runpod)
CPU=(ssh -o ConnectTimeout=15 root@CPU_NODE_HOST -p 43913 -i ~/.ssh/id_ed25519_runpod)
A=/workspace/grpo/runs/RTX6000-pilot-grpo31b-1121a/adapters
PO=<scratch>/tasks/biqg7qsa7.output
for i in $(seq 1 90); do grep -q "paused after step 10" $PO 2>/dev/null && break; sleep 60; done
grep -q "paused after step 10" $PO || { echo "no pause seen; stopping"; exit 1; }
# (1) bundle
$CPU 'cd /workspace/gemma4/bundles && test ! -e shell36-S1-9min-t6144-step010 && cp -r shell36-S1-9min-t6144 shell36-S1-9min-t6144-step010 && sed -i "/^model:/a adapter: step_010" shell36-S1-9min-t6144-step010/agent.yaml && mkdir -p shell36-S1-9min-t6144-step010/adapters && find shell36-S1-9min-t6144 -type f ! -name README.md | sort | xargs sha256sum | cut -c1-12 && head -3 shell36-S1-9min-t6144-step010/agent.yaml'
$P1 "cd $A && tar cf - step_010 && sha256sum step_010/adapter_model.safetensors >&2" | \
  $CPU 'cd /workspace/gemma4/bundles/shell36-S1-9min-t6144-step010/adapters && tar xf - && sha256sum step_010/adapter_model.safetensors'
echo "$(date -u +%H:%M) bundle ready"
# (2) pod 1 vLLM after the replay test
for i in $(seq 1 120); do d=$($P1 'cat /workspace/grpo/logs/replay-v3s.done 2>/dev/null'); [ -n "$d" ] && break; sleep 60; done
echo "$(date -u +%H:%M) replay test flag: ${d:-none after 2 h}"
$P1 'pgrep -f "[g]rpo31b.py" >/dev/null && { echo "a trainer is still running; not starting vLLM"; exit 1; }
     bash /workspace/grpo/code-1122a/runpod/vllm_ctl.sh start step_010=/workspace/grpo/runs/RTX6000-pilot-grpo31b-1121a/adapters/step_010
     for i in $(seq 1 120); do curl -sf -m 5 http://127.0.0.1:8000/health >/dev/null && break; sleep 10; done
     curl -sf -m 5 http://127.0.0.1:8000/health >/dev/null && echo "pod 1 vLLM healthy" || echo "pod 1 vLLM NOT healthy after 20 min"'
$CPU 'cd /workspace/gemma4 && . ./gpu-endpoint.env && curl -sf -m 20 -H "Authorization: Bearer $OPENAI_API_KEY" "$OPENAI_BASE_URL/models" | grep -o "\"id\": *\"[^\"]*\"" | tr "\n" " "; echo'
echo "$(date -u +%H:%M) chain done"
