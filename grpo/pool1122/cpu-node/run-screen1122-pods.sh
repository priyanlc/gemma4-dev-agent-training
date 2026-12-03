#!/bin/bash
# Difficulty screen of the x86 pool1122 tasks with 1121a step_010 on both GPU pods (22 Nov, user go: training stopped,
# pods and CPU node used for the dataset). Waits for logs/pool1122-build.done, then runs 4 seeds per sound task through
# two endpoints side by side: A = pod 2 (gpu-endpoint-pod2.env), B = pod 1 (gpu-endpoint.env). Each endpoint works
# through its half of the tasks in chunks of 60 (task-major, so every finished chunk has all 4 seeds per task).
# Protocol: bundle shell36-S1-9min-t6144 + adapter step_010, T 1.0, top_p 1.0, subprocess sandboxes. Wall cap 30 min:
# pass/fail is judged afterwards by the 15,500-token budget, as in training, so server load cannot bias it.
# The Spark's first 68 tasks (its chunks c00, c01) go last. Re-running resumes from each results.jsonl.
#   CONC_A / CONC_B: concurrency per endpoint (default 24; pod vLLMs serve up to 32 sequences).
# Run: nohup setsid bash /workspace/gemma4/run-screen1122-pods.sh </dev/null >/dev/null 2>&1 &
set -u
cd /workspace/gemma4
G=/workspace/gemma4
R=data/factory/pool1122
O=results/screen1122
L=logs/screen1122-pods.log
mkdir -p "$O/chunks"
exec >>"$L" 2>&1
B=bundles/shell36-S1-9min-t6144-step010
until [ -f logs/pool1122-build.done ] && [ -f "$B/adapters/step_010/adapter_model.safetensors" ]; do sleep 120; done
echo "=== $(date -u +%FT%TZ) build done: $(grep -c . $R/sound_ids.txt) sound"
if [ ! -f "$O/chunks/order.txt" ]; then
  .venv/bin/python -I - "$R/candidates.jsonl" "$R/sound_ids.txt" "$O/chunks/spark_first68.txt" > "$O/chunks/order.txt" <<'EOF'
import json, sys
order = [json.loads(l)["instance_id"] for l in open(sys.argv[1]) if l.strip()]
sound = {l.strip() for l in open(sys.argv[2]) if l.strip()}
last = {l.strip() for l in open(sys.argv[3]) if l.strip()}
keep = [i for i in order if i in sound]
print("\n".join([i for i in keep if i not in last] + [i for i in keep if i in last]))
EOF
  awk 'NR % 2 == 1' "$O/chunks/order.txt" | split -l 60 -d -a 2 - "$O/chunks/A"
  awk 'NR % 2 == 0' "$O/chunks/order.txt" | split -l 60 -d -a 2 - "$O/chunks/B"
fi
echo "=== $(date -u +%FT%TZ) $(grep -c . $O/chunks/order.txt) tasks; chunks: $(ls $O/chunks | grep -c -E '^[AB][0-9]+$')"

run_endpoint() {  # run_endpoint NAME ENVFILE CONC
  local name=$1 envf=$2 conc=$3
  ( . "./$envf"
    for f in "$O"/chunks/"$name"[0-9][0-9]; do
      echo "=== $(date -u +%FT%TZ) $name chunk $(basename "$f") ($(grep -c . "$f") tasks) conc $conc"
      .venv/bin/python factory/rollout_pilot.py --root "$R" --ids "$f" --bundle "$B" \
        --out "$O/$name" --seeds 1 2 3 4 --temperature 1.0 --top-p 1.0 --max-time-minutes 30 --sandbox subprocess \
        --concurrency "$conc" --tmp-dir "/tmp/screen1122-$name" > "$O/$name-$(basename "$f").log" 2>&1
      rc=$?
      echo "=== $(date -u +%FT%TZ) $name chunk $(basename "$f") exit $rc: $(grep -h '^ROLLOUTS' "$O/$name-$(basename "$f").log")"
      for b in "$O/$name"/bundle-s[0-9]*; do [ -d "$b" ] && rm -rf -- "$b"; done
      rm -f -- "$O/$name"/.bundle-s[0-9]*.ready
    done
    echo "=== $(date -u +%FT%TZ) $name all chunks done" )
}
run_endpoint A gpu-endpoint-pod2.env "${CONC_A:-24}" &
# pod 1 serves once the trainer has stopped and its own vLLM is up: wait for its /v1/models to list step_010
( . ./gpu-endpoint.env
  until curl -sf -m 10 -H "Authorization: Bearer $OPENAI_API_KEY" "$OPENAI_BASE_URL/models" | grep -q '"step_010"'; do sleep 60; done )
echo "=== $(date -u +%FT%TZ) pod 1 serves step_010"
run_endpoint B gpu-endpoint.env "${CONC_B:-24}" &
wait
date -u +%FT%TZ > logs/screen1122-pods.done
