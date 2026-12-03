#!/bin/bash
# CPU-node side of one GRPO rollout phase (called over SSH by grpo31b.py on the GPU pod).
#   cpu_rollouts.sh OUT BUNDLE CONCURRENCY MAX_MINUTES "SEEDS" ROOT1:IDS1 [ROOT2:IDS2 ...]
# Runs factory/rollout_pilot.py (token ids + sampled log-probs logged) once per factory root, side by side, into
# OUT/<root name>/ with subprocess sandboxes, at T 1.0 / top_p 1.0.  CONCURRENCY is split across roots by task count.
# The model endpoint comes from gpu-endpoint-pod2.env (pod 2's public vLLM port): the --rollout-pod2 copy of
# cpu_rollouts.sh, identical otherwise (grpo31b.py --rollout-pod2, 1121a plan).
set -u
cd /workspace/gemma4
. ./gpu-endpoint-pod2.env
OUT=$1; BUNDLE=$2; CONC=$3; MAXMIN=$4; SEEDS=$5; shift 5
mkdir -p "$OUT"
total=0; for spec in "$@"; do n=$(grep -c . "${spec#*:}"); total=$((total + n)); done
pids=()
for spec in "$@"; do
  root=${spec%%:*}; ids=${spec#*:}; name=$(basename "$root")
  n=$(grep -c . "$ids"); c=$(( (CONC * n + total - 1) / total )); [ "$c" -lt 1 ] && c=1
  .venv/bin/python factory/rollout_pilot.py --root "$root" --ids "$ids" --bundle "$BUNDLE" --out "$OUT/$name" \
    --seeds $SEEDS --temperature 1.0 --top-p 1.0 --max-time-minutes "$MAXMIN" --sandbox subprocess \
    --concurrency "$c" --tmp-dir "/tmp/grpo31b-$name-$$" > "$OUT/$name.log" 2>&1 &
  pids+=($!)
done
rc=0; for p in "${pids[@]}"; do wait "$p" || rc=1; done
# rollout_pilot.py copies the bundle, adapter included (~300 MB), once per seed per root: 4.8 GB a step at 8 seeds.
# The episodes no longer need them and the trainer's rsync skips them, so drop them (21 Nov: 176 GB had piled up).
for spec in "$@"; do
  d="$OUT/$(basename "${spec%%:*}")"
  for b in "$d"/bundle-s[0-9]*; do [ -d "$b" ] && rm -rf -- "$b"; done
  rm -f -- "$d"/.bundle-s[0-9]*.ready
done
exit $rc
