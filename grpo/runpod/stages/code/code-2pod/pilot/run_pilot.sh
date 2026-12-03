#!/bin/sh
# Headless GRPO pilot: executes grpo_pilot_spark.ipynb top to bottom in the trainer image (same mounts as
# start_jupyter.sh).  Executed notebook -> grpo/runs/pilot-executed-<ts>.ipynb; per-step metrics in
# grpo/runs/pilot-12b-s1-*/train_log.jsonl and episodes.jsonl.  Log ~/gemma4/logs/grpo-pilot.log,
# flag ~/gemma4/logs/grpo-pilot.done when the container exits.  wandb: key from WANDB_API_KEY or ~/.netrc
# (run `wandb login` once); the run URL lands in ~/gemma4/logs/grpo-pilot.wandb_url when training starts.
set -e
TS=$(date +%m%d-%H%M)
rm -f "$HOME/gemma4/logs/grpo-pilot.done"
docker rm -f gemma4-grpo-pilot 2>/dev/null || true
docker run -d --name gemma4-grpo-pilot --gpus all --ipc host --network host \
  --user "$(id -u):$(id -g)" --group-add "$(stat -c %g /var/run/docker.sock)" \
  -e HOME="$HOME" -e USER="$(id -un)" -e LOGNAME="$(id -un)" -e PYTHONUNBUFFERED=1 -e TRL_EXPERIMENTAL_SILENCE=1 \
  -e WANDB_API_KEY -e WANDB_DIR="$HOME/gemma4/grpo/runs" \
  -v "$HOME:$HOME" -v /var/run/docker.sock:/var/run/docker.sock \
  -w "$HOME/gemma4/grpo/pilot" --entrypoint sh \
  gemma4-grpo:trl1.18.1 \
  -c "jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 grpo_pilot_spark.ipynb \
      --output-dir $HOME/gemma4/grpo/runs --output pilot-executed-$TS.ipynb > $HOME/gemma4/logs/grpo-pilot.log 2>&1; \
      echo exit=\$? > $HOME/gemma4/logs/grpo-pilot.done"
echo started gemma4-grpo-pilot, notebook out grpo/runs/pilot-executed-$TS.ipynb
