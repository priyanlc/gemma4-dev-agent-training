#!/bin/sh
# Step 3 spike in the trainer image, same mounts as start_jupyter.sh; log in ~/gemma4/logs/grpo-spike.log,
# results in grpo/runs/spike-*/spike.json.  Flag ~/gemma4/logs/grpo-spike.done when the container exits.
set -e
docker rm -f gemma4-grpo-spike 2>/dev/null || true
docker run -d --name gemma4-grpo-spike --gpus all --ipc host --network host \
  --user "$(id -u):$(id -g)" --group-add "$(stat -c %g /var/run/docker.sock)" \
  -e HOME="$HOME" -e USER="$(id -un)" -e LOGNAME="$(id -un)" -e PYTHONUNBUFFERED=1 -e TRL_EXPERIMENTAL_SILENCE=1 -e SPIKE_PARTS -e SPIKE_B_STD \
  -v "$HOME:$HOME" -v /var/run/docker.sock:/var/run/docker.sock \
  -w "$HOME/gemma4/grpo/pilot" --entrypoint sh \
  gemma4-grpo:trl1.18.1 \
  -c "python spike.py > $HOME/gemma4/logs/grpo-spike.log 2>&1; echo exit=\$? > $HOME/gemma4/logs/grpo-spike.done"
echo started gemma4-grpo-spike
