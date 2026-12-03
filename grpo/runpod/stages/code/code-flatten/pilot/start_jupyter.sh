#!/bin/sh
# JupyterLab for the GRPO pilot, on the Spark, in the trainer image.
#  - listens on 127.0.0.1:8888 only; reach it from the Mac with:  ssh -N -L 8888:localhost:8888 DGX-spark
#  - home is mounted at the same path, so ~/gemma4 paths, the harness venv (~/gemma4/.venv) and the sandbox wheel
#    cache resolve exactly as on the host; the Docker socket lets the harness start sandbox containers
#  - runs as the host user (files in ~/gemma4 stay owned by the host user), with the socket's group added
#  - host network, so vLLM is at 127.0.0.1:8000
# Token: printed by `docker logs gemma4-grpo-lab 2>&1 | grep token=`
set -e
docker rm -f gemma4-grpo-lab 2>/dev/null || true
docker run -d --name gemma4-grpo-lab --gpus all --ipc host --network host \
  --user "$(id -u):$(id -g)" --group-add "$(stat -c %g /var/run/docker.sock)" \
  -e HOME="$HOME" -e USER="$(id -un)" -e LOGNAME="$(id -un)" -e PYTHONUNBUFFERED=1 -e TRL_EXPERIMENTAL_SILENCE=1 \
  -v "$HOME:$HOME" -v /var/run/docker.sock:/var/run/docker.sock \
  -w "$HOME/gemma4/grpo/pilot" \
  gemma4-grpo:trl1.18.1 \
  jupyter lab --ip 127.0.0.1 --port 8888 --no-browser --ServerApp.root_dir="$HOME/gemma4/grpo"
sleep 8
docker logs gemma4-grpo-lab 2>&1 | grep -m1 -o "http://127.0.0.1:8888/lab?token=[0-9a-f]*" || docker logs gemma4-grpo-lab 2>&1 | tail -5
