#!/usr/bin/env bash
# One-off: seed a RunPod network volume (mounted at /workspace on a running pod) with the scorer's wheelhouse and the
# policy-server scripts, then run the first boot (venv build + model download) in the background.
# Usage: runpod/seed.sh "<ssh line from the pod's Connect panel>"  e.g. runpod/seed.sh "ssh root@1.2.3.4 -p 12345 -i ~/.ssh/id_ed25519"
set -euo pipefail
SSH_LINE=${1:?ssh line}
WHEELHOUSE=${WHEELHOUSE:-$HOME/codebase/kaggle/gemma4/data/wheelhouse}
HERE=$(cd "$(dirname "$0")" && pwd)
HOST=$(echo "$SSH_LINE" | sed -E 's/^ssh +//; s/ +-p +[0-9]+//; s/ +-i +[^ ]+//')
PORT=$(echo "$SSH_LINE" | sed -nE 's/.* -p +([0-9]+).*/\1/p'); PORT=${PORT:-22}
KEY=$(echo "$SSH_LINE" | sed -nE 's/.* -i +([^ ]+).*/\1/p'); KEY=${KEY:-$HOME/.ssh/id_ed25519}
KEY=${KEY/#\~/$HOME}
S="ssh -o StrictHostKeyChecking=accept-new -p $PORT -i $KEY $HOST"
echo "== target $HOST:$PORT"
$S 'mkdir -p /workspace/wheelhouse /workspace/policy /workspace/models /workspace/adapters; nvidia-smi -L; df -h /workspace | tail -1'
echo "== copying wheelhouse ($(du -sh "$WHEELHOUSE" | cut -f1)) and scripts"
rsync -rlt --inplace --no-owner --no-group --no-perms -e "ssh -p $PORT -i $KEY" "$WHEELHOUSE"/ "$HOST":/workspace/wheelhouse/
scp -q -P "$PORT" -i "$KEY" "$HERE/boot.sh" "$HERE/serve.sh" "$HOST":/workspace/policy/
$S 'chmod +x /workspace/policy/*.sh; ls /workspace/wheelhouse | wc -l; (nohup bash /workspace/policy/boot.sh > /workspace/policy/logs-first-boot.log 2>&1 </dev/null &); sleep 2; echo "first boot started; follow with: tail -f /workspace/policy/logs-first-boot.log"'
