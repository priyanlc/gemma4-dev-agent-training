# RunPod GPU template for the policy server

Template image: `runpod/pytorch:2.1.0-rc.225-cu1281-torch291-ubuntu2404` (Ubuntu 24.04, Python 3.12, CUDA 12.8.1;
the image's torch is not used, `boot.sh` builds its own venv). Network volume at `/workspace` holds
`wheelhouse/` (the 43 Kaggle wheels), `models/`, `policy/` (venv, logs) and `adapters/`.

Container start command (keeps RunPod's SSH/Jupyter start script alive, then boots the server):

    bash -c "/start.sh & sleep 15; bash /workspace/policy/boot.sh; sleep infinity"

First boot installs the venv (~10 min) and downloads the model (23 GB); later boots serve within ~3 min.
Verify: `curl -H "Authorization: Bearer $API_KEY" http://<ip>:<port>/v1/models`.
