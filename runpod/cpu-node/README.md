# CPU-node launchers (RunPod 32-vCPU node, /workspace/gemma4)

Launch scripts as they ran on the CPU node, 16-21 Nov 2026, kept for reproducibility: SFT round 3 build/exam
(`run-build-r3.sh`, `run-exam-r3.sh`), shell36 pilots and smoke tests, regression checks, the iter1 x86 rebuild
(`run-iter1-rebuild.sh`) and the step-2 baseline. GRPO launchers live under `grpo/` (`grpo/step3/`, `grpo/heldout/`,
`grpo/pool1122/cpu-node/`). Endpoints come from `gpu-endpoint*.env` on the node, which is not in the repo.
