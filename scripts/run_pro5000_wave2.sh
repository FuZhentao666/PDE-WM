#!/usr/bin/env bash
# Turnkey Wave-2 launcher on pro5000 (keeps outputs/wave1_runs untouched).
# Generates v2 matched-budget datasets (pert_eps=0.05, ns2d num_sensors=16)
# and launches 72 parallel jobs (3 PDEs x 8 methods x 3 seeds).

set -euo pipefail

WORKSPACE_DIR="${1:-$(pwd)}"
cd "$WORKSPACE_DIR"

export PATH="${MINIFORGE_DIR:-$HOME/miniforge3}/bin:$HOME/miniconda3/bin:$HOME/anaconda3/bin:$HOME/.local/bin:/usr/local/cuda/bin:$PATH"
export PYTHONPATH="$WORKSPACE_DIR:${PYTHONPATH:-}"

mkdir -p "$WORKSPACE_DIR/.tmp" "$WORKSPACE_DIR/.cache/pip" "$WORKSPACE_DIR/.cache/hf" "$WORKSPACE_DIR/.cache/torch"
export TMPDIR="$WORKSPACE_DIR/.tmp"
export PIP_CACHE_DIR="$WORKSPACE_DIR/.cache/pip"
export HF_HOME="$WORKSPACE_DIR/.cache/hf"
export TORCH_HOME="$WORKSPACE_DIR/.cache/torch"

if command -v conda >/dev/null 2>&1; then
  CONDA_BASE="$(conda info --base)"
  # shellcheck disable=SC1091
  source "$CONDA_BASE/etc/profile.d/conda.sh"
  conda activate "${PDE_WM_CONDA_ENV:-pde_wm}"
elif [ -d "$WORKSPACE_DIR/.venv" ]; then
  # shellcheck disable=SC1091
  source "$WORKSPACE_DIR/.venv/bin/activate"
fi

echo "=== [Wave 2 Step 1] Generating / verifying v2 matched-budget datasets ==="
mkdir -p data/generated_v2 outputs/wave2_logs outputs/wave2_runs

DATA_GPU="$(python3 -c '
import json, subprocess, sys
out = subprocess.check_output(["python3", "scripts/remote/gpu_scheduler.py", "--plan-only", "--job-vram-mb", "12288"], text=True)
rep = json.loads(out)
slots = rep["usable_slots"]
if not slots:
    sys.exit(2)
print(slots[0]["gpu_index"])
')"

if [ ! -f data/generated_v2/burgers1d_dataset.pt ]; then
  CUDA_VISIBLE_DEVICES="$DATA_GPU" python3 scripts/generate_datasets.py \
    --env burgers1d --out-dir data/generated_v2 --total-trajs 400 --horizon 20 --num-sensors 8 --pert-eps 0.05 --seed 42
fi
if [ ! -f data/generated_v2/ks1d_dataset.pt ]; then
  CUDA_VISIBLE_DEVICES="$DATA_GPU" python3 scripts/generate_datasets.py \
    --env ks1d --out-dir data/generated_v2 --total-trajs 400 --horizon 20 --num-sensors 8 --pert-eps 0.05 --seed 42
fi
if [ ! -f data/generated_v2/ns2d_turb_dataset.pt ]; then
  CUDA_VISIBLE_DEVICES="$DATA_GPU" python3 scripts/generate_datasets.py \
    --env ns2d_turb --out-dir data/generated_v2 --total-trajs 400 --horizon 16 --resolution 64 --num-sensors 16 --pert-eps 0.05 --seed 42
fi

echo "=== [Wave 2 Step 2] Creating 72-job Route A + Route B + Baseline manifest ==="
python3 - <<'EOF'
import json
import sys
from pathlib import Path

envs = ["burgers1d", "ks1d", "ns2d_turb"]
methods = [
    "act_jepa",
    "lewm_pde",
    "pdejepa_act",
    "ph_wm_cayley",
    "ph_dreamer_rk4",
    "unconstrained_rssm",
    "platent_reactive",
    "fno_mpc",
]
seeds = [42, 43, 44]
jobs = []
for env in envs:
    epochs = 40
    bs = 24 if env == "ns2d_turb" else 32
    for method in methods:
        for seed in seeds:
            jobs.append({
                "name": f"{env}__{method}__s{seed}",
                "cmd": (
                    f"{sys.executable} scripts/run_experiment.py "
                    f"--dataset data/generated_v2/{env}_dataset.pt "
                    f"--method {method} --epochs {epochs} --batch-size {bs} --seed {seed} "
                    f"--out-dir outputs/wave2_runs"
                ),
            })

Path("outputs/wave2_manifest.json").write_text(json.dumps(jobs, indent=2), encoding="utf-8")
print(f"Wrote {len(jobs)} parallel Wave-2 jobs -> outputs/wave2_manifest.json")
EOF

echo "=== [Wave 2 Step 3] Launching cooperative shared-GPU scheduler ==="
python3 scripts/remote/gpu_scheduler.py \
  --jobs-file outputs/wave2_manifest.json \
  --job-vram-mb 16384 \
  --safety-reserve-mb 14336 \
  --max-shared-util 40 \
  --log-dir outputs/wave2_logs

echo "=== [Wave 2 Step 4] Aggregating Wave-2 summary tables ==="
python3 scripts/summarize_results.py outputs/wave2_runs
