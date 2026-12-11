#!/usr/bin/env bash
# Turnkey Wave-1 launcher on pro5000 (Dec 10-17 shared multi-GPU burst).
# Safely discovers free/shared GPUs without disturbing other users' jobs.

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

echo "=== [Wave 1 Step 1] Generating matched-budget datasets ==="
mkdir -p data/generated outputs/wave1_logs outputs/wave1_runs

# Use first safely available GPU for fast dataset generation (<=12GB VRAM)
DATA_GPU="$(python3 -c '
import json, subprocess, sys
out = subprocess.check_output(["python3", "scripts/remote/gpu_scheduler.py", "--plan-only", "--job-vram-mb", "12288"], text=True)
rep = json.loads(out)
slots = rep["usable_slots"]
if not slots:
    sys.exit(2)
print(slots[0]["gpu_index"])
')"

CUDA_VISIBLE_DEVICES="$DATA_GPU" python3 scripts/generate_datasets.py --env burgers1d --total-trajs 400 --horizon 20 --seed 42
CUDA_VISIBLE_DEVICES="$DATA_GPU" python3 scripts/generate_datasets.py --env ks1d --total-trajs 400 --horizon 20 --seed 42
CUDA_VISIBLE_DEVICES="$DATA_GPU" python3 scripts/generate_datasets.py --env ns2d_turb --total-trajs 300 --horizon 16 --resolution 64 --seed 42

echo "=== [Wave 1 Step 2] Creating parallel Route A + Route B + Baseline job manifest ==="
python3 - <<'EOF'
import json
import sys
from pathlib import Path

envs = ["burgers1d", "ks1d", "ns2d_turb"]
methods = [
    # Route A + direct 2026 JEPA baselines
    "act_jepa",
    "lewm_pde",
    "pdejepa_act",
    # Route B + direct 2026 pH / sparse RL baselines
    "ph_wm_cayley",
    "ph_dreamer_rk4",
    "unconstrained_rssm",
    "platent_reactive",
    # Neural Operator baseline
    "fno_mpc",
]
seeds = [42, 43]
jobs = []
for env in envs:
    epochs = 35 if env == "ns2d_turb" else 40
    bs = 24 if env == "ns2d_turb" else 32
    for method in methods:
        for seed in seeds:
            jobs.append({
                "name": f"{env}__{method}__s{seed}",
                "cmd": (
                    f"{sys.executable} scripts/run_experiment.py "
                    f"--dataset data/generated/{env}_dataset.pt "
                    f"--method {method} --epochs {epochs} --batch-size {bs} --seed {seed} "
                    f"--out-dir outputs/wave1_runs"
                ),
            })

Path("outputs/wave1_manifest.json").write_text(json.dumps(jobs, indent=2), encoding="utf-8")
print(f"Wrote {len(jobs)} parallel Wave-1 jobs -> outputs/wave1_manifest.json")
EOF

echo "=== [Wave 1 Step 3] Launching cooperative shared-GPU scheduler ==="
python3 scripts/remote/gpu_scheduler.py \
  --jobs-file outputs/wave1_manifest.json \
  --job-vram-mb 16384 \
  --safety-reserve-mb 14336 \
  --max-shared-util 40 \
  --log-dir outputs/wave1_logs

echo "=== [Wave 1 Step 4] Aggregating summary tables ==="
python3 scripts/summarize_results.py outputs/wave1_runs
