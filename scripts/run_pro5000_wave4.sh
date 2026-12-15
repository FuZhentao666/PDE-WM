#!/usr/bin/env bash
# Turnkey Wave-4 ICML-2027 Hardening Launcher on pro5000.
# Preserves outputs/wave1_runs, outputs/wave2_runs, outputs/wave3_*, data/generated_v2, data/pdebench_cache untouched.

set -euo pipefail

WORKSPACE_DIR="${1:-$(pwd)}"
cd "$WORKSPACE_DIR"

export PATH="${MINIFORGE_DIR:-$HOME/miniforge3}/bin:$HOME/miniconda3/bin:$HOME/anaconda3/bin:$HOME/.local/bin:/usr/local/cuda/bin:$PATH"
export PYTHONPATH="$WORKSPACE_DIR:${PYTHONPATH:-}"

# Keep root filesystem free by redirecting temp & cache directories inside workspace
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

mkdir -p data/generated_v4 data/pdebench_cache
mkdir -p outputs/wave4_main outputs/wave4_diagnostics outputs/wave4_controlgym_n005 outputs/wave4_controlgym_n050 outputs/wave4_pdebench outputs/wave4_logs

echo "=== [Wave-4 Step 1] Generating Wave-4 datasets (disjoint val_id/test_id/test_ood + ns2d_phase) ==="
DATA_GPU="$(python3 -c '
import json, subprocess, sys
out = subprocess.check_output(
    ["python3", "scripts/remote/gpu_scheduler.py", "--plan-only", "--job-vram-mb", "16384", "--safety-reserve-mb", "14336", "--max-shared-util", "40"],
    text=True,
)
rep = json.loads(out)
slots = rep["usable_slots"]
if not slots:
    sys.exit(2)
print(slots[0]["gpu_index"])
')"

if [ ! -f data/generated_v4/burgers1d_dataset.pt ]; then
  CUDA_VISIBLE_DEVICES="$DATA_GPU" python3 scripts/generate_datasets.py \
    --env burgers1d --out-dir data/generated_v4 --total-trajs 400 --horizon 20 --num-sensors 8 --pert-eps 0.05 --seed 42
fi
if [ ! -f data/generated_v4/ks1d_dataset.pt ]; then
  CUDA_VISIBLE_DEVICES="$DATA_GPU" python3 scripts/generate_datasets.py \
    --env ks1d --out-dir data/generated_v4 --total-trajs 400 --horizon 20 --num-sensors 8 --pert-eps 0.05 --seed 42
fi
if [ ! -f data/generated_v4/ns2d_phase_dataset.pt ]; then
  CUDA_VISIBLE_DEVICES="$DATA_GPU" python3 scripts/generate_datasets.py \
    --env ns2d_phase --out-dir data/generated_v4 --total-trajs 400 --horizon 16 --resolution 64 --num-sensors 16 --pert-eps 0.05 --seed 42
fi

echo "=== [Wave-4 Step 2] Generating Wave-4 Main manifest (90 jobs: 3 PDEs x 10 methods x 3 seeds, 80 epochs) ==="
python3 - <<'EOF'
import json
import sys
from pathlib import Path

envs = ["burgers1d", "ks1d", "ns2d_phase"]
methods = [
    "act_jepa",
    "act_jepa_endpoints_only",
    "lewm_pde",
    "pdejepa_act",
    "ph_wm_cayley",
    "ph_wm_fixed_gain",
    "ph_wm_no_history",
    "ph_dreamer_rk4",
    "unconstrained_rssm",
    "fno_mpc",
]
seeds = [42, 43, 44]
jobs = []
for env in envs:
    bs = 24 if env == "ns2d_phase" else 32
    for method in methods:
        for seed in seeds:
            jobs.append({
                "name": f"wave4__{env}__{method}__s{seed}",
                "cmd": (
                    f"{sys.executable} scripts/run_experiment.py "
                    f"--dataset data/generated_v4/{env}_dataset.pt "
                    f"--method {method} --epochs 80 --warmup-epochs 5 --dt 0.2 "
                    f"--batch-size {bs} --seed {seed} --out-dir outputs/wave4_main"
                ),
            })

assert len(jobs) == 90, f"Expected 90 Wave-4 jobs, got {len(jobs)}"
Path("outputs/wave4_main_manifest.json").write_text(json.dumps(jobs, indent=2), encoding="utf-8")
print(f"Wrote {len(jobs)} Wave-4 Main jobs -> outputs/wave4_main_manifest.json")
EOF

echo "=== [Wave-4 Step 3] Launching Wave-4 Main (90 jobs) on cooperative shared-GPU scheduler ==="
python3 scripts/remote/gpu_scheduler.py \
  --jobs-file outputs/wave4_main_manifest.json \
  --job-vram-mb 16384 \
  --safety-reserve-mb 14336 \
  --max-shared-util 40 \
  --log-dir outputs/wave4_logs/main

echo "=== [Wave-4 Step 4] Summarizing Wave-4 Main results ==="
python3 scripts/summarize_results.py outputs/wave4_main

DIAG_SLOT="$(python3 -c '
import json, subprocess, sys
out = subprocess.check_output(
    ["python3", "scripts/remote/gpu_scheduler.py", "--plan-only", "--job-vram-mb", "16384", "--safety-reserve-mb", "14336", "--max-shared-util", "40"],
    text=True,
)
rep = json.loads(out)
slots = rep["usable_slots"]
if not slots:
    sys.exit(2)
s = slots[0]
print(s["gpu_index"], s["mem_fraction"])
')"
DIAG_GPU="${DIAG_SLOT%% *}"
DIAG_FRAC="${DIAG_SLOT##* }"

echo "=== [Wave-4 Step 5] Running Unified Post-Training Diagnostics on GPU $DIAG_GPU ==="
CUDA_VISIBLE_DEVICES="$DIAG_GPU" PDE_WM_CUDA_MEM_FRACTION="$DIAG_FRAC" \
  python3 scripts/run_wave4_diagnostics.py \
    --runs-dir outputs/wave4_main \
    --data-dir data/generated_v4 \
    --out-dir outputs/wave4_diagnostics \
    --seeds 42 43 44

echo "=== [Wave-4 Step 6] Running ControlGym allen_cahn (noise_std=0.05 & noise_std=0.5) on GPU $DIAG_GPU ==="
CUDA_VISIBLE_DEVICES="$DIAG_GPU" PDE_WM_CUDA_MEM_FRACTION="$DIAG_FRAC" \
  python3 scripts/run_controlgym_benchmark.py \
    --cache-path data/generated_v4/controlgym_allen_cahn_n005.pt \
    --out-dir outputs/wave4_controlgym_n005 \
    --epochs 60 \
    --noise-std 0.05 \
    --seeds 42 43

CUDA_VISIBLE_DEVICES="$DIAG_GPU" PDE_WM_CUDA_MEM_FRACTION="$DIAG_FRAC" \
  python3 scripts/run_controlgym_benchmark.py \
    --cache-path data/generated_v4/controlgym_allen_cahn_n050.pt \
    --out-dir outputs/wave4_controlgym_n050 \
    --epochs 60 \
    --noise-std 0.5 \
    --seeds 42 43

echo "=== [Wave-4 Step 7] Running Matched-Protocol PDEBench Burgers1D Evaluation via HF-Mirror ==="
CUDA_VISIBLE_DEVICES="$DIAG_GPU" PDE_WM_CUDA_MEM_FRACTION="$DIAG_FRAC" \
  env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY -u all_proxy -u ALL_PROXY HF_ENDPOINT=https://hf-mirror.com \
  python3 scripts/run_pdebench_eval.py \
    --runs-dir outputs/wave4_main \
    --out-dir outputs/wave4_pdebench \
    --cache-dir data/pdebench_cache

echo "=== [Wave-4 COMPLETE] All 90 main jobs, 6 diagnostics, ControlGym (0.05/0.5), and PDEBench matched eval finished cleanly ==="
