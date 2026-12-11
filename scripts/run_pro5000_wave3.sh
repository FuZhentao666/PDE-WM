#!/usr/bin/env bash
# Turnkey Wave-3 ICML-2027 hardening launcher on pro5000.
# Preserves outputs/wave1_runs, outputs/wave2_runs, and data/generated_v2 untouched.

set -euo pipefail

WORKSPACE_DIR="${1:-$(pwd)}"
cd "$WORKSPACE_DIR"

export PATH="${MINIFORGE_DIR:-$HOME/miniforge3}/bin:$HOME/miniconda3/bin:$HOME/anaconda3/bin:$HOME/.local/bin:/usr/local/cuda/bin:$PATH"
export PYTHONPATH="$WORKSPACE_DIR:${PYTHONPATH:-}"

# Keep root filesystem (7.1G free) untouched by redirecting temp & cache directories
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

mkdir -p data/generated_v2 data/generated_v3 data/pdebench_cache
mkdir -p outputs/wave3_main outputs/wave3_ablations outputs/wave3_stiff_train
mkdir -p outputs/wave3_stress outputs/wave3_controlgym outputs/wave3_pdebench outputs/wave3_logs

echo "=== [Wave-3 Step 1] Verifying v2 matched-budget datasets (reusing existing) ==="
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

echo "=== [Wave-3 Step 2] Generating Wave-3 Main manifest (72 jobs, 80 epochs, warmup=5, best-val ckpt) ==="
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
    bs = 24 if env == "ns2d_turb" else 32
    for method in methods:
        for seed in seeds:
            jobs.append({
                "name": f"main__{env}__{method}__s{seed}",
                "cmd": (
                    f"{sys.executable} scripts/run_experiment.py "
                    f"--dataset data/generated_v2/{env}_dataset.pt "
                    f"--method {method} --epochs 80 --warmup-epochs 5 --dt 0.2 "
                    f"--batch-size {bs} --seed {seed} --out-dir outputs/wave3_main"
                ),
            })

Path("outputs/wave3_main_manifest.json").write_text(json.dumps(jobs, indent=2), encoding="utf-8")
print(f"Wrote {len(jobs)} Wave-3 Main jobs -> outputs/wave3_main_manifest.json")
EOF

echo "=== [Wave-3 Step 3] Launching Wave-3 Main on cooperative shared-GPU scheduler ==="
python3 scripts/remote/gpu_scheduler.py \
  --jobs-file outputs/wave3_main_manifest.json \
  --job-vram-mb 16384 \
  --safety-reserve-mb 14336 \
  --max-shared-util 40 \
  --log-dir outputs/wave3_logs/main

echo "=== [Wave-3 Step 4] Generating Ablation (36 jobs) + Stiff dt=2.0 (4 jobs) manifest ==="
python3 - <<'EOF'
import json
import sys
from pathlib import Path

envs = ["burgers1d", "ks1d", "ns2d_turb"]
ablation_methods = [
    "act_jepa_no_sens",
    "act_jepa_no_idm",
    "act_jepa_no_bands",
    "ph_wm_no_fenv",
    "ph_wm_no_barrier",
    "ph_wm_no_kalman",
]
ablation_seeds = [42, 43]
jobs = []
for env in envs:
    bs = 24 if env == "ns2d_turb" else 32
    for method in ablation_methods:
        for seed in ablation_seeds:
            jobs.append({
                "name": f"ablation__{env}__{method}__s{seed}",
                "cmd": (
                    f"{sys.executable} scripts/run_experiment.py "
                    f"--dataset data/generated_v2/{env}_dataset.pt "
                    f"--method {method} --epochs 80 --warmup-epochs 5 --dt 0.2 "
                    f"--batch-size {bs} --seed {seed} --out-dir outputs/wave3_ablations"
                ),
            })

for env in ["ks1d", "ns2d_turb"]:
    bs = 24 if env == "ns2d_turb" else 32
    for method in ["ph_wm_cayley", "ph_dreamer_rk4"]:
        jobs.append({
            "name": f"stiff__{env}__{method}__dt2.0__s42",
            "cmd": (
                f"{sys.executable} scripts/run_experiment.py "
                f"--dataset data/generated_v2/{env}_dataset.pt "
                f"--method {method} --epochs 60 --warmup-epochs 5 --dt 2.0 "
                f"--batch-size {bs} --seed 42 --out-dir outputs/wave3_stiff_train"
            ),
        })

Path("outputs/wave3_ablation_stiff_manifest.json").write_text(json.dumps(jobs, indent=2), encoding="utf-8")
print(f"Wrote {len(jobs)} Ablation + Stiff jobs -> outputs/wave3_ablation_stiff_manifest.json")
EOF

echo "=== [Wave-3 Step 5] Launching Ablation + Stiff training on GPU scheduler ==="
python3 scripts/remote/gpu_scheduler.py \
  --jobs-file outputs/wave3_ablation_stiff_manifest.json \
  --job-vram-mb 16384 \
  --safety-reserve-mb 14336 \
  --max-shared-util 40 \
  --log-dir outputs/wave3_logs/ablation_stiff

echo "=== [Wave-3 Step 6] Summarizing Main & Ablation results ==="
python3 scripts/summarize_results.py outputs/wave3_main
python3 scripts/summarize_results.py outputs/wave3_ablations
python3 scripts/summarize_results.py outputs/wave3_stiff_train

STRESS_SLOT="$(python3 -c '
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
STRESS_GPU="${STRESS_SLOT%% *}"
STRESS_FRAC="${STRESS_SLOT##* }"

echo "=== [Wave-3 Step 7] Running Stiff-dt, 500-step, and 64->128 Super-Res Stress Tests on GPU $STRESS_GPU ==="
CUDA_VISIBLE_DEVICES="$STRESS_GPU" PDE_WM_CUDA_MEM_FRACTION="$STRESS_FRAC" \
  python3 scripts/run_wave3_stress_tests.py \
    --runs-dir outputs/wave3_main \
    --stiff-runs-dir outputs/wave3_stiff_train \
    --data-dir data/generated_v2 \
    --out-dir outputs/wave3_stress

echo "=== [Wave-3 Step 8] Running External ControlGym allen_cahn Benchmark on GPU $STRESS_GPU ==="
CUDA_VISIBLE_DEVICES="$STRESS_GPU" PDE_WM_CUDA_MEM_FRACTION="$STRESS_FRAC" \
  python3 scripts/run_controlgym_benchmark.py \
    --cache-path data/generated_v3/controlgym_allen_cahn.pt \
    --out-dir outputs/wave3_controlgym \
    --epochs 60 \
    --seeds 42 43

echo "=== [Wave-3 Step 9] Running External PDEBench Burgers Evaluation via HF-Mirror on GPU $STRESS_GPU ==="
CUDA_VISIBLE_DEVICES="$STRESS_GPU" PDE_WM_CUDA_MEM_FRACTION="$STRESS_FRAC" \
  env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY -u all_proxy -u ALL_PROXY HF_ENDPOINT=https://hf-mirror.com \
  python3 scripts/run_pdebench_eval.py \
    --runs-dir outputs/wave3_main \
    --out-dir outputs/wave3_pdebench \
    --cache-dir data/pdebench_cache

echo "=== [Wave-3 COMPLETE] All suites finished cleanly ==="
