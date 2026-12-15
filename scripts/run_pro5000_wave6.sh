#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="${1:-$(pwd)}"
cd "$REPO_DIR"

MINIFORGE_DIR="${MINIFORGE_DIR:-$HOME/miniforge3}"
if [ -f "$MINIFORGE_DIR/etc/profile.d/conda.sh" ]; then
  source "$MINIFORGE_DIR/etc/profile.d/conda.sh"
  conda activate pde_wm || conda activate base || true
fi

export TMPDIR="$REPO_DIR/.tmp"
export PIP_CACHE_DIR="$REPO_DIR/.cache/pip"
export HF_HOME="$REPO_DIR/.cache/hf"
export TORCH_HOME="$REPO_DIR/.cache/torch"
export PYTHONUNBUFFERED=1
mkdir -p "$TMPDIR" "$PIP_CACHE_DIR" "$HF_HOME" "$TORCH_HOME" outputs/wave6_logs data/generated_v6

pick_slot() {
  while true; do
    SLOT_OUT="$(python3 -c '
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
' || true)"
    if [ -n "$SLOT_OUT" ]; then
      echo "$SLOT_OUT"
      return 0
    fi
    echo "[Wave-6] Waiting 20s for a safe idle GPU slot..." >&2
    sleep 20
  done
}

echo "=== [Wave-6 Phase 6.1 Step 1] Building 30 Route B v3 1D training jobs ==="
python3 - <<'EOF'
import json, sys
from pathlib import Path

envs = ["burgers1d", "ks1d"]
methods = [
    "ph_wm_cayley",
    "ph_wm_fixed_gain",
    "ph_wm_no_history",
    "ph_dreamer_rk4",
    "unconstrained_rssm",
]
seeds = [42, 43, 44]
jobs = []
for env in envs:
    for method in methods:
        for seed in seeds:
            jobs.append({
                "name": f"wave6_1d__{env}__{method}__s{seed}",
                "cmd": (
                    f"{sys.executable} scripts/run_experiment.py "
                    f"--dataset data/generated_v4/{env}_dataset.pt "
                    f"--method {method} --epochs 80 --warmup-epochs 5 --dt 0.2 "
                    f"--batch-size 32 --seed {seed} --out-dir outputs/wave6_route_b_1d"
                ),
            })

assert len(jobs) == 30, f"Expected 30 Wave-6 1D jobs, got {len(jobs)}"
Path("outputs/wave6_route_b_1d_manifest.json").write_text(json.dumps(jobs, indent=2), encoding="utf-8")
print(f"Wrote {len(jobs)} Phase 6.1 jobs -> outputs/wave6_route_b_1d_manifest.json")
EOF

echo "=== [Wave-6 Phase 6.1 Step 2] Launching 30 jobs on dynamic GPU scheduler ==="
python3 scripts/remote/gpu_scheduler.py \
  --jobs-file outputs/wave6_route_b_1d_manifest.json \
  --job-vram-mb 16384 \
  --safety-reserve-mb 14336 \
  --max-shared-util 40 \
  --log-dir outputs/wave6_logs/route_b_1d

echo "=== [Wave-6 Phase 6.1 Step 3] Summarizing Route B v3 1D results ==="
python3 scripts/summarize_results.py outputs/wave6_route_b_1d

P1_SLOT="$(pick_slot)"
P1_GPU="${P1_SLOT%% *}"
P1_FRAC="${P1_SLOT##* }"

echo "=== [Wave-6 Phase 6.1 Step 4] Running ControlGym allen_cahn (0.05 & 0.5, seeds 42 43 44) on GPU $P1_GPU ==="
CUDA_VISIBLE_DEVICES="$P1_GPU" PDE_WM_CUDA_MEM_FRACTION="$P1_FRAC" \
  python3 scripts/run_controlgym_benchmark.py \
    --cache-path data/generated_v4/controlgym_allen_cahn_n005.pt \
    --out-dir outputs/wave6_controlgym_n005 \
    --epochs 60 \
    --noise-std 0.05 \
    --seeds 42 43 44

CUDA_VISIBLE_DEVICES="$P1_GPU" PDE_WM_CUDA_MEM_FRACTION="$P1_FRAC" \
  python3 scripts/run_controlgym_benchmark.py \
    --cache-path data/generated_v4/controlgym_allen_cahn_n050.pt \
    --out-dir outputs/wave6_controlgym_n050 \
    --epochs 60 \
    --noise-std 0.5 \
    --seeds 42 43 44

echo "=== [Wave-6 Phase 6.1 Step 5] Running Matched-Protocol PDEBench Burgers1D on Route B v3 ==="
CUDA_VISIBLE_DEVICES="$P1_GPU" PDE_WM_CUDA_MEM_FRACTION="$P1_FRAC" \
  env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY -u all_proxy -u ALL_PROXY HF_ENDPOINT=https://hf-mirror.com \
  python3 scripts/run_pdebench_eval.py \
    --runs-dir outputs/wave6_route_b_1d \
    --out-dir outputs/wave6_pdebench \
    --cache-dir data/pdebench_cache

echo "=== [Wave-6 Phase 6.2 Step 1] Generating 1000-traj ns2d_jets dataset into data/generated_v6 ==="
GEN_SLOT="$(pick_slot)"
GEN_GPU="${GEN_SLOT%% *}"
GEN_FRAC="${GEN_SLOT##* }"
CUDA_VISIBLE_DEVICES="$GEN_GPU" PDE_WM_CUDA_MEM_FRACTION="$GEN_FRAC" \
  python3 scripts/generate_datasets.py \
    --env ns2d_jets \
    --out-dir data/generated_v6 \
    --total-trajs 1000 \
    --horizon 16 \
    --resolution 64 \
    --num-sensors 36 \
    --val-trajs 64 \
    --test-trajs 64 \
    --pert-eps 0.05 \
    --seed 42

echo "=== [Wave-6 Phase 6.2 Step 2] Building 39 dual-track training jobs on 1000-traj ns2d_jets ==="
python3 - <<'EOF'
import json, sys
from pathlib import Path

jets_methods = [
    "act_jepa",
    "act_jepa_endpoints_only",
    "act_jepa_no_bands",
    "act_jepa_no_idm",
    "lewm_pde",
    "pdejepa_act",
    "fno_mpc",
    "fno_hist_mpc",
    "ph_wm_cayley",
    "ph_wm_fixed_gain",
    "ph_wm_no_history",
    "ph_dreamer_rk4",
    "unconstrained_rssm",
]
jobs = []
for method in jets_methods:
    for seed in [42, 43, 44]:
        jobs.append({
            "name": f"wave6_jets__ns2d_jets__{method}__s{seed}",
            "cmd": (
                f"{sys.executable} scripts/run_experiment.py "
                f"--dataset data/generated_v6/ns2d_jets_dataset.pt "
                f"--method {method} --epochs 80 --warmup-epochs 5 --dt 0.2 "
                f"--batch-size 24 --seed {seed} --out-dir outputs/wave6_ns2d_jets"
            ),
        })

assert len(jobs) == 39, f"Expected 39 Wave-6 ns2d_jets jobs, got {len(jobs)}"
Path("outputs/wave6_ns2d_jets_manifest.json").write_text(json.dumps(jobs, indent=2), encoding="utf-8")
print(f"Wrote {len(jobs)} Phase 6.2 jobs -> outputs/wave6_ns2d_jets_manifest.json")
EOF

echo "=== [Wave-6 Phase 6.2 Step 3] Launching 39 ns2d_jets jobs on dynamic GPU scheduler ==="
python3 scripts/remote/gpu_scheduler.py \
  --jobs-file outputs/wave6_ns2d_jets_manifest.json \
  --job-vram-mb 16384 \
  --safety-reserve-mb 14336 \
  --max-shared-util 40 \
  --log-dir outputs/wave6_logs/ns2d_jets

echo "=== [Wave-6 Phase 6.2 Step 4] Summarizing Wave-6 ns2d_jets results ==="
python3 scripts/summarize_results.py outputs/wave6_ns2d_jets

DIAG_SLOT="$(pick_slot)"
DIAG_GPU="${DIAG_SLOT%% *}"
DIAG_FRAC="${DIAG_SLOT##* }"

echo "=== [Wave-6 Phase 6.2 Step 5] Running Unified Diagnostics on ns2d_jets (v6) & Route B v3 1D on GPU $DIAG_GPU ==="
CUDA_VISIBLE_DEVICES="$DIAG_GPU" PDE_WM_CUDA_MEM_FRACTION="$DIAG_FRAC" \
  python3 scripts/run_wave4_diagnostics.py \
    --runs-dir outputs/wave6_ns2d_jets \
    --data-dir data/generated_v6 \
    --out-dir outputs/wave6_diagnostics_jets \
    --seeds 42 43 44

CUDA_VISIBLE_DEVICES="$DIAG_GPU" PDE_WM_CUDA_MEM_FRACTION="$DIAG_FRAC" \
  python3 scripts/run_wave4_diagnostics.py \
    --runs-dir outputs/wave6_route_b_1d \
    --data-dir data/generated_v4 \
    --out-dir outputs/wave6_diagnostics_1d \
    --seeds 42 43 44

echo "=== [Wave-6 COMPLETE] All Phase 6.1 & Phase 6.2 runs, benchmarks, and diagnostics finished cleanly ==="
