#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="${1:-$(pwd)}"
cd "$REPO_DIR"

for cand_conda in "${MINIFORGE_DIR:-}" "$HOME/miniforge3" "$HOME/anaconda3" "/opt/conda"; do
  if [ -n "$cand_conda" ] && [ -f "$cand_conda/etc/profile.d/conda.sh" ]; then
    source "$cand_conda/etc/profile.d/conda.sh"
    conda activate pde_wm || conda activate base || true
    break
  fi
done

export TMPDIR="$REPO_DIR/.tmp"
export PIP_CACHE_DIR="$REPO_DIR/.cache/pip"
export HF_HOME="$REPO_DIR/.cache/hf"
export TORCH_HOME="$REPO_DIR/.cache/torch"
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
mkdir -p "$TMPDIR" "$PIP_CACHE_DIR" "$HF_HOME" "$TORCH_HOME" outputs/wave7_logs data/generated_v7

echo "=== [Wave-7 Stage 7.0] P0 Archived Replay & ref500 Verification ==="
if [ -f "outputs/wave7_p0_archive/p0_replay_summary.json" ]; then
  echo "[SKIP] Stage 7.0 already complete: outputs/wave7_p0_archive/p0_replay_summary.json"
else
  KS_ARCHIVE="data/generated_v4/ks1d_dataset.pt"
  if [ -f "data/generated_v6/ks1d_dataset.pt" ]; then
    KS_ARCHIVE="data/generated_v6/ks1d_dataset.pt"
  fi
  P0_ARCH_ARGS=(--datasets "$KS_ARCHIVE")
  if [ -f "data/generated_v6/ns2d_jets_dataset.pt" ]; then
    P0_ARCH_ARGS+=(data/generated_v6/ns2d_jets_dataset.pt)
  fi
  if [ -f "results/wave6_archive/wave6_per_seed_summary.json" ]; then
    P0_ARCH_ARGS+=(--archive-json results/wave6_archive/wave6_per_seed_summary.json --require-j0-match)
  elif [ -f "outputs/wave6_per_seed_summary.json" ]; then
    P0_ARCH_ARGS+=(--archive-json outputs/wave6_per_seed_summary.json --require-j0-match)
  fi
  python3 scripts/run_p0_replay_audit.py \
    "${P0_ARCH_ARGS[@]}" \
    --out-dir outputs/wave7_p0_archive \
    --run-ref500
fi

echo "=== [Wave-7 Stage 7.1] Generating Missing Wave-7 Datasets (ns2d_jets_switch & ks1d_burnin) ==="
python3 - <<'EOF'
import json, sys
from pathlib import Path

candidates = [
    (
        "data/generated_v7/ns2d_jets_switch_dataset.pt",
        {
            "name": "wave7_gen__ns2d_jets_switch",
            "cmd": (
                f"{sys.executable} scripts/generate_datasets.py "
                "--env ns2d_jets_switch --out-dir data/generated_v7 "
                "--total-trajs 256 --horizon 16 --resolution 64 --num-sensors 36 "
                "--val-trajs 32 --test-trajs 64 --pert-eps 0.05 --seed 42"
            ),
        },
    ),
    (
        "data/generated_v7/ks1d_burnin_dataset.pt",
        {
            "name": "wave7_gen__ks1d_burnin",
            "cmd": (
                f"{sys.executable} scripts/generate_datasets.py "
                "--env ks1d_burnin --out-dir data/generated_v7 "
                "--total-trajs 400 --horizon 20 --burnin-steps 40 --num-sensors 8 "
                "--val-trajs 32 --test-trajs 64 --pert-eps 0.05 --seed 42"
            ),
        },
    ),
]
gen_jobs = [job for path_str, job in candidates if not Path(path_str).exists()]
Path("outputs/wave7_gen_manifest.json").write_text(json.dumps(gen_jobs, indent=2), encoding="utf-8")
print(f"Pending Stage 7.1 dataset jobs: {len(gen_jobs)} / {len(candidates)}")
EOF

if [ "$(python3 -c 'import json; print(len(json.load(open("outputs/wave7_gen_manifest.json"))))')" -gt 0 ]; then
  python3 scripts/remote/gpu_scheduler.py \
    --jobs-file outputs/wave7_gen_manifest.json \
    --job-vram-mb 16384 \
    --safety-reserve-mb 14336 \
    --max-shared-util 20 \
    --max-jobs-per-idle-gpu 2 \
    --log-dir outputs/wave7_logs/gen
else
  echo "[SKIP] Stage 7.1 datasets already exist."
fi

echo "=== [Wave-7 Stage 7.1b] P0 Classical Baselines on Wave-7 Datasets ==="
if [ -f "outputs/wave7_p0_v7/p0_replay_summary.json" ]; then
  echo "[SKIP] Stage 7.1b already complete: outputs/wave7_p0_v7/p0_replay_summary.json"
else
  python3 scripts/run_p0_replay_audit.py \
    --datasets data/generated_v7/ns2d_jets_switch_dataset.pt data/generated_v7/ks1d_burnin_dataset.pt \
    --out-dir outputs/wave7_p0_v7
fi

echo "=== [Wave-7 Stage 7.2] Resumable 58-Job Wave-7 Training Matrix ==="
python3 - <<'EOF'
import json, sys
from pathlib import Path

all_jobs = []
jets_methods = [
    "ph_wm_cayley_do",
    "ph_wm_cayley",
    "ph_wm_free_lowrank",
    "ph_wm_free_lowrank_do",
    "ph_wm_cayley_no_iso",
    "ph_wm_free_lowrank_no_iso",
    "ph_wm_rk4_free_lowrank",
    "ph_dreamer_rk4",
    "ph_wm_no_history",
    "unconstrained_rssm",
    "fno_mpc",
]
for method in jets_methods:
    for seed in (42, 43, 44):
        all_jobs.append((
            f"outputs/wave7_main/ns2d_jets_switch__{method}__seed{seed}/summary.json",
            {
                "name": f"wave7__ns2d_jets_switch__{method}__s{seed}",
                "cmd": (
                    f"{sys.executable} scripts/run_experiment.py "
                    "--dataset data/generated_v7/ns2d_jets_switch_dataset.pt "
                    f"--method {method} --epochs 60 --warmup-epochs 5 --dt 0.2 "
                    f"--batch-size 24 --seed {seed} --out-dir outputs/wave7_main"
                ),
            },
        ))

ks_methods = [
    "ph_wm_cayley_do",
    "ph_wm_cayley",
    "ph_wm_free_lowrank",
    "ph_wm_cayley_no_iso",
    "ph_wm_free_lowrank_no_iso",
    "ph_wm_no_history",
    "unconstrained_rssm",
]
for method in ks_methods:
    for seed in (42, 43, 44):
        all_jobs.append((
            f"outputs/wave7_main/ks1d_burnin__{method}__seed{seed}/summary.json",
            {
                "name": f"wave7__ks1d_burnin__{method}__s{seed}",
                "cmd": (
                    f"{sys.executable} scripts/run_experiment.py "
                    "--dataset data/generated_v7/ks1d_burnin_dataset.pt "
                    f"--method {method} --epochs 80 --warmup-epochs 5 --dt 0.2 "
                    f"--batch-size 32 --seed {seed} --out-dir outputs/wave7_main"
                ),
            },
        ))

burgers_ds = "data/generated_v4/burgers1d_dataset.pt"
if Path("data/generated_v6/burgers1d_dataset.pt").exists():
    burgers_ds = "data/generated_v6/burgers1d_dataset.pt"
for method in ("ph_wm_cayley_do", "ph_wm_free_lowrank"):
    for seed in (42, 43):
        all_jobs.append((
            f"outputs/wave7_main/burgers1d__{method}__seed{seed}/summary.json",
            {
                "name": f"wave7__burgers1d__{method}__s{seed}",
                "cmd": (
                    f"{sys.executable} scripts/run_experiment.py "
                    f"--dataset {burgers_ds} "
                    f"--method {method} --epochs 60 --warmup-epochs 5 --dt 0.2 "
                    f"--batch-size 32 --seed {seed} --out-dir outputs/wave7_main"
                ),
            },
        ))

assert len(all_jobs) == 58, f"Expected 58 total Wave-7 training jobs, got {len(all_jobs)}"
pending_jobs = [job for sum_path, job in all_jobs if not Path(sum_path).exists()]
Path("outputs/wave7_train_manifest.json").write_text(json.dumps(pending_jobs, indent=2), encoding="utf-8")
print(f"Pending Stage 7.2 training jobs: {len(pending_jobs)} / {len(all_jobs)} -> outputs/wave7_train_manifest.json")
EOF

if [ "$(python3 -c 'import json; print(len(json.load(open("outputs/wave7_train_manifest.json"))))')" -gt 0 ]; then
  python3 scripts/remote/gpu_scheduler.py \
    --jobs-file outputs/wave7_train_manifest.json \
    --job-vram-mb 16384 \
    --safety-reserve-mb 14336 \
    --max-shared-util 20 \
    --max-jobs-per-idle-gpu 3 \
    --log-dir outputs/wave7_logs/train
else
  echo "[SKIP] All 58 Stage 7.2 training jobs already finished."
fi

python3 scripts/summarize_results.py outputs/wave7_main

echo "=== [Wave-7 Stage 7.3] Launching Parallel ControlGym v2 & PDEBench Evaluations ==="
python3 - <<'EOF'
import json, sys
from pathlib import Path

cg_methods = "ph_wm_cayley ph_wm_cayley_do ph_wm_free_lowrank ph_wm_no_history unconstrained_rssm fno_mpc"
all_ext = [
    (
        "outputs/wave7_controlgym_ac_h20_n005/controlgym_v2_summary.json",
        {
            "name": "wave7_cg__ac_h20_n005",
            "cmd": (
                f"{sys.executable} scripts/run_controlgym_v2_benchmark.py "
                "--env allen_cahn --horizon 20 --noise-std 0.05 --sensor-mode full --epochs 60 --seeds 42 43 "
                "--cache-path data/generated_v7/cg_allen_cahn_h20_n005.pt --out-dir outputs/wave7_controlgym_ac_h20_n005 "
                f"--methods {cg_methods}"
            ),
        },
    ),
    (
        "outputs/wave7_controlgym_ac_h20_n050/controlgym_v2_summary.json",
        {
            "name": "wave7_cg__ac_h20_n050",
            "cmd": (
                f"{sys.executable} scripts/run_controlgym_v2_benchmark.py "
                "--env allen_cahn --horizon 20 --noise-std 0.5 --sensor-mode full --epochs 60 --seeds 42 43 "
                "--cache-path data/generated_v7/cg_allen_cahn_h20_n050.pt --out-dir outputs/wave7_controlgym_ac_h20_n050 "
                f"--methods {cg_methods}"
            ),
        },
    ),
    (
        "outputs/wave7_controlgym_ac_h100_n050/controlgym_v2_summary.json",
        {
            "name": "wave7_cg__ac_h100_n050",
            "cmd": (
                f"{sys.executable} scripts/run_controlgym_v2_benchmark.py "
                "--env allen_cahn --horizon 100 --noise-std 0.5 --sensor-mode full --epochs 50 --seeds 42 43 "
                "--cache-path data/generated_v7/cg_allen_cahn_h100_n050.pt --out-dir outputs/wave7_controlgym_ac_h100_n050 "
                f"--methods {cg_methods}"
            ),
        },
    ),
    (
        "outputs/wave7_controlgym_ks_full_n050/controlgym_v2_summary.json",
        {
            "name": "wave7_cg__ks_full_n050",
            "cmd": (
                f"{sys.executable} scripts/run_controlgym_v2_benchmark.py "
                "--env kuramoto_sivashinsky --horizon 20 --noise-std 0.5 --sensor-mode full --epochs 60 --seeds 42 43 "
                "--cache-path data/generated_v7/cg_ks_full_n050.pt --out-dir outputs/wave7_controlgym_ks_full_n050 "
                f"--methods {cg_methods}"
            ),
        },
    ),
    (
        "outputs/wave7_controlgym_ks_partial4_n050/controlgym_v2_summary.json",
        {
            "name": "wave7_cg__ks_partial4_n050",
            "cmd": (
                f"{sys.executable} scripts/run_controlgym_v2_benchmark.py "
                "--env kuramoto_sivashinsky --horizon 20 --noise-std 0.5 --sensor-mode partial4 --epochs 60 --seeds 42 43 "
                "--cache-path data/generated_v7/cg_ks_partial4_n050.pt --out-dir outputs/wave7_controlgym_ks_partial4_n050 "
                f"--methods {cg_methods}"
            ),
        },
    ),
    (
        "outputs/wave7_controlgym_ks_full_n005/controlgym_v2_summary.json",
        {
            "name": "wave7_cg__ks_full_n005",
            "cmd": (
                f"{sys.executable} scripts/run_controlgym_v2_benchmark.py "
                "--env kuramoto_sivashinsky --horizon 20 --noise-std 0.05 --sensor-mode full --epochs 60 --seeds 42 43 "
                "--cache-path data/generated_v7/cg_ks_full_n005.pt --out-dir outputs/wave7_controlgym_ks_full_n005 "
                f"--methods {cg_methods}"
            ),
        },
    ),
]

pb_dirs = [d for d in ("outputs/wave4_main", "outputs/wave6_route_b_1d", "outputs/wave7_main") if Path(d).exists()]
primary_pb = pb_dirs[0] if pb_dirs else "outputs/wave7_main"
extra_pb = " ".join(pb_dirs[1:])
fit_ds = "data/generated_v4/burgers1d_dataset.pt"
if Path("data/generated_v6/burgers1d_dataset.pt").exists():
    fit_ds = "data/generated_v6/burgers1d_dataset.pt"
extra_arg = f"--extra-runs-dirs {extra_pb}" if extra_pb else ""
all_ext.append((
    "outputs/wave7_pdebench/pdebench_matched_summary.json",
    {
        "name": "wave7_pdebench",
        "cmd": (
            f"env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY -u all_proxy -u ALL_PROXY HF_ENDPOINT=https://hf-mirror.com "
            f"{sys.executable} scripts/run_pdebench_eval.py --runs-dir {primary_pb} {extra_arg} "
            f"--fit-dataset {fit_ds} --out-dir outputs/wave7_pdebench --cache-dir data/pdebench_cache"
        ),
    },
))

pending_ext = [job for sum_path, job in all_ext if not Path(sum_path).exists()]
Path("outputs/wave7_ext_manifest.json").write_text(json.dumps(pending_ext, indent=2), encoding="utf-8")
print(f"Pending Stage 7.3 jobs: {len(pending_ext)} / {len(all_ext)} -> outputs/wave7_ext_manifest.json")
EOF

if [ "$(python3 -c 'import json; print(len(json.load(open("outputs/wave7_ext_manifest.json"))))')" -gt 0 ]; then
  python3 scripts/remote/gpu_scheduler.py \
    --jobs-file outputs/wave7_ext_manifest.json \
    --job-vram-mb 16384 \
    --safety-reserve-mb 14336 \
    --max-shared-util 20 \
    --max-jobs-per-idle-gpu 3 \
    --log-dir outputs/wave7_logs/ext
else
  echo "[SKIP] All Stage 7.3 jobs already finished."
fi

echo "=== [Wave-7 Stage 7.4a] Running P4 Candidate-Regret & Wave-6->Wave-7 Transfer Audits ==="
python3 - <<'EOF'
import json, sys
from pathlib import Path

w6_jets = "outputs/wave6_ns2d_jets" if Path("outputs/wave6_ns2d_jets").exists() else "outputs/wave6_main"
transfer_args = (
    f"--transfer-runs-dir {w6_jets} --transfer-dataset data/generated_v7/ns2d_jets_switch_dataset.pt"
    if Path(w6_jets).exists()
    else ""
)
all_p4 = [
    (
        "outputs/wave7_p4_jets_switch/candidate_regret_summary.json",
        {
            "name": "wave7_p4__ns2d_jets_switch",
            "cmd": (
                f"{sys.executable} scripts/run_candidate_regret_audit.py "
                "--runs-dir outputs/wave7_main --dataset data/generated_v7/ns2d_jets_switch_dataset.pt "
                "--out-dir outputs/wave7_p4_jets_switch "
                "--methods ph_wm_cayley_do ph_wm_cayley ph_wm_free_lowrank ph_wm_no_history unconstrained_rssm fno_mpc "
                f"{transfer_args}"
            ),
        },
    ),
    (
        "outputs/wave7_p4_ks_burnin/candidate_regret_summary.json",
        {
            "name": "wave7_p4__ks1d_burnin",
            "cmd": (
                f"{sys.executable} scripts/run_candidate_regret_audit.py "
                "--runs-dir outputs/wave7_main --dataset data/generated_v7/ks1d_burnin_dataset.pt "
                "--out-dir outputs/wave7_p4_ks_burnin "
                "--methods ph_wm_cayley_do ph_wm_cayley ph_wm_free_lowrank ph_wm_no_history unconstrained_rssm"
            ),
        },
    ),
]
pending_p4 = [job for sum_path, job in all_p4 if not Path(sum_path).exists()]
Path("outputs/wave7_p4_manifest.json").write_text(json.dumps(pending_p4, indent=2), encoding="utf-8")
print(f"Pending Stage 7.4a P4 jobs: {len(pending_p4)} / {len(all_p4)}")
EOF

if [ "$(python3 -c 'import json; print(len(json.load(open("outputs/wave7_p4_manifest.json"))))')" -gt 0 ]; then
  python3 scripts/remote/gpu_scheduler.py \
    --jobs-file outputs/wave7_p4_manifest.json \
    --job-vram-mb 16384 \
    --safety-reserve-mb 14336 \
    --max-shared-util 20 \
    --max-jobs-per-idle-gpu 2 \
    --log-dir outputs/wave7_logs/p4
else
  echo "[SKIP] All Stage 7.4a P4 jobs already finished."
fi

echo "=== [Wave-7 Stage 7.4b] Running Single-GPU End-to-End Batch=1 D5 Curves (>=200 iters) ==="
python3 - <<'EOF'
import json, sys
from pathlib import Path

all_d5 = [
    (
        "outputs/wave7_p4_d5_jets/candidate_regret_summary.json",
        {
            "name": "wave7_d5_excl__ns2d_jets_switch",
            "cmd": (
                f"{sys.executable} scripts/run_candidate_regret_audit.py "
                "--runs-dir outputs/wave7_main --dataset data/generated_v7/ns2d_jets_switch_dataset.pt "
                "--out-dir outputs/wave7_p4_d5_jets --only-d5 --seed-filter 42 --run-d5 --d5-iters 200 "
                "--methods ph_wm_cayley_do ph_wm_cayley fno_mpc"
            ),
        },
    ),
    (
        "outputs/wave7_p4_d5_ks/candidate_regret_summary.json",
        {
            "name": "wave7_d5_excl__ks1d_burnin",
            "cmd": (
                f"{sys.executable} scripts/run_candidate_regret_audit.py "
                "--runs-dir outputs/wave7_main --dataset data/generated_v7/ks1d_burnin_dataset.pt "
                "--out-dir outputs/wave7_p4_d5_ks --only-d5 --seed-filter 42 --run-d5 --d5-iters 200 "
                "--methods ph_wm_cayley_do ph_wm_cayley"
            ),
        },
    ),
]
pending_d5 = [job for sum_path, job in all_d5 if not Path(sum_path).exists()]
Path("outputs/wave7_d5_manifest.json").write_text(json.dumps(pending_d5, indent=2), encoding="utf-8")
print(f"Pending Stage 7.4b D5 jobs: {len(pending_d5)} / {len(all_d5)}")
EOF

if [ "$(python3 -c 'import json; print(len(json.load(open("outputs/wave7_d5_manifest.json"))))')" -gt 0 ]; then
  FOUND_EXCL=0
  for try_i in $(seq 1 60); do
    if python3 scripts/remote/gpu_scheduler.py --plan-only --no-shared --job-vram-mb 16384 --max-jobs-per-idle-gpu 1 >/dev/null 2>&1; then
      FOUND_EXCL=1
      break
    fi
    echo "[Stage 7.4b] Waiting for an exclusive idle GPU for D5 latency timing ($try_i/60)..."
    sleep 30
  done
  if [ "$FOUND_EXCL" -eq 1 ]; then
    echo "[D5_GPU_MODE] exclusive_idle_gpu"
    python3 scripts/remote/gpu_scheduler.py \
      --jobs-file outputs/wave7_d5_manifest.json \
      --no-shared \
      --max-jobs-per-idle-gpu 1 \
      --max-slots 1 \
      --log-dir outputs/wave7_logs/d5
  else
    echo "[D5_GPU_MODE] shared_fallback_max_util_5 (no exclusive GPU freed within 30m)"
    python3 scripts/remote/gpu_scheduler.py \
      --jobs-file outputs/wave7_d5_manifest.json \
      --job-vram-mb 16384 \
      --safety-reserve-mb 14336 \
      --max-shared-util 5 \
      --max-jobs-per-idle-gpu 1 \
      --max-slots 1 \
      --log-dir outputs/wave7_logs/d5
  fi
else
  echo "[SKIP] All Stage 7.4b D5 jobs already finished."
fi

echo "=== WAVE-7 ALL STAGES COMPLETED ==="
