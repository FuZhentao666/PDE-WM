#!/usr/bin/env bash
# Split-routing environment bootstrapper for pro5000 (Blackwell + Miniforge3).
# Key safeguards verified on pro5000 (2026-12-10):
#   1. / has only ~7 GB free -> place TMPDIR & all caches inside $WORKSPACE_DIR
#   2. Clone existing Blackwell-ready `iws` env (PyTorch 2.7.1+cu128) offline into `pde_wm`
#      (NEVER overwrite with cu124 which breaks RTX PRO 5000 Blackwell sm_120!)
#   3. pip / conda -> BYPASS local proxy (Tencent/Aliyun PyPI & USTC conda-forge)
#   4. Hugging Face -> DIRECT via https://hf-mirror.com
#   5. GitHub -> VIA local proxy http://127.0.0.1:7897 with timeout & non-fatal fallback

set -euo pipefail

WORKSPACE_DIR="${1:-$(pwd)}"
ENV_NAME="${PDE_WM_CONDA_ENV:-pde_wm}"
BASE_CLONE_ENV="${PDE_WM_CLONE_ENV:-torch271_nccl_test}"
GH_PROXY_URL="${PDE_WM_GH_PROXY:-http://127.0.0.1:7897}"

export PATH="${MINIFORGE_DIR:-$HOME/miniforge3}/bin:$HOME/miniconda3/bin:$HOME/anaconda3/bin:$HOME/.local/bin:/usr/local/cuda/bin:$PATH"

mkdir -p "$WORKSPACE_DIR/external" "$WORKSPACE_DIR/data" "$WORKSPACE_DIR/outputs" \
  "$WORKSPACE_DIR/.tmp" "$WORKSPACE_DIR/.cache/pip" "$WORKSPACE_DIR/.cache/hf" "$WORKSPACE_DIR/.cache/torch"

export TMPDIR="$WORKSPACE_DIR/.tmp"
export PIP_CACHE_DIR="$WORKSPACE_DIR/.cache/pip"
export HF_HOME="$WORKSPACE_DIR/.cache/hf"
export TORCH_HOME="$WORKSPACE_DIR/.cache/torch"

run_direct() {
  env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY -u all_proxy -u ALL_PROXY \
    TMPDIR="$TMPDIR" PIP_CACHE_DIR="$PIP_CACHE_DIR" HF_HOME="$HF_HOME" TORCH_HOME="$TORCH_HOME" \
    "$@"
}

run_hf_direct() {
  env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY -u all_proxy -u ALL_PROXY \
    TMPDIR="$TMPDIR" PIP_CACHE_DIR="$PIP_CACHE_DIR" HF_HOME="$HF_HOME" TORCH_HOME="$TORCH_HOME" \
    HF_ENDPOINT="https://hf-mirror.com" \
    NO_PROXY="localhost,127.0.0.1,hf-mirror.com,.hf-mirror.com" \
    "$@"
}

run_gh_proxy() {
  if command -v curl >/dev/null 2>&1 && curl -s --max-time 2 -x "$GH_PROXY_URL" https://api.github.com/zen >/dev/null 2>&1; then
    env http_proxy="$GH_PROXY_URL" https_proxy="$GH_PROXY_URL" \
        HTTP_PROXY="$GH_PROXY_URL" HTTPS_PROXY="$GH_PROXY_URL" \
        "$@"
  else
    echo "[WARN] GitHub proxy $GH_PROXY_URL unreachable; falling back to direct"
    run_direct "$@"
  fi
}

echo "=== [1/4] Locating / Cloning Blackwell Conda environment in $WORKSPACE_DIR ==="
if command -v conda >/dev/null 2>&1; then
  CONDA_BASE="$(conda info --base)"
  # shellcheck disable=SC1091
  source "$CONDA_BASE/etc/profile.d/conda.sh"
  if [ ! -x "$CONDA_BASE/envs/$ENV_NAME/bin/python" ]; then
    rm -rf "$CONDA_BASE/envs/$ENV_NAME"
    if [ -x "$CONDA_BASE/envs/$BASE_CLONE_ENV/bin/python" ]; then
      echo "Cloning Blackwell-ready env '$BASE_CLONE_ENV' -> '$ENV_NAME' (proxy bypassed)..."
      if ! run_direct conda create -y -n "$ENV_NAME" --clone "$BASE_CLONE_ENV"; then
        echo "[WARN] Clone of '$BASE_CLONE_ENV' failed; creating fresh '$ENV_NAME' via USTC conda-forge..."
        rm -rf "$CONDA_BASE/envs/$ENV_NAME"
        run_direct conda create -y -n "$ENV_NAME" python=3.11 -c https://mirrors.ustc.edu.cn/anaconda/cloud/conda-forge/ --override-channels \
          || run_direct conda create -y -n "$ENV_NAME" python=3.11
      fi
    else
      echo "Creating fresh conda env '$ENV_NAME' (Python 3.11) bypassing proxy..."
      run_direct conda create -y -n "$ENV_NAME" python=3.11 -c https://mirrors.ustc.edu.cn/anaconda/cloud/conda-forge/ --override-channels \
        || run_direct conda create -y -n "$ENV_NAME" python=3.11
    fi
  fi
  conda activate "$ENV_NAME"
else
  echo "Conda not found; using Python venv at $WORKSPACE_DIR/.venv"
  if [ ! -d "$WORKSPACE_DIR/.venv" ]; then
    python3 -m venv "$WORKSPACE_DIR/.venv"
  fi
  # shellcheck disable=SC1091
  source "$WORKSPACE_DIR/.venv/bin/activate"
fi

echo "=== [2/4] Verifying PyTorch Blackwell CUDA & installing missing SciML deps ==="
TEST_GPU="$(python3 -c '
import json, subprocess
try:
    out = subprocess.check_output(["python3", "scripts/remote/gpu_scheduler.py", "--plan-only", "--job-vram-mb", "4096"], text=True)
    slots = json.loads(out)["usable_slots"]
    print(slots[0]["gpu_index"] if slots else 1)
except Exception:
    print(1)
')"

if ! CUDA_VISIBLE_DEVICES="$TEST_GPU" python -c "import torch; assert torch.cuda.is_available(); x=torch.randn(4,4,device='cuda'); assert (x@x).norm().item()>0" >/dev/null 2>&1; then
  echo "Installing PyTorch cu128 for Blackwell sm_120..."
  run_direct python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128 \
    || run_direct python -m pip install torch -i https://mirrors.aliyun.com/pypi/simple/
fi

MISSING_PKGS="$(python -c '
import importlib.util
req = [("numpy","numpy"),("scipy","scipy"),("h5py","h5py"),("einops","einops"),("gymnasium","gymnasium"),("yaml","pyyaml"),("tqdm","tqdm"),("matplotlib","matplotlib"),("huggingface_hub","huggingface_hub")]
print(" ".join(pip_name for mod, pip_name in req if importlib.util.find_spec(mod) is None))
')"
if [ -n "$MISSING_PKGS" ]; then
  echo "Installing missing SciML packages: $MISSING_PKGS"
  run_direct python -m pip install $MISSING_PKGS -i https://mirrors.cloud.tencent.com/pypi/simple \
    || run_direct python -m pip install $MISSING_PKGS -i https://mirrors.aliyun.com/pypi/simple/
else
  echo "All core SciML packages already present."
fi

echo "=== [3/4] Fetching optional external benchmark/baseline repos via GitHub proxy ==="
clone_or_skip() {
  local url="$1"
  local dest="$2"
  if [ -d "$dest/.git" ] || [ -d "$dest" ]; then
    echo "[SKIP] $dest already exists"
    return 0
  fi
  if timeout 60s bash -c "set -e; $(declare -f run_direct run_gh_proxy); GH_PROXY_URL='$GH_PROXY_URL'; run_gh_proxy git clone --depth 1 '$url' '$dest'"; then
    echo "[OK] cloned $url -> $dest"
  else
    echo "[WARN] git clone timed out or failed for $url (non-fatal; internal spectral envs ready)"
    rm -rf "$dest"
  fi
}

clone_or_skip "https://github.com/safe-autonomous-systems/fluidgym.git" "$WORKSPACE_DIR/external/fluidgym"
clone_or_skip "https://github.com/xiangyuan-zhang/controlgym.git" "$WORKSPACE_DIR/external/controlgym"
clone_or_skip "https://github.com/lukebhan/PDEControlGym.git" "$WORKSPACE_DIR/external/PDEControlGym"
clone_or_skip "https://github.com/Tanpig-X/PDE-JEPA.git" "$WORKSPACE_DIR/external/PDE-JEPA"
clone_or_skip "https://github.com/lucas-maes/le-wm.git" "$WORKSPACE_DIR/external/le-wm"

for pkg_dir in "$WORKSPACE_DIR/external/fluidgym" "$WORKSPACE_DIR/external/controlgym" "$WORKSPACE_DIR/external/PDEControlGym"; do
  if [ -f "$pkg_dir/pyproject.toml" ] || [ -f "$pkg_dir/setup.py" ]; then
    run_direct python -m pip install --no-deps -e "$pkg_dir" -i https://mirrors.cloud.tencent.com/pypi/simple || true
  fi
done

echo "=== [4/4] Verifying Torch CUDA Blackwell kernel & HF-Mirror connectivity ==="
CUDA_VISIBLE_DEVICES="$TEST_GPU" python -c "import torch, h5py, gymnasium, einops; x=torch.randn(8,8,device='cuda'); print('torch:', torch.__version__, 'cuda:', torch.version.cuda, 'dev:', torch.cuda.get_device_name(0), 'matmul:', (x@x).norm().item()>0)"
run_hf_direct python -c "import os, urllib.request; req=urllib.request.urlopen(os.environ['HF_ENDPOINT'], timeout=5); print('hf-mirror HTTP:', req.status)" || true
echo "Bootstrap finished cleanly."
