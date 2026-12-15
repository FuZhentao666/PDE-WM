#!/usr/bin/env python3
"""Pure-stdlib SSH helper for connecting to the shared pro5000 cluster.

Reads PRO5000_SSH_KEY and optional PRO5000_SSH_PASSPHRASE from environment
variables, normalizes OpenSSH private key formatting (including raw base64
bodies pasted without BEGIN/END markers), and streams sync/probe/exec commands
over OpenSSH without ever printing or persisting secret values.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Sequence


DEFAULT_HOST = os.environ.get("PRO5000_HOST", "")
DEFAULT_USER = os.environ.get("PRO5000_USER", "")
DEFAULT_PORT = int(os.environ.get("PRO5000_PORT", "22"))
DEFAULT_KEY_FILE = Path(os.environ.get("PRO5000_KEY_FILE", str(Path.home() / ".ssh" / "id_ed25519_pde_wm")))
REPO_ROOT = Path(__file__).resolve().parents[2]


def normalize_openssh_key(raw_key: str) -> str:
    """Normalize an OpenSSH private key string into valid PEM/OpenSSH format."""
    cleaned = raw_key.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not cleaned:
        raise ValueError("Empty SSH key content")

    begin_marker = "-----BEGIN OPENSSH PRIVATE KEY-----"
    end_marker = "-----END OPENSSH PRIVATE KEY-----"

    # Case 1: Generic PEM header/footer collapsed onto one line
    single_line_match = re.match(
        r"^(-----BEGIN [A-Z0-9 ]+-----)\s+(.*?)\s+(-----END [A-Z0-9 ]+-----)$",
        cleaned,
    )
    if "\n" not in cleaned and single_line_match:
        hdr, body, ftr = single_line_match.groups()
        b64 = "".join(body.split())
        lines = [b64[i : i + 70] for i in range(0, len(b64), 70)]
        return f"{hdr}\n" + "\n".join(lines) + f"\n{ftr}\n"

    # Case 2: Standard multiline key with BEGIN/END markers already present
    if "-----BEGIN" in cleaned and "-----END" in cleaned:
        return cleaned + "\n"

    # Case 3: Raw base64 body pasted without BEGIN/END lines
    b64_only = "".join(cleaned.split())
    if not re.fullmatch(r"[A-Za-z0-9+/=]+", b64_only):
        raise ValueError("Unrecognized SSH private key format")
    lines = [b64_only[i : i + 70] for i in range(0, len(b64_only), 70)]
    return f"{begin_marker}\n" + "\n".join(lines) + f"\n{end_marker}\n"


class EphemeralSSHContext:
    """Context manager preferring dedicated local keyfile, with env-var fallback."""

    def __init__(
        self,
        key_file: Path | None = DEFAULT_KEY_FILE,
        key_env: str = "PRO5000_SSH_KEY",
        pass_env: str = "PRO5000_SSH_PASSPHRASE",
    ) -> None:
        self.key_file = key_file
        self.key_env = key_env
        self.pass_env = pass_env
        self.tmpdir: Path | None = None
        self.key_path: Path | None = None
        self.askpass_path: Path | None = None

    def __enter__(self) -> "EphemeralSSHContext":
        if self.key_file is not None and self.key_file.exists():
            self.key_path = self.key_file
            self.tmpdir = None
            self.askpass_path = None
            return self

        raw_key = os.environ.get(self.key_env, "")
        if not raw_key.strip():
            raise RuntimeError(
                f"Neither keyfile ({self.key_file}) nor env var {self.key_env} is available."
            )

        normalized = normalize_openssh_key(raw_key)
        self.tmpdir = Path(tempfile.mkdtemp(prefix="pdewm_ssh_"))
        os.chmod(self.tmpdir, 0o700)

        self.key_path = self.tmpdir / "id_key"
        self.key_path.write_text(normalized, encoding="utf-8")
        os.chmod(self.key_path, 0o600)

        passphrase = os.environ.get(self.pass_env, "")
        if passphrase:
            self.askpass_path = self.tmpdir / "askpass.sh"
            self.askpass_path.write_text(
                "#!/usr/bin/env bash\nprintf '%s\\n' \"${" + self.pass_env + "}\"\n",
                encoding="utf-8",
            )
            os.chmod(self.askpass_path, 0o700)

        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self.tmpdir and self.tmpdir.exists():
            shutil.rmtree(self.tmpdir, ignore_errors=True)

    def build_env(self) -> dict[str, str]:
        env = os.environ.copy()
        if self.askpass_path is not None:
            env["SSH_ASKPASS"] = str(self.askpass_path)
            env["SSH_ASKPASS_REQUIRE"] = "force"
            env.setdefault("DISPLAY", "dummy:0")
        return env

    def build_ssh_base(self, host: str, user: str, port: int, timeout: int = 15) -> list[str]:
        assert self.key_path is not None
        cmd = [
            "ssh",
            "-i",
            str(self.key_path),
            "-p",
            str(port),
            "-o",
            "IdentitiesOnly=yes",
            "-o",
            f"ConnectTimeout={timeout}",
            "-o",
            "ServerAliveInterval=30",
            "-o",
            "ServerAliveCountMax=3",
            "-o",
            "StrictHostKeyChecking=accept-new",
        ]
        if self.askpass_path is None:
            cmd.extend(["-o", "BatchMode=yes"])
        cmd.append(f"{user}@{host}")
        return cmd


def run_remote(
    ctx: EphemeralSSHContext,
    host: str,
    user: str,
    port: int,
    remote_cmd: str,
    stdin_bytes: bytes | None = None,
    timeout: int = 60,
) -> subprocess.CompletedProcess[bytes]:
    if not host or not user:
        raise ValueError("Specify --host/--user or set PRO5000_HOST and PRO5000_USER environment variables.")
    cmd = ctx.build_ssh_base(host=host, user=user, port=port) + [remote_cmd]
    # start_new_session=True ensures OpenSSH detaches from any controlling tty so
    # SSH_ASKPASS is invoked when PRO5000_SSH_PASSPHRASE is supplied.
    return subprocess.run(
        cmd,
        input=stdin_bytes if stdin_bytes is not None else b"",
        env=ctx.build_env(),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
        timeout=timeout,
    )


def cmd_probe(args: argparse.Namespace) -> int:
    probe_script = r"""
set +e
echo "=== HOST ==="
hostname && uname -a
echo "=== MEM_CPU ==="
free -h && echo "CPUs: $(nproc)"
echo "=== DISK_DF ==="
df -h
echo "=== CANDIDATE_STORAGE_DIRS ==="
ls -ld ~ /data* /mnt* /SSD* /hdd* /work* /scratch* 2>/dev/null || true
echo "=== NVIDIA_SMI ==="
nvidia-smi
echo "=== GPU_QUERY ==="
nvidia-smi --query-gpu=index,uuid,name,memory.total,memory.used,memory.free,utilization.gpu --format=csv,noheader,nounits 2>/dev/null || true
echo "=== GPU_APPS ==="
nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv,noheader,nounits 2>/dev/null || true
echo "=== CONDA_PYTHON ==="
export PATH="$HOME/miniconda3/bin:$HOME/anaconda3/bin:$HOME/.local/bin:/usr/local/cuda/bin:$PATH"
which conda mamba uv python3 tmux git nvcc 2>/dev/null || true
conda info --envs 2>/dev/null || true
echo "=== PROXY_CHECK ==="
env | grep -iE "proxy|hf_" || true
ss -tln 2>/dev/null | grep 7897 || netstat -tln 2>/dev/null | grep 7897 || true
"""
    with EphemeralSSHContext(key_file=args.key_file) as ctx:
        proc = run_remote(ctx, args.host, args.user, args.port, probe_script, timeout=30)
    sys.stdout.write(proc.stdout.decode("utf-8", errors="replace"))
    if proc.stderr:
        sys.stderr.write(proc.stderr.decode("utf-8", errors="replace"))
    return proc.returncode


def cmd_sync(args: argparse.Namespace) -> int:
    excludes = [
        "--exclude=.git",
        "--exclude=__pycache__",
        "--exclude=.pytest_cache",
        "--exclude=*.pyc",
        "--exclude=outputs",
        "--exclude=data",
        "--exclude=external",
        "--exclude=results",
    ]
    tar_cmd = ["tar", *excludes, "-czf", "-", "-C", str(REPO_ROOT), "."]
    tar_proc = subprocess.run(tar_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
    remote_dir_q = args.remote_dir.replace("'", "'\"'\"'")
    remote_cmd = f"mkdir -p '{remote_dir_q}' && tar -xzf - -C '{remote_dir_q}'"
    with EphemeralSSHContext(key_file=args.key_file) as ctx:
        proc = run_remote(
            ctx,
            args.host,
            args.user,
            args.port,
            remote_cmd,
            stdin_bytes=tar_proc.stdout,
            timeout=300,
        )
    sys.stdout.write(proc.stdout.decode("utf-8", errors="replace"))
    if proc.stderr:
        sys.stderr.write(proc.stderr.decode("utf-8", errors="replace"))
    if proc.returncode == 0:
        print(f"Synced {REPO_ROOT} -> {args.user}@{args.host}:{args.remote_dir}")
    return proc.returncode


def cmd_exec(args: argparse.Namespace) -> int:
    remote_dir_q = args.remote_dir.replace("'", "'\"'\"'")
    wrapped = f"mkdir -p '{remote_dir_q}' && cd '{remote_dir_q}' && {args.cmd}"
    with EphemeralSSHContext(key_file=args.key_file) as ctx:
        proc = run_remote(ctx, args.host, args.user, args.port, wrapped, timeout=args.timeout)
    sys.stdout.write(proc.stdout.decode("utf-8", errors="replace"))
    if proc.stderr:
        sys.stderr.write(proc.stderr.decode("utf-8", errors="replace"))
    return proc.returncode


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="SSH helper for pro5000 cluster.")
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--user", default=DEFAULT_USER)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--key-file", type=Path, default=DEFAULT_KEY_FILE)

    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_probe = sub.add_parser("probe", help="Inspect hardware, GPUs, disks, and proxies.")
    p_probe.set_defaults(func=cmd_probe)

    p_sync = sub.add_parser("sync", help="Sync repository code to remote workspace.")
    p_sync.add_argument("--remote-dir", required=True)
    p_sync.set_defaults(func=cmd_sync)

    p_exec = sub.add_parser("exec", help="Execute a command inside remote workspace.")
    p_exec.add_argument("--remote-dir", required=True)
    p_exec.add_argument("--cmd", required=True)
    p_exec.add_argument("--timeout", type=int, default=300)
    p_exec.set_defaults(func=cmd_exec)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
