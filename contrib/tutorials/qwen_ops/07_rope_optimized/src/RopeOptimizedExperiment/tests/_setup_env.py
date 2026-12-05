"""
Automatic environment setup: detect CANN + set LD_LIBRARY_PATH, restarting via os.execve if needed.

NPU test scripts only need to import this at the top:
    from _setup_env import auto_setup
    auto_setup()

Afterward, the CANN environment is ready and torch/torch_npu can be imported directly.

Mechanism:
  1. Check whether ASCEND_HOME_PATH is already set.
  2. If not set, search CANN installation directories and capture the environment after sourcing via bash subprocess.
  3. Merge LD_LIBRARY_PATH (including the project's out/lib + torch lib).
  4. If the environment changed, restart the current process via os.execve (guarded by a sentinel to prevent loops).
"""

import os
import sys
import subprocess
import glob as _g
from pathlib import Path

_SENTINEL = "_NPU_ENV_READY"


def _find_cann_root():
    """Search for the CANN installation root directory and return (cann_root, set_env_script) or (None, None)."""
    candidates = [
        os.path.expanduser("~/Ascend/ascend-toolkit/latest"),
        os.path.expanduser("~/Ascend/ascend-toolkit/cann-*"),
        os.path.expanduser("~/CANN/ascend-toolkit"),
        os.path.expanduser("~/CANN/cann-*"),
        "/usr/local/Ascend/ascend-toolkit/latest",
    ]

    for pat in candidates:
        for d in sorted(_g.glob(pat)):
            if not os.path.isdir(d):
                continue

            # Support both set_env.sh and bin/setenv.bash naming conventions
            for script in ["set_env.sh", "bin/setenv.bash"]:
                sp = os.path.join(d, script)
                if os.path.isfile(sp):
                    return d, sp

    return None, None


def _capture_cann_env(script_path):
    """Capture CANN environment variables by sourcing the setup script in bash."""
    try:
        result = subprocess.run(
            ["bash", "-c", f"source '{script_path}' >/dev/null 2>&1 && env"],
            capture_output=True, text=True, timeout=10,
        )
        if result.returncode != 0:
            return {}

        env = {}
        for line in result.stdout.splitlines():
            if "=" in line:
                key, _, val = line.partition("=")
                env[key] = val
        return env
    except Exception:
        return {}


def _find_torch_lib():
    """Get the torch lib directory."""
    try:
        import torch
        return str(Path(torch.__path__[0]) / "lib")
    except Exception:
        return ""


def auto_setup():
    """Automatically set up the CANN environment; return immediately if already ready."""

    if os.environ.get(_SENTINEL) == "1":
        return  # Sentinel: already restarted once, do not repeat

    root = Path(__file__).resolve().parents[1]  # QwenRoPeCustomOpt/
    out_lib = str(root / "out" / "lib")
    torch_lib = _find_torch_lib()
    env_changed = False

    # ── 1. CANN environment ──
    asc_home = os.environ.get("ASCEND_HOME_PATH", "")
    if not asc_home or not os.path.isdir(asc_home):
        cann_root, set_script = _find_cann_root()
        if cann_root and set_script:
            cann_env = _capture_cann_env(set_script)
            if cann_env:
                os.environ.update(cann_env)
                env_changed = True

    # ── 2. TORCH_DEVICE_BACKEND_AUTOLOAD ──
    if os.environ.get("TORCH_DEVICE_BACKEND_AUTOLOAD", "") != "0":
        os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
        env_changed = True

    # ── 3. LD_LIBRARY_PATH ──
    cur_ld = set(os.environ.get("LD_LIBRARY_PATH", "").split(":"))
    need = [out_lib]
    if torch_lib:
        need.append(torch_lib)
    missing = [d for d in need if d and d not in cur_ld]

    if missing:
        os.environ["LD_LIBRARY_PATH"] = ":".join(missing + list(cur_ld - {""}))
        env_changed = True

    # ── 4. Restart via os.execve if environment changed ──
    if env_changed:
        os.environ[_SENTINEL] = "1"
        os.execve(sys.executable, [sys.executable] + sys.argv, os.environ)
