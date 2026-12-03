"""Helpers for the LongCat-Next single-NPU notebook workflow.

The tutorial no longer vendors a recipes snapshot: chapter 2 bootstraps a full
clone of the upstream cann-recipes-infer repository pinned at
``INFER_BASE_COMMIT`` into the gitignored run workspace and applies the
single-NPU patch shipped under ``patches/``; later chapters reuse that clone.

The LongCat-Next recipe writes one structured ``result.json`` per request under
``models/longcat_next/res/<date>/<case>/results/<request_id>/``, so unlike the
Qwen tutorial no log-text parsing is required: metrics are read straight from
the JSON records.
"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import yaml

MODEL_REPO_ID = "meituan-longcat/LongCat-Next"
REQUIRED_CHECKPOINT_ENTRIES = (
    "model.safetensors.index.json",
    "assets",
    "image_decoder",
    "cosy24k_vocoder",
)
MIN_FREE_DISK_GB = 160  # 151GB BF16 weights + headroom

# Upstream cann-recipes-infer repo (contains LongCat-Next multi-NPU inference), full clone at runtime;
# checkout pinned INFER_BASE_COMMIT (baseline for single-NPU patch) and apply patch via git am.
INFER_REPO_URL = "https://gitcode.com/cann/cann-recipes-infer.git"
INFER_BASE_COMMIT = "969160e"
INFER_REPO_DIRNAME = "cann-recipes-infer"
SINGLE_NPU_PATCH_NAME = "longcat-next-single-npu.patch"
INFER_REPO_STATE_FILENAME = "infer_repo_state.json"


def _free_disk_gb(path: Path) -> float:
    return shutil.disk_usage(str(path)).free / (1024 ** 3)


def _validate_checkpoint(path: Path) -> None:
    """Verify that a checkpoint directory contains everything the recipe needs."""
    missing = [entry for entry in REQUIRED_CHECKPOINT_ENTRIES if not (path / entry).exists()]
    if missing:
        raise FileNotFoundError(
            f"Checkpoint directory is incomplete; missing {missing} (path: {path}). "
            "Please check whether the download was interrupted and retry (snapshot download supports resume)."
        )


def _ensure_free_space(download_root: Path) -> float:
    download_root.mkdir(parents=True, exist_ok=True)
    free_gb = _free_disk_gb(download_root)
    if free_gb < MIN_FREE_DISK_GB:
        raise RuntimeError(
            f"Disk for download directory {download_root} has only {free_gb:.0f}GB free, "
            f"below the required {MIN_FREE_DISK_GB}GB (weights are ~151GB). "
            "Please set LONGCAT_NEXT_DOWNLOAD_DIR to a larger disk, "
            "or set LONGCAT_NEXT_MODEL_PATH to an existing local checkpoint directory."
        )
    return free_gb


def _hub_root() -> Path:
    """Locate the cann-learning-hub repository root from this module's path."""
    for root in Path(__file__).resolve().parents:
        if (root / "tutorials" / "llm_inference").is_dir():
            return root
    raise RuntimeError("Cannot locate cann-learning-hub repository root (tutorials/llm_inference not found).")


def _tutorial_workspace_dir() -> Path:
    """The gitignored run workspace ``Sources/model_inference_optimization/longcat_next``."""
    return _hub_root() / "Sources" / "model_inference_optimization" / "longcat_next"


def _tutorial_dir() -> Path:
    """The tutorial directory ``tutorials/llm_inference/longcat_next``."""
    return _hub_root() / "tutorials" / "llm_inference" / "longcat_next"


def _model_path_cache_file() -> Path:
    """Locate the persistent resolved-model-path cache in the tutorial workspace.

    The cache lives under the notebook runtime workspace
    ``Sources/model_inference_optimization/longcat_next/`` (gitignored), so a
    successful resolution in chapter 2 is reused by chapters 3-6 and by later
    kernel sessions; deleting the workspace resets it.
    """
    return _tutorial_workspace_dir() / "resolved_model_path.txt"


def _write_model_path_cache(path: Path) -> None:
    """Persist a successfully resolved model path for later chapters/sessions."""
    cache_file = _model_path_cache_file()
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(str(path), encoding="utf-8")


def _download_from_modelscope(download_root: Path) -> Path:
    try:
        from modelscope import snapshot_download
    except Exception as exc:
        raise RuntimeError(
            "ModelScope download backend is unavailable. Please install modelscope (pip install modelscope==1.38.1), "
            "or set LONGCAT_NEXT_MODEL_PATH to a local model directory, "
            "or set LONGCAT_NEXT_DOWNLOAD_BACKEND=hf to use the Hugging Face mirror."
        ) from exc
    # Fast path: cache file is missing but ModelScope snapshot cache may already be complete
    # (e.g., user deleted resolved_model_path.txt); local-only validation without network or extra disk space.
    try:
        resolved = snapshot_download(MODEL_REPO_ID, cache_dir=str(download_root), local_files_only=True)
        print("[Model Download] Hit ModelScope local cache; skipping network check", flush=True)
        return Path(resolved)
    except Exception:
        pass
    free_gb = _ensure_free_space(download_root)
    print("[Model Download] Local cache miss; starting remote download "
          "(~151GB, ~25 min to 4 hr depending on bandwidth; resumable)", flush=True)
    print(f"[Model Download] Download dir = {download_root} (free disk {free_gb:.0f}GB)", flush=True)
    resolved = snapshot_download(MODEL_REPO_ID, cache_dir=str(download_root), max_workers=4)
    return Path(resolved)


def _download_from_huggingface(download_root: Path) -> Path:
    try:
        from huggingface_hub import snapshot_download
    except Exception as exc:
        raise RuntimeError(
            "huggingface_hub is unavailable. Please install huggingface-hub, "
            "or set LONGCAT_NEXT_MODEL_PATH to a local model directory."
        ) from exc
    # Default to hf-mirror.com; can be overridden via HF_ENDPOINT (e.g., official endpoint when using a proxy).
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    # Fast path: same as ModelScope branch, perform local-only validation first.
    try:
        resolved = snapshot_download(MODEL_REPO_ID, cache_dir=str(download_root), local_files_only=True)
        print("[Model Download] Hit Hugging Face local cache; skipping network check", flush=True)
        return Path(resolved)
    except Exception:
        pass
    free_gb = _ensure_free_space(download_root)
    print("[Model Download] Local cache miss; starting remote download "
          "(~151GB, ~25 min to 4 hr depending on bandwidth; resumable)", flush=True)
    print(f"[Model Download] Endpoint = {os.environ['HF_ENDPOINT']}, download dir = {download_root} "
          f"(free disk {free_gb:.0f}GB)", flush=True)
    resolved = snapshot_download(MODEL_REPO_ID, cache_dir=str(download_root), max_workers=4)
    return Path(resolved)


def resolve_model_path(quiet: bool = False) -> str:
    """Resolve the LongCat-Next checkpoint directory.

    Priority:
    1. ``LONGCAT_NEXT_MODEL_PATH`` pointing at an existing local checkpoint
       (validated, used directly, and written to the cache).
    2. The persistent cache file ``resolved_model_path.txt`` in the tutorial
       workspace -- written by any earlier successful resolution (e.g. the
       chapter-2 download), reused across chapters and kernel sessions.
    3. Remote download of ``meituan-longcat/LongCat-Next`` (about 151GB,
       resumable): a ``local_files_only`` probe of the snapshot cache runs
       before the network; backend ``modelscope`` (default) or ``hf``;
       requires >=160GB free disk. Successful resolutions are cached back.
    """
    # (1) Explicit environment variable takes precedence (and refreshes cache)
    env_path = os.environ.get("LONGCAT_NEXT_MODEL_PATH")
    if env_path:
        path = Path(env_path).expanduser()
        if (path / "model.safetensors.index.json").is_file():
            _validate_checkpoint(path)
            _write_model_path_cache(path)
            if not quiet:
                print(f"[Model Path] Using local checkpoint from environment variable: {path}")
            return str(path)
        raise FileNotFoundError(
            f"Directory specified by LONGCAT_NEXT_MODEL_PATH is missing model.safetensors.index.json: {path}"
        )

    # (2) Reuse path resolved by an earlier chapter/session (instant return, no download)
    cache_file = _model_path_cache_file()
    if cache_file.is_file():
        cached = Path(cache_file.read_text(encoding="utf-8").strip()).expanduser()
        if (cached / "model.safetensors.index.json").is_file():
            try:
                _validate_checkpoint(cached)
            except FileNotFoundError:
                pass
            else:
                # Not suppressed by quiet: explains why no download occurred.
                print(f"[Model Path] Reusing previously resolved model path: {cached}")
                print(f"[Model Path] (To re-resolve, delete cache file {cache_file})")
                return str(cached)
        cache_file.unlink(missing_ok=True)
        print(f"[Model Path] Cached path is no longer valid ({cached}); re-resolving")

    # (3) Remote branch: neutral status message first; size warning is printed only after cache miss
    backend = os.environ.get("LONGCAT_NEXT_DOWNLOAD_BACKEND", "modelscope").strip().lower()
    print("[Model Download] No local checkpoint or resolved cache found; checking cache / downloading weights ...", flush=True)
    if backend in {"modelscope", "ms"}:
        default_root = Path.home() / ".cache/modelscope"
        download_root = Path(os.environ.get("LONGCAT_NEXT_DOWNLOAD_DIR", default_root)).expanduser()
        resolved = _download_from_modelscope(download_root)
    elif backend in {"huggingface", "hf"}:
        default_root = Path.home() / ".cache/huggingface/hub"
        download_root = Path(os.environ.get("LONGCAT_NEXT_DOWNLOAD_DIR", default_root)).expanduser()
        resolved = _download_from_huggingface(download_root)
    else:
        raise ValueError("LONGCAT_NEXT_DOWNLOAD_BACKEND must be 'modelscope' or 'huggingface'.")

    _validate_checkpoint(resolved)
    _write_model_path_cache(resolved)
    print(f"[Model Download] Completed, path = {resolved}", flush=True)
    return str(resolved)


# ---------------------------------------------------------------------------
# Upstream cann-recipes-infer bootstrap (clone + pinned base + single-NPU patch)
# ---------------------------------------------------------------------------


def _git(repo_dir: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess:
    proc = subprocess.run(["git", "-C", str(repo_dir), *args], capture_output=True, text=True)
    if check and proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(f"git {' '.join(args)} failed ({repo_dir}): {detail}")
    return proc


def _read_infer_repo_state(state_file: Path) -> dict[str, Any]:
    try:
        state = json.loads(state_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return state if isinstance(state, dict) else {}


def _write_infer_repo_state(state_file: Path, **state: str) -> None:
    state_file.parent.mkdir(parents=True, exist_ok=True)
    state_file.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")


def _apply_single_npu_patch(repo_dir: Path, patch_file: Path) -> None:
    """``git am`` the single-NPU patch with an inline committer identity."""
    if not patch_file.is_file():
        raise FileNotFoundError(f"Single-NPU inference patch not found: {patch_file}")
    am = subprocess.run(
        [
            "git", "-C", str(repo_dir),
            "-c", "user.name=longcat-tutorial",
            "-c", "user.email=longcat-tutorial@local",
            "am", str(patch_file),
        ],
        capture_output=True,
        text=True,
    )
    if am.returncode != 0:
        subprocess.run(
            ["git", "-C", str(repo_dir), "am", "--abort"],
            capture_output=True,
            text=True,
        )
        detail = (am.stderr or am.stdout or "").strip()
        raise RuntimeError(
            f"git am failed to apply single-NPU patch (baseline {INFER_BASE_COMMIT}):\n{detail}\n"
            f"Manual recovery: cd {repo_dir} && git checkout -f --detach {INFER_BASE_COMMIT} && "
            f"git -c user.name=tutorial -c user.email=tutorial@local am {patch_file}"
        )


def _fix_infer_set_env_cann_path(repo_dir: Path) -> None:
    """Replace the upstream set_env.sh cann_path placeholder with the local CANN.

    In upstream ``executor/scripts/set_env.sh``, ``cann_path`` defaults to the
    ``your_cann_pkgs_path`` placeholder, which causes sourcing to fail at
    inference startup unless replaced. Here it is replaced with
    ``ASCEND_TOOLKIT_HOME`` (or ``ASCEND_HOME_PATH``) from the current
    environment, equivalent to the manual sed step in patches/README.md
    Section 3.2. Idempotent: skipped if already replaced.
    """
    set_env_sh = repo_dir / "executor" / "scripts" / "set_env.sh"
    if not set_env_sh.is_file():
        return
    text = set_env_sh.read_text(encoding="utf-8")
    if "your_cann_pkgs_path" not in text:
        return
    cann_home = os.environ.get("ASCEND_TOOLKIT_HOME") or os.environ.get("ASCEND_HOME_PATH")
    if not cann_home:
        raise EnvironmentError(
            "cann_path in upstream set_env.sh is a placeholder; replacing it requires "
            "ASCEND_TOOLKIT_HOME or ASCEND_HOME_PATH. Please source the CANN environment before running this notebook."
        )
    if not (Path(cann_home) / "bin" / "setenv.bash").is_file():
        print(f"[infer repo] Notice: {cann_home}/bin/setenv.bash does not exist; set_env.sh may still warn")
    set_env_sh.write_text(text.replace("your_cann_pkgs_path", cann_home), encoding="utf-8")
    print(f"[infer repo] Replaced cann_path in set_env.sh with {cann_home}")


def _find_sklearn_bundled_libgomp() -> Path | None:
    """Locate the libgomp bundled inside the importable sklearn, if any.

    Locate-only without importing: ``importlib.util.find_spec`` does not
    execute ``sklearn/__init__.py``, making it safe to call inside a kernel
    process that has already loaded torch (without triggering libgomp loading).
    Returns the installation that ``import sklearn`` will actually use (avoids
    picking the wrong copy in mixed environments). Conda or source-built
    sklearn links against system libgomp without ``scikit_learn.libs``,
    returning None.
    """
    try:
        spec = importlib.util.find_spec("sklearn")
    except (ImportError, ValueError):
        return None
    if spec is None or not spec.origin:
        return None
    libs_dir = Path(spec.origin).resolve().parent.parent / "scikit_learn.libs"
    if not libs_dir.is_dir():
        return None
    matches = sorted(libs_dir.glob("libgomp*.so*"))
    return matches[0] if matches else None


def _apply_gomp_tls_workaround(repo_dir: Path) -> None:
    """Append the libgomp static-TLS workaround into the cloned set_env.sh.

    Background: ``libtorch_cpu.so`` from PyPI torch (e.g., 2.8.0+cpu) loads
    both the system libgomp and its bundled ``torch.libs/libgomp-*.so``; inside
    the inference process, transformers transitively imports sklearn (via
    librosa), whose PyPI wheel bundles a third libgomp (with a hashed SONAME).
    Older glibc versions (e.g., 2.31 on Ubuntu 20.04) cannot fit a third copy in
    the static TLS surplus, causing ``cannot allocate memory in static TLS
    block`` and terminating the inference process.

    Fix: add sklearn's bundled libgomp to ``LD_PRELOAD`` so its TLS is
    allocated at process startup (counted at startup rather than consuming the
    dlopen surplus). Because of its hashed SONAME, it does not interfere with
    ``libgomp.so.1`` symbol resolution or torch/CANN OpenMP behavior.

    Idempotency and self-healing:

    - sklearn not installed or no bundled libgomp (conda / source build,
      unaffected) -> skip;
    - identical workaround block already present -> skip; path changed after
      sklearn upgrade -> replace block in place;
    - existing ``LD_PRELOAD`` (set by user or CANN) -> append at the end
      without altering precedence;
    - if the clone is reset via ``checkout -f``, this function re-runs inside
      ``ensure_infer_repo``.
    """
    set_env_sh = repo_dir / "executor" / "scripts" / "set_env.sh"
    if not set_env_sh.is_file():
        return
    libgomp = _find_sklearn_bundled_libgomp()
    if libgomp is None:
        return
    begin = "# >>> longcat-tutorial libgomp TLS workaround BEGIN >>>"
    end = "# <<< longcat-tutorial libgomp TLS workaround END <<<"
    block = "\n".join(
        [
            begin,
            "# torch (PyPI wheel, two libgomp copies) + sklearn wheel (third copy) exceed",
            "# older glibc static TLS surplus; preloading allocates TLS at process startup.",
            f'if [ -f "{libgomp}" ]; then',
            '    case ":${LD_PRELOAD:-}:" in',
            f'        *":{libgomp}:"*) ;;',
            f'        *) export LD_PRELOAD="${{LD_PRELOAD:+${{LD_PRELOAD}}:}}{libgomp}" ;;',
            "    esac",
            "fi",
            end,
        ]
    )
    text = set_env_sh.read_text(encoding="utf-8")
    begin_idx = text.find(begin)
    end_idx = text.find(end)
    if begin_idx != -1 and end_idx != -1 and end_idx > begin_idx:
        if text[begin_idx : end_idx + len(end)] == block:
            return
        text = text[:begin_idx] + block + text[end_idx + len(end) :]
        action = "Updated"
    else:
        # No block (first run) or unpaired markers (manual edit remnant): append full block at EOF
        if not text.endswith("\n"):
            text += "\n"
        text += "\n" + block + "\n"
        action = "Appended"
    set_env_sh.write_text(text, encoding="utf-8")
    print(f"[infer repo] {action} libgomp static-TLS workaround (LD_PRELOAD <- {libgomp})")


_PYTHON_GATE_ORIGINAL = (
    "def require_versions():\n"
    "    if sys.version_info[:2] != (3, 12):\n"
    "        raise RuntimeError(\n"
    '            f"Python={sys.version.split()[0]}; required 3.12 for the validated CANN 9.1.0 environment."\n'
    "        )\n"
)
_PYTHON_GATE_RELAXED = (
    "def require_versions():\n"
    "    if sys.version_info[:2] not in ((3, 11), (3, 12)):\n"
    "        raise RuntimeError(\n"
    '            f"Python={sys.version.split()[0]}; required 3.11 or 3.12 for the validated CANN 9.1.0 environment."\n'
    "        )\n"
)


def _relax_python_version_gate(repo_dir: Path) -> None:
    """Relax the Python version gate in the tutorial patch: 3.12 -> 3.11/3.12.

    The single-NPU patch pins the interpreter strictly to 3.12 inside
    ``require_versions()`` (matching the validated CANN 9.1.0 environment).
    Some host machines only have Python 3.11 (while satisfying the import chain
    and dependency versions), so this relaxes the cloned repo check to accept
    either 3.11 or 3.12, while still rejecting 3.13+ and 3.10-. The patch file
    itself remains untouched to preserve the upstream validation matrix; this
    helper belongs to the tutorial bootstrap host-adaptation layer (alongside
    cann_path replacement and the libgomp TLS workaround). Idempotent: skipped
    if already relaxed or if the upstream snippet has changed.
    """
    target = repo_dir / "models" / "longcat_next" / "models" / "model_infer.py"
    if not target.is_file():
        return
    text = target.read_text(encoding="utf-8")
    if _PYTHON_GATE_RELAXED in text or _PYTHON_GATE_ORIGINAL not in text:
        return
    target.write_text(text.replace(_PYTHON_GATE_ORIGINAL, _PYTHON_GATE_RELAXED), encoding="utf-8")
    print("[infer repo] Relaxed Python version gate in require_versions to 3.11/3.12 (was 3.12 only)")


def ensure_infer_repo(
    source_dir: Path | None = None,
    patch_file: Path | None = None,
    *,
    quiet: bool = False,
) -> Path:
    """Bootstrap the upstream cann-recipes-infer clone with the single-NPU patch.

    Target state (under gitignored run directory ``Sources/model_inference_optimization/
    longcat_next/cann-recipes-infer``):

    1. Full clone of ``INFER_REPO_URL`` (unlimited depth so future master
       advances do not break checkout);
    2. ``git checkout`` to the pinned baseline ``INFER_BASE_COMMIT`` (the base
       commit of the single-NPU patch, guaranteeing a clean ``git am``);
    3. ``git am`` to apply ``patches/longcat-next-single-npu.patch``.

    Idempotency and self-healing:

    - Not cloned -> run steps 1–3;
    - Cloned and HEAD matches the patch commit recorded in the state file ->
      reuse directly (works offline);
    - Cloned but state mismatches (interrupted am / wrong branch, etc.) ->
      ``git am --abort`` to clean up, then ``git checkout -f`` back to baseline
      and re-apply; ``checkout -f`` preserves untracked files, including
      runtime YAMLs (config/*.yaml), requests/assets symlinks, and res/ outputs.

    Returns the clone root directory.
    """
    if source_dir is None:
        source_dir = _tutorial_workspace_dir()
    if patch_file is None:
        patch_file = _tutorial_dir() / "patches" / SINGLE_NPU_PATCH_NAME
    repo_dir = source_dir / INFER_REPO_DIRNAME
    state_file = source_dir / INFER_REPO_STATE_FILENAME
    state = _read_infer_repo_state(state_file)

    def _record_state(head: str) -> None:
        _write_infer_repo_state(
            state_file,
            repo_url=INFER_REPO_URL,
            base_commit=INFER_BASE_COMMIT,
            patch_commit=head,
        )

    if (repo_dir / ".git").is_dir():
        head = _git(repo_dir, "rev-parse", "HEAD").stdout.strip()
        if state.get("base_commit") == INFER_BASE_COMMIT and state.get("patch_commit") == head:
            if not quiet:
                print(f"[infer repo] Reusing existing clone: {repo_dir}")
                print(f"[infer repo] Baseline {INFER_BASE_COMMIT} + single-NPU patch (HEAD={head[:12]})")
        else:
            if not quiet:
                print(
                    f"[infer repo] Existing clone state mismatches record (HEAD={head[:12]}); "
                    "resetting to baseline and re-applying patch ..."
                )
            _git(repo_dir, "am", "--abort", check=False)
            _git(repo_dir, "checkout", "-f", "--detach", INFER_BASE_COMMIT)
            _apply_single_npu_patch(repo_dir, patch_file)
            head = _git(repo_dir, "rev-parse", "HEAD").stdout.strip()
            _record_state(head)
            if not quiet:
                print(
                    f"[infer repo] Re-applied single-NPU patch on baseline {INFER_BASE_COMMIT} "
                    f"(HEAD={head[:12]})"
                )
    else:
        if repo_dir.exists():
            if not quiet:
                print(f"[infer repo] {repo_dir} is not a valid git clone; removing and re-cloning ...")
            shutil.rmtree(repo_dir)
        source_dir.mkdir(parents=True, exist_ok=True)
        if not quiet:
            print(f"[infer repo] Cloning {INFER_REPO_URL} (full clone, ~300MB, first run only)")
        subprocess.run(["git", "clone", INFER_REPO_URL, str(repo_dir)], check=True)
        _git(repo_dir, "checkout", "-f", "--detach", INFER_BASE_COMMIT)
        _apply_single_npu_patch(repo_dir, patch_file)
        head = _git(repo_dir, "rev-parse", "HEAD").stdout.strip()
        _record_state(head)
        if not quiet:
            print(f"[infer repo] Single-NPU patch applied (baseline {INFER_BASE_COMMIT}, HEAD={head[:12]})")

    _fix_infer_set_env_cann_path(repo_dir)
    _apply_gomp_tls_workaround(repo_dir)
    _relax_python_version_gate(repo_dir)
    return repo_dir


def ensure_request_assets(model_path: str, requests_dir: Path) -> Path:
    """Make sure ``requests/assets`` points at the checkpoint assets folder.

    Media paths inside a request manifest are resolved relative to the manifest
    directory, so the official demo assets (book.png / math1.wav / ...) are
    exposed through a symlink instead of copying files. The cloned infer repo
    is reused across chapters and sessions, so a stale symlink pointing at
    another (possibly removed) checkpoint is re-pointed at the current one.
    """
    assets_link = requests_dir / "assets"
    checkpoint_assets = Path(model_path) / "assets"
    if not checkpoint_assets.is_dir():
        raise FileNotFoundError(f"Checkpoint directory is missing assets folder: {checkpoint_assets}")
    if assets_link.is_symlink():
        try:
            if assets_link.resolve() == checkpoint_assets.resolve():
                return assets_link
        except OSError:
            pass
        assets_link.unlink()
        print(f"[Asset Setup] Symlink pointed elsewhere; re-pointed -> {checkpoint_assets}")
    elif assets_link.exists():
        return assets_link
    assets_link.symlink_to(checkpoint_assets, target_is_directory=True)
    print(f"[Asset Setup] Created symlink {assets_link} -> {checkpoint_assets}")
    return assets_link


def prepare_runtime_yaml(
    template_path: Path,
    output_path: Path,
    *,
    model_path: str | None = None,
    updates: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Copy a recipe YAML template, fill the model path and apply overrides.

    ``updates`` maps dotted config keys to values, e.g.
    ``{"model_config.enable_profiler": True}``.
    """
    config = yaml.safe_load(template_path.read_text(encoding="utf-8"))
    if model_path is not None:
        config.setdefault("model_config", {})["model_path"] = str(model_path)
    for dotted_key, value in (updates or {}).items():
        cursor: dict[str, Any] = config
        keys = dotted_key.split(".")
        for key in keys[:-1]:
            cursor = cursor.setdefault(key, {})
        cursor[keys[-1]] = value
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return config


def print_yaml_focus(yaml_path: Path) -> None:
    """Print the LongCat-Next-relevant fields of a recipe YAML."""
    config = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    model_config = config.get("model_config", {})
    custom = model_config.get("custom_params", {})
    multimodal = custom.get("multimodal", {})
    scheduler = config.get("scheduler_config", {})
    data_config = config.get("data_config", {})
    print("YAML file =", yaml_path)
    print("model_path =", model_config.get("model_path"))
    print("exe_mode =", model_config.get("exe_mode"))
    print("enable_profiler =", model_config.get("enable_profiler"))
    print("enable_moe_cpu_offload =", custom.get("enable_moe_cpu_offload"))
    print("enable_ngram_cpu_offload =", custom.get("enable_ngram_cpu_offload"))
    print("moe_chunk_max_len =", custom.get("moe_chunk_max_len"))
    print("request_file =", multimodal.get("request_file"))
    print("head_exe_mode =", multimodal.get("head_exe_mode"))
    print("enable_thinking =", multimodal.get("enable_thinking"))
    print("dataset =", data_config.get("dataset"))
    print("input_truncated_len =", data_config.get("input_truncated_len"))
    print("max_prefill_tokens =", scheduler.get("max_prefill_tokens"))
    print("max_new_tokens =", scheduler.get("max_new_tokens"))
    print("batch_size =", scheduler.get("batch_size"))


def find_recipe_case_dir(recipe_root: Path, yaml_path: Path) -> Path | None:
    """Locate the ``res/<date>/<model>_<yaml>`` directory for one run."""
    config = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    model_name = config.get("model_config", {}).get("model_name", "longcat_next")
    date = time.strftime("%Y%m%d")
    expected = recipe_root / "models" / "longcat_next" / "res" / date / f"{model_name}_{yaml_path.stem}"
    if expected.is_dir():
        return expected

    res_root = recipe_root / "models" / "longcat_next" / "res"
    candidates = sorted(
        res_root.glob(f"**/{model_name}_{yaml_path.stem}"),
        key=lambda path: path.stat().st_mtime,
    )
    return candidates[-1] if candidates else None


def ensure_recipe_log_ok(log_path: Path | None) -> None:
    """Fail loudly when log_0.log is missing or contains error markers."""
    if log_path is None or not log_path.is_file():
        raise RuntimeError("Recipe inference log_0.log was not found.")
    text = log_path.read_text(encoding="utf-8", errors="replace")
    failure_markers = ("Traceback (most recent call last)", "[ERROR]")
    if any(marker in text for marker in failure_markers):
        tail = "\n".join(text.splitlines()[-30:])
        print("[Recipe Inference] Error detected in log_0.log; recent log lines:")
        print(tail)
        raise RuntimeError(f"Recipe inference failed; see {log_path}")


def read_request_manifest(yaml_path: Path, recipe_root: Path | None = None) -> list[dict[str, Any]]:
    """Read the request manifest referenced by a recipe YAML.

    ``request_file`` inside the YAML is resolved relative to
    ``<recipe_root>/models/longcat_next``. When ``recipe_root`` is omitted it
    is derived by walking up from the YAML to the directory containing
    ``executor/scripts/infer.sh`` (the cloned cann-recipes-infer root); this
    works both for template YAMLs shipped in the clone and for notebook
    runtime YAMLs written into the clone's ``config/`` directory.
    """
    if recipe_root is None:
        for candidate in (yaml_path, *yaml_path.parents):
            if (candidate / "executor" / "scripts" / "infer.sh").is_file():
                recipe_root = candidate
                break
        else:
            raise RuntimeError(
                f"Cannot locate infer repo root from {yaml_path} (must contain executor/scripts/infer.sh); "
                "please pass recipe_root explicitly"
            )
    config = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    manifest_rel = config["model_config"]["custom_params"]["multimodal"]["request_file"]
    manifest_path = (Path(recipe_root) / "models" / "longcat_next" / manifest_rel).resolve()
    document = json.loads(manifest_path.read_text(encoding="utf-8"))
    return document["requests"]


def collect_request_metrics(
    recipe_root: Path,
    work_dir: Path,
    metrics_tag: str,
    yaml_path: Path,
) -> dict[str, Any]:
    """Collect per-request metrics from the result.json files of one run."""
    case_dir = find_recipe_case_dir(recipe_root, yaml_path)
    if case_dir is None:
        raise RuntimeError(f"Recipes output directory not found: {yaml_path.stem}")
    log_path = case_dir / "log_0.log"

    work_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir = work_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)

    ensure_recipe_log_ok(log_path)

    request_rows = []
    for result_path in sorted((case_dir / "results").glob("*/result.json")):
        record = json.loads(result_path.read_text(encoding="utf-8"))
        request_rows.append(
            {
                "id": record["id"],
                "task": record["task"],
                "generated_sequence_tokens": record.get("generated_sequence_tokens"),
                "autoregressive_seconds": round(record.get("autoregressive_seconds", 0.0), 3),
                "text": record.get("text", ""),
                "image_files": [Path(p).name for p in record.get("image_files", [])],
                "audio_files": [Path(p).name for p in record.get("audio_files", [])],
                "head_exe_mode": record.get("head_exe_mode"),
                "reached_token_budget": record.get("reached_token_budget"),
            }
        )
    if not request_rows:
        raise RuntimeError(f"No result.json found in results directory: {case_dir / 'results'}")

    generated_tokens = int(sum(row["generated_sequence_tokens"] for row in request_rows))
    total_time_s = float(sum(row["autoregressive_seconds"] for row in request_rows))
    tokens_per_second = generated_tokens / total_time_s if total_time_s > 0 else 0.0

    summary = {
        "metrics_tag": metrics_tag,
        "recipe_yaml_path": str(yaml_path),
        "recipe_case_dir": str(case_dir),
        "recipe_log_path": str(log_path),
        "num_requests": len(request_rows),
        "generated_tokens": generated_tokens,
        "total_time_s": round(total_time_s, 3),
        "tokens_per_second": round(tokens_per_second, 4),
        "requests": request_rows,
    }
    metrics_path = metrics_dir / f"{metrics_tag}_summary.json"
    metrics_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Metrics file =", metrics_path)
    print("Results directory =", case_dir)
    return summary
