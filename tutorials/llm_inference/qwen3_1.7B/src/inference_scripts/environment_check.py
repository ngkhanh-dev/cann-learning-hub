"""Dependency checks shared by the Qwen3-1.7B notebooks."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version as installed_version
from pathlib import Path


def read_pinned_requirements(requirements_path: Path) -> dict[str, str]:
    """Read the exact package pins from the unified requirements file."""
    pinned = {}
    for raw_line in requirements_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line or line.startswith("-"):
            continue
        name, separator, expected = line.partition("==")
        if not separator or not name.strip() or not expected.strip():
            raise ValueError(f"Unified dependencies must use exact version pins (package==version): {raw_line}")
        pinned[name.strip()] = expected.strip()
    return pinned


def version_matches(actual: str, expected: str) -> bool:
    """Match exact pins while accepting an installed local suffix when unpinned."""
    return actual == expected if "+" in expected else actual.split("+", 1)[0] == expected


def find_unmet_requirements(pinned: dict[str, str]) -> list[tuple[str, str | None, str]]:
    """Return missing packages and packages whose versions do not match."""
    unmet = []
    for name, expected in pinned.items():
        try:
            actual = installed_version(name)
        except PackageNotFoundError:
            actual = None
        if actual is None or not version_matches(actual, expected):
            unmet.append((name, actual, expected))
    return unmet


def require_unified_environment(requirements_path: Path) -> None:
    """Fail clearly when a later chapter is run before chapter 2 prepares the environment."""
    unmet = find_unmet_requirements(read_pinned_requirements(requirements_path))
    if not unmet:
        print("[Dependency Check] Unified environment is ready; reusing Chapter 2 environment")
        return

    details = ", ".join(
        f"{name}: current={actual or 'not installed'}, required={expected}"
        for name, actual, expected in unmet
    )
    raise RuntimeError(
        "Unified environment is not ready: "
        f"{details}. Please run the environment setup cell in 02_baseline_inference.ipynb first, "
        "then execute the chapters in order; this chapter does not automatically install or replace dependencies."
    )
