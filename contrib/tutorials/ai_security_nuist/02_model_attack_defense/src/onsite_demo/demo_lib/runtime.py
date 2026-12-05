from __future__ import annotations

from typing import Iterable


def _mode_to_context(ms_mode: str):
    import mindspore.context as context

    normalized = str(ms_mode).upper().strip()
    if normalized == "GRAPH":
        return context.GRAPH_MODE
    if normalized == "PYNATIVE":
        return context.PYNATIVE_MODE
    raise ValueError("ms_mode must be 'GRAPH' or 'PYNATIVE'")


def _try_configure(target: str, ms_mode: str) -> None:
    import numpy as np
    import mindspore as ms
    import mindspore.context as context

    context.set_context(mode=_mode_to_context(ms_mode), device_target=target)
    probe = ms.Tensor(np.asarray([1.0], dtype=np.float32), ms.float32) + 1
    _ = probe.asnumpy()


def _candidate_devices(preferred: str, *, allow_cpu_fallback: bool = True) -> Iterable[str]:
    normalized = str(preferred or "auto").strip()
    if normalized.lower() == "auto":
        return ("Ascend", "GPU", "CPU")
    if normalized.upper() == "CPU":
        return ("CPU",)
    if not allow_cpu_fallback:
        return (normalized,)
    return (normalized, "CPU")


def configure_mindspore_device(
    preferred: str = "auto",
    ms_mode: str = "GRAPH",
    *,
    allow_cpu_fallback: bool = True,
) -> str:
    """Configure MindSpore with optional CPU fallback.

    Returns the actual device target. Missing Ascend/GPU never crashes the
    notebook when fallback is allowed; missing MindSpore is reported with
    SKIP_REASON for validation.
    """

    try:
        import mindspore as ms
    except ImportError as exc:
        message = f"SKIP_REASON=Unable to import MindSpore in the current Python environment: {exc}"
        print(message)
        raise ImportError(message) from exc

    errors: list[str] = []
    candidates = tuple(_candidate_devices(preferred, allow_cpu_fallback=allow_cpu_fallback))
    for index, target in enumerate(candidates):
        try:
            _try_configure(target, ms_mode)
            print(f"MindSpore version: {getattr(ms, '__version__', 'unknown')}")
            print(f"MindSpore execution mode: {str(ms_mode).upper().strip()}")
            print(f"Actual device target: {target}")
            if str(preferred).lower() == "auto" and target != "Ascend":
                print("Note: Ascend is currently unavailable; automatically falling back to an available device.")
            elif str(preferred).lower() != "auto" and target.upper() == "CPU" and str(preferred).upper() != "CPU":
                print(f"Note: Specified device {preferred} is unavailable; automatically falling back to CPU.")
            return target
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{target}: {exc}")
            has_next_device = index < len(candidates) - 1
            if target != "CPU" and has_next_device:
                print(f"Note: {target} is unavailable; trying the next device.")
            elif target != "CPU":
                print(f"Note: {target} is unavailable, and CPU fallback is disabled by the current configuration.")

    detail = "\n".join(errors)
    attempted = "/".join(candidates)
    raise RuntimeError(f"MindSpore device configuration failed after attempting {attempted}.\n{detail}")
