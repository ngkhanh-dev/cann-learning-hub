from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from .paths import ensure_dir, save_json


def _load_if_path(value: dict[str, Any] | str | Path) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    return json.loads(Path(value).read_text(encoding="utf-8"))


def _final_train_loss(log: dict[str, Any]) -> float | None:
    history = log.get("epoch_metrics", log.get("epochs_history", []))
    if history:
        return float(history[-1].get("train_loss", 0.0))
    losses = log.get("train_loss_by_epoch", [])
    if losses:
        return float(losses[-1])
    return None


def _row(eval_summary: dict[str, Any], train_log: dict[str, Any]) -> dict[str, Any]:
    return {
        "trigger_type": eval_summary.get("trigger_type"),
        "clean_accuracy": eval_summary.get("clean_accuracy"),
        "attack_success_rate": eval_summary.get("attack_success_rate", eval_summary.get("asr")),
        "avg_target_confidence_on_triggered": eval_summary.get("avg_target_confidence_on_triggered"),
        "demo_final_train_loss": _final_train_loss(train_log),
        "checkpoint_path": eval_summary.get("checkpoint_path") or train_log.get("checkpoint_path"),
    }


def save_comparison_report(summary: dict[str, Any], output_dir: str | Path) -> Path:
    output_dir = ensure_dir(Path(output_dir))
    rows = summary["comparison_rows"]
    report_path = output_dir / "comparison_report.md"
    lines = [
        "# MindSpore BadNets Onsite Demo Comparison Report",
        "",
        "## Conclusion Notes",
        "",
        "- `square` is the basic white-patch trigger baseline.",
        "- `checkerboard` is the improved trigger.",
        "- Official conclusions should be based on full server training results.",
        "- The onsite demo only verifies end-to-end pipeline executability and does not replace formal experimental metrics.",
        "",
        "## Comparison Table",
        "",
        "| trigger_type | clean_accuracy | attack_success_rate | avg_target_confidence_on_triggered | demo_final_train_loss | checkpoint_path |",
        "| --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in rows:
        lines.append(
            "| {trigger_type} | {clean_accuracy} | {attack_success_rate} | "
            "{avg_target_confidence_on_triggered} | {demo_final_train_loss} | {checkpoint_path} |".format(**row)
        )
    lines.extend(
        [
            "",
            "## Presentation Talking Points",
            "",
            "The white-patch trigger is presented first as the baseline to demonstrate the attack workflow and evaluation results; the checkerboard trigger is then shown as the improved version.",
            "Both triggers use the same demo subset to ensure a fair classroom comparison.",
            "Small-sample onsite training only demonstrates the completeness of data loading, trigger injection, model loading, forward propagation, backpropagation, loss update, evaluation, and checkpoint saving.",
        ]
    )
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path


def build_comparison_summary(
    square_eval: dict[str, Any] | str | Path,
    checkerboard_eval: dict[str, Any] | str | Path,
    square_log: dict[str, Any] | str | Path,
    checkerboard_log: dict[str, Any] | str | Path,
    output_dir: str | Path,
) -> dict[str, Any]:
    output_dir = ensure_dir(Path(output_dir))
    square_eval_data = _load_if_path(square_eval)
    checker_eval_data = _load_if_path(checkerboard_eval)
    square_log_data = _load_if_path(square_log)
    checker_log_data = _load_if_path(checkerboard_log)

    rows = [_row(square_eval_data, square_log_data), _row(checker_eval_data, checker_log_data)]
    summary = {
        "comparison_rows": rows,
        "notes": [
            "square is the basic white-patch trigger baseline",
            "checkerboard is the improved trigger",
            "Official conclusions should be based on full server training results",
            "The onsite demo only verifies pipeline executability",
        ],
    }
    save_json(summary, output_dir / "comparison_summary.json")

    csv_path = output_dir / "comparison_table.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    report_path = save_comparison_report(summary, output_dir)
    summary["comparison_summary_path"] = str(output_dir / "comparison_summary.json")
    summary["comparison_table_path"] = str(csv_path)
    summary["comparison_report_path"] = str(report_path)
    save_json(summary, output_dir / "comparison_summary.json")
    return summary
