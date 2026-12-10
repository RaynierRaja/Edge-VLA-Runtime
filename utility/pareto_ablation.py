#!/usr/bin/env python3
"""Run Pareto ablation across temporal pruning thresholds and export summary JSON/CSV."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
from pathlib import Path


def run_ablation(
    binary: Path,
    stream_dir: Path,
    model_path: Path | None,
    spec: Path,
    thresholds: list[float],
    out_dir: Path,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, float | str]] = []

    for thr in thresholds:
        cmd = [
            str(binary),
            "--stream",
            str(stream_dir),
            "--qualify",
            str(spec),
            "--diff-threshold",
            str(thr),
        ]
        if model_path is not None:
            cmd.extend(["--model", str(model_path)])
        subprocess.run(cmd, check=False)
        report_path = Path("qualification_report.json")
        telemetry_path = Path("telemetry_output.json")
        if report_path.exists() and telemetry_path.exists():
            rep = json.loads(report_path.read_text())
            tel = json.loads(telemetry_path.read_text())["summary"]
            rows.append(
                {
                    "diff_threshold": thr,
                    "status": rep["status"],
                    "p50_ms": rep["p50_ms"],
                    "p99_ms": rep["p99_ms"],
                    "peak_ram_mb": rep["peak_ram_mb"],
                    "mean_pruned_ratio": tel["mean_pruned_ratio"],
                    "accuracy_match": rep["accuracy_match"],
                }
            )

    csv_path = out_dir / "pareto_ablation.csv"
    if rows:
        with csv_path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"Wrote {len(rows)} ablation rows to {csv_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Temporal pruning Pareto ablation runner.")
    parser.add_argument("--binary", type=Path, default=Path("build/edge_vla_runtime"))
    parser.add_argument("--stream", type=Path, default=Path("data/sample_clip"))
    parser.add_argument("--model", type=Path, default=None)
    parser.add_argument("--spec", type=Path, default=Path("configs/budget_spec.json"))
    parser.add_argument("--out", type=Path, default=Path("benchmarks"))
    args = parser.parse_args()
    run_ablation(args.binary, args.stream, args.model, args.spec, [0.0, 0.02, 0.05, 0.10, 0.20], args.out)


if __name__ == "__main__":
    main()
