#!/usr/bin/env python3
"""Aggregate multi-seed experiment summary.json files into Markdown and CSV tables."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Dict, List


def _mean_std(vals: List[float]) -> str:
    if not vals:
        return "N/A"
    mean = sum(vals) / len(vals)
    if len(vals) == 1:
        return f"{mean:.3f}"
    var = sum((v - mean) ** 2 for v in vals) / (len(vals) - 1)
    return f"{mean:.3f} +/- {math.sqrt(var):.3f}"


def main() -> int:
    parser = argparse.ArgumentParser(description="Summarize PDE-WM experiment runs.")
    parser.add_argument("runs_dir", type=Path, default=Path("outputs/wave1_runs"), nargs="?")
    args = parser.parse_args()

    summaries = sorted(args.runs_dir.glob("*/summary.json"))
    if not summaries:
        print(f"No summary.json files found under {args.runs_dir}")
        return 0

    grouped: Dict[tuple[str, str], List[dict]] = defaultdict(list)
    for sp in summaries:
        rec = json.loads(sp.read_text(encoding="utf-8"))
        grouped[(rec["env"], rec["method"])].append(rec)

    def _agg(sub: dict) -> float:
        ju = float(sub["j_uncontrolled"])
        jc = float(sub["j_controlled"])
        return (ju - jc) / max(1e-6, ju) * 100.0

    rows = []
    for (env, method), recs in sorted(grouped.items()):
        rows.append(
            {
                "env": env,
                "method": method,
                "seeds": len(recs),
                "id_gain_pct": _mean_std([r["id_control"]["paired_gain_pct"] for r in recs]),
                "agg_id_pct": _mean_std([_agg(r["id_control"]) for r in recs]),
                "zs_energy_pct": _mean_std([r["zero_shot_energy_control"]["paired_gain_pct"] for r in recs]),
                "zs_energy_agg_pct": _mean_std([_agg(r["zero_shot_energy_control"]) for r in recs]),
                "zs_goal_pct": _mean_std([r["zero_shot_goal_control"]["paired_gain_pct"] for r in recs]),
                "drop50_pct": _mean_std([r["sensor_dropout_50pct"]["paired_gain_pct"] for r in recs]),
                "ood_gain_pct": _mean_std([r["ood_control"]["paired_gain_pct"] for r in recs]),
                "grad_cos": _mean_std([r["action_gradient_audit"]["per_state_cosine"] for r in recs]),
                "grad_pearson": _mean_std([r["action_gradient_audit"]["pooled_pearson"] for r in recs]),
                "blowup_100": _mean_std([r["long_rollout_100step"]["blowup_rate"] for r in recs]),
                "ms_per_step": _mean_std([r["id_control"]["plan_ms_per_step"] for r in recs]),
            }
        )

    csv_path = args.runs_dir / "summary_table.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    headers = list(rows[0].keys())
    md_lines = [
        f"# Summary Table ({args.runs_dir.name})",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for r in rows:
        md_lines.append("| " + " | ".join(str(r[h]) for h in headers) + " |")
    md_path = args.runs_dir / "summary_table.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print("\n".join(md_lines))
    print(f"\nSaved -> {csv_path} and {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
