"""Aggregate the full 500-target panel and render the registered ablation table."""

import argparse
from datetime import date
import json
import math

import numpy as np
import pandas as pd
from src.evaluation.ablation import load_protocol
from src.evaluation.cli import project_path

LABELS = {
    "full_pat4": r"\textbf{Full KnitNet}",
    "generator_only": "Pretrained generator only",
    "random_roots_pat4": "Search from random roots",
    "random_repair_scope": "Random repair scope",
    "without_surrogate": "Without surrogate ranking",
    "fixed_repair_problem": "Fixed repair problem",
    "without_protected_beam": "Without protected proposal beam",
    "ridge_surrogate": "Linear (ridge) surrogate ranking",
    "continued_sampling": "Continued generator sampling",
}

ORDER = [
    "full_pat4",
    "generator_only",
    "continued_sampling",
    "random_roots_pat4",
    "random_repair_scope",
    "without_surrogate",
    "fixed_repair_problem",
    "without_protected_beam",
    "ridge_surrogate",
]

CHECKPOINTS = (5, 10, 15, 30, 45, 60)


def fmt(value: float, digits: int, bold: bool) -> str:
    """Format ``value`` to ``digits`` decimals, bolding it in LaTeX when ``bold`` is set."""
    if value is None or not math.isfinite(value):
        return "--"
    text = f"{value:.{digits}f}"
    return rf"\textbf{{{text}}}" if bold else text


def fmt_int(value: int, bold: bool) -> str:
    """Format an integer, bolding it in LaTeX when ``bold`` is set."""
    text = str(int(value))
    return rf"\textbf{{{text}}}" if bold else text


def latex_table(
    metrics: pd.DataFrame,
    *,
    target_count: int = 500,
    table_label: str = "tab:ablation500",
) -> str:
    """Render the aggregated ablation metrics as a LaTeX table."""
    metrics = metrics.set_index("arm").loc[ORDER].reset_index()
    maxima = {
        f"solved_{minute}m": int(metrics[f"solved_{minute}m"].max()) for minute in CHECKPOINTS
    }
    maxima.update(
        {"auc_60m": float(metrics.auc_60m.max()), "jaccard_60m": float(metrics.jaccard_60m.max())}
    )
    minimum_tts = float(metrics.time_to_solve_60m_minutes.min())
    lines = [
        r"\begin{table*}[t]",
        r"  \centering",
        r"  \small",
        r"  \setlength{\tabcolsep}{3pt}",
        rf"  \caption{{\textbf{{Ablations of KnitNet across post-initialization wall-clock budgets.}} Exact solved counts use all {target_count:,} frozen RNAcentral-v1.4 evaluation targets and seed 42. All generator-initialized variants start from the same 96 generator samples; the random-initialization variant uses the registered aRNAque-compatible control. AUC is normalized over 60 minutes; TTS is median first-exact time among targets solved by 60 minutes, including exact starting candidates at time zero; Jaccard is mean best pair-set Jaccard at 60 minutes.}}",
        rf"  \label{{{table_label}}}",
        r"  \resizebox{\textwidth}{!}{%",
        r"  \begin{tabular}{lccccccccc}",
        r"    \toprule",
        r"    & \multicolumn{6}{c}{Exact targets solved by search minute} & \multicolumn{3}{c}{60-minute metrics} \\",
        r"    \cmidrule(lr){2-7}\cmidrule(lr){8-10}",
        r"    Configuration & 5 & 10 & 15 & 30 & 45 & 60 & AUC $\uparrow$ & TTS (min) $\downarrow$ & Jaccard $\uparrow$ \\",
        r"    \midrule",
    ]
    for row in metrics.itertuples(index=False):
        if row.arm == "generator_only":
            lines.extend(
                [
                    r"    \midrule",
                    r"    \multicolumn{10}{l}{\textit{Generator and search controls}} \\",
                ]
            )
        elif row.arm == "random_repair_scope":
            lines.extend(
                [
                    r"    \midrule",
                    r"    \multicolumn{10}{l}{\textit{Search component ablations}} \\",
                ]
            )
        values = [LABELS[row.arm]]
        for minute in CHECKPOINTS:
            value = int(getattr(row, f"solved_{minute}m"))
            values.append(fmt_int(value, value == maxima[f"solved_{minute}m"]))
        values.append(
            fmt(row.auc_60m, 4, math.isclose(row.auc_60m, maxima["auc_60m"], abs_tol=5e-13))
        )
        values.append(
            fmt(
                row.time_to_solve_60m_minutes,
                2,
                math.isclose(row.time_to_solve_60m_minutes, minimum_tts, abs_tol=5e-13),
            )
        )
        values.append(
            fmt(
                row.jaccard_60m,
                4,
                math.isclose(row.jaccard_60m, maxima["jaccard_60m"], abs_tol=5e-13),
            )
        )
        lines.append("    " + " & ".join(values) + r" \\")
    lines.extend([r"    \bottomrule", r"  \end{tabular}%", r"  }", r"\end{table*}"])
    return "\n".join(lines) + "\n"


def aggregate(config, output):
    """Aggregate per-target results for every arm in the ablation protocol."""
    protocol = load_protocol(config)
    scored = pd.read_csv(project_path(protocol["source_roots"]["path"]))
    root_groups = dict(tuple(scored.groupby("target_id", sort=False)))
    panel = pd.read_csv(project_path(protocol["dataset"]["path"]))
    summaries = []
    per_target = []
    for arm in protocol["arms"]:
        times, jaccards, unfinished, failed = [], [], 0, 0
        counts = {m: 0 for m in CHECKPOINTS}
        for i, target in panel.iterrows():
            group = root_groups[target["name"]]
            if len(group) != 96 or sorted(group.sample_idx.tolist()) != list(range(96)):
                raise ValueError(f"Incomplete frozen roots for {target['name']}")
            root_exact = bool(group.rnss_exact.max())
            result = None
            if arm["kind"] == "static" or (root_exact and arm["root_source"] == "duplex6_b96"):
                result = {
                    "first_exact_seconds": 0.0 if root_exact else None,
                    "best_pair_jaccard": float(group.pair_jaccard.max()),
                    "rnss_exact": int(root_exact),
                }
                checkpoint_counts = {m: int(root_exact) for m in CHECKPOINTS}
            else:
                cell = project_path(output) / "production" / arm["id"] / f"{i:04d}"
                if (cell / "summary.json").is_file() and (cell / "COMPLETE").is_file():
                    result = json.loads((cell / "summary.json").read_text())
                    if (
                        result.get("status") != "complete"
                        or result.get("qualification_only")
                        or result.get("arm") != arm["id"]
                        or result.get("target_index") != i
                        or result.get("target_name") != target["name"]
                        or result.get("seed") != 42
                        or result.get("search_horizon_seconds") != 3600
                    ):
                        raise ValueError(f"Unregistered result: {cell}")
                    reads = pd.read_csv(cell / "checkpoints.csv")
                    if reads.checkpoint_minutes.tolist() != list(CHECKPOINTS):
                        raise ValueError(f"Incomplete checkpoint grid: {cell}")
                    if reads.completion_seconds.gt(reads.checkpoint_minutes * 60 + 1e-6).any():
                        raise ValueError(f"Late work credited at a checkpoint: {cell}")
                    checkpoint_counts = dict(
                        zip(reads.checkpoint_minutes, reads.rnss_exact.astype(int))
                    )
                elif (cell / "failure.json").exists():
                    failed += 1
                else:
                    unfinished += 1
            if result is None:
                continue
            solved = result.get("first_exact_seconds")
            if solved is not None:
                if not 0 <= float(solved) <= 3600 or not result["rnss_exact"]:
                    raise ValueError("Solve time does not match the registered horizon and outcome")
                times.append(float(solved))
            elif result["rnss_exact"]:
                raise ValueError("Exact result has no solve time")
            jaccards.append(float(result["best_pair_jaccard"]))
            for m in CHECKPOINTS:
                counts[m] += int(checkpoint_counts[m])
            per_target.append(
                {
                    "arm": arm["id"],
                    "target_index": i,
                    "target_name": target["name"],
                    "first_exact_seconds": solved,
                    "best_pair_jaccard": result["best_pair_jaccard"],
                }
            )
        complete = unfinished + failed == 0 and len(jaccards) == 500
        summaries.append(
            {
                "arm": arm["id"],
                "target_count": 500,
                "complete": complete,
                "lower_bound": not complete,
                "unfinished_targets": unfinished,
                "failed_targets": failed,
                **{f"solved_{m}m": counts[m] for m in CHECKPOINTS},
                "auc_60m": sum(1 - t / 3600 for t in times) / 500 if complete else None,
                "time_to_solve_60m_minutes": (
                    float(np.median(times) / 60) if complete and times else None
                ),
                "jaccard_60m": sum(jaccards) / 500 if complete else None,
            }
        )
    return summaries, per_target


def main():
    """Aggregate ablation results and optionally write the CSV and LaTeX report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/ablation500_protocol.json")
    parser.add_argument("--output", default="outputs/ablation500")
    parser.add_argument(
        "--report", help="Write CSV and LaTeX only when all nine full-panel arms are complete"
    )
    args = parser.parse_args()
    rows, targets = aggregate(args.config, args.output)
    print(json.dumps(rows, indent=2, allow_nan=False))
    if args.report:
        if not all(row["complete"] for row in rows):
            raise RuntimeError(
                "Final paper tables require all nine arms over the full 500-target panel"
            )
        report = project_path(args.report)
        if report.exists():
            raise FileExistsError(report)
        report.mkdir(parents=True)
        frame = pd.DataFrame(rows)
        frame.to_csv(report / "aggregate_metrics.csv", index=False)
        pd.DataFrame(targets).to_csv(report / "target_results.csv", index=False)
        (report / "table.tex").write_text(
            latex_table(frame, target_count=500, table_label="tab:ablation500")
        )
        (report / "README.md").write_text(
            f"# Ablation results\n\nEntry date: {date.today().isoformat()}.\n\nAll nine arms include all 500 registered targets.\n"
        )


if __name__ == "__main__":
    main()
