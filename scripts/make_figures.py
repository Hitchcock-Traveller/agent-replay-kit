#!/usr/bin/env python3
"""Render figures and RESULTS.md exclusively from measured JSON summaries."""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def dump_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def number(value, digits=4):
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "Y" if value else "N"
    if isinstance(value, int):
        return str(value)
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def integer(value):
    return "n/a" if value is None else str(int(value))


def fraction(numerator, denominator):
    if not denominator:
        return "n/a"
    return f"{numerator}/{denominator} = {100.0 * numerator / denominator:.2f}%"


def markdown_table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return "\n".join(lines)


def draw_figures(track_a, track_b, track_c, export_manifest, figure_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"figure.dpi": 160, "savefig.dpi": 160, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.2})

    labels = ["Track B: correct", "Track B: faulty"]
    pass_values = [0, 0]
    fail_values = [0, 0]
    unverified_values = [0, 0]
    if track_b:
        overall = track_b.get("overall", {})
        pass_values = [overall.get("correct_pass", 0), sum(1 for task in track_b.get("per_task", []) for verdict in task.get("faulty_results", {}).values() if verdict == "PASS")]
        fail_values = [overall.get("correct_runs", 0) - overall.get("correct_pass", 0), overall.get("faulty_fail", 0)]
        unverified_values = [0, sum(1 for task in track_b.get("per_task", []) for verdict in task.get("faulty_results", {}).values() if verdict == "UNVERIFIED")]
    if track_c and track_c.get("status") == "OK":
        overall = track_c.get("overall", {})
        labels.append("Track C: local LLM")
        pass_values.append(overall.get("pass", 0))
        fail_values.append(overall.get("fail", 0))
        unverified_values.append(overall.get("unverified", 0))
    fig, ax = plt.subplots(figsize=(9, 5.2))
    positions = list(range(len(labels)))
    bottoms = [0] * len(labels)
    colors = {"PASS": "#2a9d8f", "FAIL": "#e76f51", "UNVERIFIED": "#e9c46a"}
    for name, values in (("PASS", pass_values), ("FAIL", fail_values), ("UNVERIFIED", unverified_values)):
        bars = ax.bar(positions, values, bottom=bottoms, label=name, color=colors[name], width=0.62)
        for index, (bar, value) in enumerate(zip(bars, values)):
            total = pass_values[index] + fail_values[index] + unverified_values[index]
            if value > 0 and total:
                ax.text(bar.get_x() + bar.get_width() / 2, bottoms[index] + value / 2, f"{value} ({100 * value / total:.1f}%)", ha="center", va="center", fontsize=9, color="white" if name != "UNVERIFIED" else "black")
            bottoms[index] += value
    for index, position in enumerate(positions):
        ax.text(position, bottoms[index] + max(1, max(bottoms) * 0.015), f"N={bottoms[index]}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(positions, labels)
    ax.set_ylabel("Verified rollouts")
    ax.set_title("Independent verdict distribution")
    ax.legend(frameon=False, ncols=3, loc="upper center")
    ax.set_ylim(0, max(bottoms + [1]) * 1.18)
    fig.tight_layout()
    fig.savefig(figure_dir / "fig1_verdict_distribution.png", bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    corpus = (track_a or {}).get("corpus_scan", {})
    left_labels = ["tool_use", "tool_result", "paired", "unpaired", "orphans"]
    left_keys = ["tool_use_records", "tool_result_records", "paired_total", "unpaired_tool_use", "orphan_tool_results"]
    left_values = [corpus.get(key, 0) for key in left_keys]
    bars = axes[0].bar(left_labels, left_values, color="#457b9d")
    axes[0].set_title("Track A corpus and pairing")
    axes[0].set_ylabel("Records")
    axes[0].tick_params(axis="x", rotation=25)
    for bar, value in zip(bars, left_values):
        axes[0].text(bar.get_x() + bar.get_width() / 2, value, str(value), ha="center", va="bottom", fontsize=8)
    counts = (export_manifest or {}).get("counts", {})
    right_keys = ["trajectories_scanned", "pass", "fail", "sft_records", "dpo_pairs", "benchmark_tasks"]
    right_labels = ["scanned", "PASS", "FAIL", "SFT", "DPO", "benchmark"]
    right_values = [counts.get(key, 0) for key in right_keys]
    bars = axes[1].bar(right_labels, right_values, color="#6d597a")
    axes[1].set_title("Dataset export counts")
    axes[1].tick_params(axis="x", rotation=25)
    for bar, value in zip(bars, right_values):
        axes[1].text(bar.get_x() + bar.get_width() / 2, value, str(value), ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    fig.savefig(figure_dir / "fig2_data_export_pipeline.png", bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    timing = (track_b or {}).get("overall", {}).get("timing_ms", {})
    stage_values = [timing.get("reset_mean", 0) or 0, timing.get("record_mean", 0) or 0, timing.get("verify_mean", 0) or 0]
    bars = axes[0].bar(["reset", "record", "verify"], stage_values, color=["#8ab17d", "#457b9d", "#e9c46a"])
    axes[0].set_title("Track B mean stage latency")
    axes[0].set_ylabel("Milliseconds")
    for bar, value in zip(bars, stage_values):
        axes[0].text(bar.get_x() + bar.get_width() / 2, value, f"{value:.2f}", ha="center", va="bottom", fontsize=9)
    replay = (track_a or {}).get("replay_subset", {})
    replay_values = [replay.get("re_executed_steps", 0), replay.get("simulated_steps", 0), replay.get("skipped_unsafe_steps", 0)]
    bars = axes[1].bar(["re_executed", "simulated", "skipped_unsafe"], replay_values, color=["#2a9d8f", "#457b9d", "#e76f51"])
    axes[1].set_title("Track A replay step disposition")
    axes[1].set_ylabel("Steps")
    axes[1].tick_params(axis="x", rotation=18)
    for bar, value in zip(bars, replay_values):
        axes[1].text(bar.get_x() + bar.get_width() / 2, value, str(value), ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    fig.savefig(figure_dir / "fig3_timing_and_replay.png", bbox_inches="tight")
    plt.close(fig)


def build_results(track_a, track_b, track_c, crosscheck, export_manifest, pytest_summary):
    lines = [
        "<!-- AUTO-GENERATED by scripts/make_figures.py; do not hand-edit metrics. -->",
        "# Measured results",
        "",
        f"Generated UTC: {datetime.now(timezone.utc).isoformat()}",
        "",
        "Evidence grading: every numeric result below is ✅ measured or mechanically derived from the cited run JSON. Missing inputs are reported as unavailable, never replaced with assumed values.",
        "",
        "![Verdict distribution](figures/fig1_verdict_distribution.png)",
        "",
        "## Table 1 — Track A real corpus and sandbox replay",
        "",
    ]
    if not track_a:
        lines.append("Track A summary is not available.")
    else:
        corpus = track_a.get("corpus_scan", {})
        fields = [
            ("files_total", "Files total"), ("files_scanned", "Files scanned"), ("bytes_total", "Bytes total"), ("lines_total", "Lines total"),
            ("json_error_lines", "JSON error lines"), ("tool_use_records", "tool_use records"), ("tool_result_records", "tool_result records"),
            ("paired_total", "Paired total"), ("fingerprint_pairs", "Fingerprint pairs"), ("queue_fallback_pairs", "Queue fallback pairs"), ("id_pairs", "ID pairs"),
            ("unpaired_tool_use", "Unpaired tool_use"), ("orphan_tool_results", "Orphan tool_result"), ("non_adjacent_pairs", "Non-adjacent pairs"),
            ("naive_fifo_mispairings", "Per-tool-name FIFO mispairings (naive tool_name FIFO wrong pair count)"), ("naive_fifo_mispair_rate", "Per-tool-name FIFO mispair rate (per tool_result)"),
            ("redactions_applied", "Redactions"), ("path_rebases", "Path rebases"), ("empty_tool_output_dicts", "Empty {} outputs"),
            ("wall_time_sec", "Scan wall time (s)"), ("throughput_mb_per_sec", "Throughput (MB/s)"),
        ]
        lines.append(markdown_table(["Metric", "Measured value"], [[label, number(corpus.get(key))] for key, label in fields]))
        if corpus.get("scan_timestamp"):
            lines += ["", f"Scan timestamp (UTC): `{corpus.get('scan_timestamp')}` — live transcript corpus grows over time, so file/line counts reflect this scan moment.", ""]
        lines += ["", f"CLI wall time: **{number(track_a.get('scan_cli_wall_sec'))} s**. Sample candidates retained as count only: **{integer(corpus.get('sample_candidates_count'))}**.", ""]
        replay = track_a.get("replay_subset", {})
        true_count = replay.get("re_executed_feedback_match_true", 0)
        false_count = replay.get("re_executed_feedback_match_false", 0)
        rows = [
            ["Samples requested/completed/failed", f"{replay.get('samples_requested', 0)}/{replay.get('samples_completed', 0)}/{replay.get('samples_failed', 0)}"],
            ["Total steps", integer(replay.get("steps_total"))],
            ["Re-executed / simulated / skipped unsafe", f"{replay.get('re_executed_steps', 0)}/{replay.get('simulated_steps', 0)}/{replay.get('skipped_unsafe_steps', 0)}"],
            ["Orphan results skipped", integer(replay.get("orphan_results_skipped"))],
            ["Re-executed feedback match", fraction(true_count, true_count + false_count)],
            ["Re-executed share of attempted", number(replay.get("re_executed_share_of_attempted"))],
            ["Replay subset wall time (s)", number(replay.get("wall_time_sec"))],
        ]
        lines.append(markdown_table(["Replay metric", "Measured value"], rows))
    lines += ["", "## Table 2 — Track B deterministic reference policies", ""]
    if not track_b:
        lines.append("Track B summary is not available.")
    else:
        rows = []
        for scenario, aggregate in track_b.get("per_scenario", {}).items():
            rows.append([scenario, fraction(aggregate.get("correct_pass", 0), aggregate.get("correct_runs", 0)), fraction(aggregate.get("faulty_fail", 0), aggregate.get("faulty_runs", 0)), fraction(aggregate.get("no_sidecar_unverified", 0), aggregate.get("no_sidecar_runs", 0))])
        overall = track_b.get("overall", {})
        rows.append(["OVERALL", fraction(overall.get("correct_pass", 0), overall.get("correct_runs", 0)), fraction(overall.get("faulty_fail", 0), overall.get("faulty_runs", 0)), fraction(overall.get("no_sidecar_unverified", 0), overall.get("no_sidecar_runs", 0))])
        lines.append(markdown_table(["Scenario", "Correct PASS rate", "Faulty interception rate", "No-sidecar UNVERIFIED rate"], rows))
        repro = overall.get("reproducibility", {})
        timing = overall.get("timing_ms", {})
        lines += ["", markdown_table(["Reproducibility / latency / cost", "Measured value"], [
            ["Tasks identical in hash and verdict across K", fraction(repro.get("tasks_identical_workspace_hash_and_verdict_across_K", 0), repro.get("tasks_total", 0))],
            ["Runs matching first hash and verdict", fraction(repro.get("total_correct_runs_matching_first_hash_and_verdict", 0), overall.get("correct_runs", 0))],
            ["Mean reset / record / verify (ms)", f"{number(timing.get('reset_mean'), 2)} / {number(timing.get('record_mean'), 2)} / {number(timing.get('verify_mean'), 2)}"] ,
            ["Mean full pipeline (ms)", number(timing.get("pipeline_mean"), 2)],
            ["Paid API calls / cost", f"{overall.get('cost', {}).get('api_calls', 0)} / ¥{overall.get('cost', {}).get('api_cost_cny', 0.0):.2f}"],
            ["CLI errors", overall.get("cli_errors", {}).get("count", 0)],
        ]), "", "### Table 2b — Per-task detail", ""]
        detail_rows = []
        for task in track_b.get("per_task", []):
            faulty = "; ".join(f"{name.replace('solve_faulty_', '')}={verdict}" for name, verdict in task.get("faulty_results", {}).items())
            detail_rows.append([task.get("task_id"), ",".join(task.get("correct_verdicts", [])), faulty, "Y" if task.get("correct_workspace_hash_identical") else "N", number(task.get("mean_pipeline_ms"), 2)])
        lines.append(markdown_table(["Task", "Correct verdicts", "Faulty verdicts", "Hash reproducible", "Mean pipeline ms"], detail_rows))
        if overall.get("faulty_undetected"):
            lines += ["", "**Faulty runs not intercepted:** " + json.dumps(overall["faulty_undetected"], ensure_ascii=False)]
    lines += ["", "![Export pipeline](figures/fig2_data_export_pipeline.png)", "", "## Table 3 — Track C local Ollama rollouts", ""]
    if not track_c:
        lines.append("No Track C summary is present; no LLM performance is claimed.")
    elif track_c.get("status") != "OK":
        lines.append(f"Track C status: **{track_c.get('status')}**. {track_c.get('detail', '')}")
    else:
        lines += [f"Model: **{track_c.get('model')}**. Source: `runs/track_c_summary.json` (bounded online local sample aggregated from completed rollout directories on disk; not regenerated by default `reproduce.py` unless `--with-llm` is passed). {track_c.get('prompt_boundary', '')}", ""]
        if track_c.get("scope_note"):
            lines += [f"Scope note: {track_c.get('scope_note')}", ""]
        if track_c.get("pure_llm_dpo_pairs") is not None:
            lines += [f"Track C standalone export: **{track_c.get('pure_llm_sft_records', 0)}** SFT records (PASS only) and **{track_c.get('pure_llm_dpo_pairs', 0)}** pure LLM-vs-LLM DPO pairs (chosen/rejected both produced by the local LLM on the same task).", ""]
        rows = []
        for scenario, aggregate in track_c.get("per_scenario", {}).items():
            denominator = aggregate.get("pass", 0) + aggregate.get("fail", 0) + aggregate.get("unverified", 0)
            rows.append([scenario, aggregate.get("rollouts_completed", 0), f"{aggregate.get('pass', 0)}/{aggregate.get('fail', 0)}/{aggregate.get('unverified', 0)}/{aggregate.get('error', 0)}", fraction(aggregate.get("pass", 0), denominator), number(aggregate.get("mean_tool_steps"), 2), aggregate.get("total_tokens", 0), number(aggregate.get("mean_wall_sec_per_rollout"), 2)])
        overall = track_c.get("overall", {})
        denominator = overall.get("pass", 0) + overall.get("fail", 0) + overall.get("unverified", 0)
        rows.append(["OVERALL", overall.get("rollouts_completed", 0), f"{overall.get('pass', 0)}/{overall.get('fail', 0)}/{overall.get('unverified', 0)}/{overall.get('error', 0)}", fraction(overall.get("pass", 0), denominator), number(overall.get("mean_tool_steps"), 2), overall.get("total_tokens", 0), number(overall.get("mean_wall_sec_per_rollout"), 2)])
        lines.append(markdown_table(["Scenario", "Runs", "PASS/FAIL/UNVERIFIED/ERROR", "PASS rate", "Mean steps", "Total tokens", "Mean wall s"], rows))
        lines += ["", f"Prompt/eval tokens (overall): **{overall.get('total_prompt_eval_tokens', 0)}/{overall.get('total_eval_tokens', 0)}**. API cost: **¥{track_c.get('api_cost_cny', 0.0):.2f}**. {track_c.get('cost_note', '')}"]
        lines += [
            "",
            f"Generation config (from recorded rollouts): `{json.dumps(track_c.get('generation_config'), ensure_ascii=False)}`.",
            "",
            f"finished_tool_called: **{track_c.get('finished_tool_called_count', 'n/a')}/{overall.get('rollouts_completed', 0)}** · zero_turn_rollouts: **{track_c.get('zero_turn_rollouts', 'n/a')}** · total_parse_failures: **{track_c.get('total_parse_failures', 'n/a')}** · incomplete runs excluded: **{track_c.get('incomplete_runs_skipped', 'n/a')}**.",
            "",
        ]
        if track_c.get("scope_note"):
            lines += [f"{track_c.get('scope_note')}", ""]
    lines += ["", "## Table 4 — External CAD cross-check", ""]
    if not crosscheck:
        lines.append("External cross-check summary is not available.")
    elif crosscheck.get("status") != "OK":
        lines.append(f"Status: **{crosscheck.get('status')}** ({crosscheck.get('reason') or crosscheck.get('detail') or 'optional external gate not run on this host'}).")
    else:
        matched = crosscheck.get("matched_with_expect", 0)
        lines.append(markdown_table(["Metric", "Measured value"], [
            ["STL files checked / matched", f"{crosscheck.get('stl_files_checked', 0)}/{matched}"],
            ["Exact exit-code agreement", fraction(crosscheck.get("exact_code_agreement", 0), matched)],
            ["Binary PASS/FAIL agreement rate", number(crosscheck.get("binary_agreement_rate"))],
            ["Maximum volume relative difference vs normalized gate volume (%)", (f"{float(crosscheck.get('max_volume_rel_diff_pct')):.3e}" if crosscheck.get("max_volume_rel_diff_pct") is not None else "n/a")],
            ["Maximum area relative difference (%)", (f"{float(crosscheck.get('max_area_rel_diff_pct')):.3e}" if crosscheck.get("max_area_rel_diff_pct") is not None else "n/a")],
            ["Topology mismatches", crosscheck.get("topology_mismatch_count", 0)],
        ]))
    lines += ["", "![Timing and replay](figures/fig3_timing_and_replay.png)", "", "## Table 5 — Pytest", ""]
    if not pytest_summary:
        lines.append("No pytest JSON was supplied to this rendering run.")
    else:
        lines.append(markdown_table(["Passed", "Failed", "Exit code", "Wall seconds"], [[pytest_summary.get("passed"), pytest_summary.get("failed"), pytest_summary.get("exit_code"), number(pytest_summary.get("wall_sec"), 2)]]))
    lines += ["", "## Dataset export", ""]
    if not export_manifest:
        lines.append("No combined export manifest is available.")
    else:
        counts = export_manifest.get("counts", {})
        lines.append("LLM training export (`results/dataset/`: `sft.jsonl` and `dpo.jsonl` restricted to `source_group=llm_rollout` — never padded with scripted policies):")
        lines.append("")
        rows = [[key, counts.get(key, export_manifest.get(key, 0))] for key in ("trajectories_scanned", "pass", "fail", "unverified", "sft_records", "dpo_pairs", "benchmark_tasks", "sft_skipped_invalid", "repaired_interrupted_steps_total", "dropped_orphan_results_total")]
        lines.append(markdown_table(["Export metric (LLM SFT/DPO + benchmark)", "Count"], rows))
    ref_manifest = load_json(ROOT / "results" / "reference_fixtures" / "export_manifest.json")
    if ref_manifest:
        rc = ref_manifest.get("counts", {})
        lines += [
            "",
            "Separate reference-policy harness fixtures (`results/reference_fixtures/`, deduplicated per `(task_id, policy)`, **NOT general training data** — commands invoke reference scripts):",
            "",
            markdown_table(["Reference fixture metric", "Count"], [["sft.jsonl", rc.get("sft_records", 0)], ["dpo.jsonl", rc.get("dpo_pairs", 0)]]),
        ]
    lines.append("")
    text = "\n".join(lines)
    home = str(Path.home())
    import re as _re
    text = text.replace(home, "~")
    text = _re.sub(r"[A-Za-z]:[\\/]Users[\\/][^\\/\s\"']+", "<USER_HOME>", text)
    return text


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pytest-json")
    args = parser.parse_args()
    track_a = load_json(ROOT / "runs" / "track_a_summary.json")
    track_b = load_json(ROOT / "runs" / "track_b_summary.json")
    track_c = load_json(ROOT / "runs" / "track_c_summary.json")
    crosscheck = load_json(ROOT / "runs" / "external_crosscheck.json")
    export_path = ROOT / "results" / "dataset" / "export_manifest.json"
    if not export_path.exists():
        export_path = ROOT / "results" / "reference_fixtures" / "export_manifest.json"
    export_manifest = load_json(export_path)
    pytest_summary = load_json(Path(args.pytest_json)) if args.pytest_json else None
    draw_figures(track_a, track_b, track_c, export_manifest, ROOT / "docs" / "figures")
    results = build_results(track_a, track_b, track_c, crosscheck, export_manifest, pytest_summary)
    (ROOT / "docs" / "RESULTS.md").write_text(results, encoding="utf-8")
    print("MAKE_FIGURES_OK figures=3 results=docs/RESULTS.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
