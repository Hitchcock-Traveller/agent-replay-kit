#!/usr/bin/env python3
"""Track B: deterministic reset/record/verify benchmark and export."""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def environment():
    env = dict(os.environ)
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(ROOT) + (os.pathsep + existing if existing else "")
    env.update({"GIT_TERMINAL_PROMPT": "0", "GCM_INTERACTIVE": "never", "PYTHONIOENCODING": "utf-8", "PYTHONDONTWRITEBYTECODE": "1"})
    return env


def ark(args, timeout=180):
    return subprocess.run([sys.executable, "-m", "agent_replay_kit", *map(str, args)], cwd=ROOT, env=environment(), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)


def dump_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def timed_ark(args, timeout=180):
    started = time.perf_counter()
    completed = ark(args, timeout=timeout)
    return completed, (time.perf_counter() - started) * 1000.0


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def aggregate(records):
    correct = [record for record in records if record["kind"] == "correct"]
    faulty = [record for record in records if record["kind"] == "faulty"]
    controls = [record for record in records if record["kind"] == "no_sidecar"]
    undetected = [{"task_id": r["task_id"], "policy": r["label"], "verdict": r["verdict"]} for r in faulty if r["verdict"] != "FAIL"]
    return {
        "correct_runs": len(correct),
        "correct_pass": sum(r["verdict"] == "PASS" for r in correct),
        "correct_pass_rate": ratio(sum(r["verdict"] == "PASS" for r in correct), len(correct)),
        "faulty_runs": len(faulty),
        "faulty_fail": sum(r["verdict"] == "FAIL" for r in faulty),
        "faulty_interception_rate": ratio(sum(r["verdict"] == "FAIL" for r in faulty), len(faulty)),
        "faulty_undetected": undetected,
        "no_sidecar_runs": len(controls),
        "no_sidecar_unverified": sum(r["verdict"] == "UNVERIFIED" for r in controls),
        "no_sidecar_unverified_rate": ratio(sum(r["verdict"] == "UNVERIFIED" for r in controls), len(controls)),
    }


def run_exports(export_root, all_tasks):
    help_result = ark(["export", "--help"], timeout=60)
    supports_roots = help_result.returncode == 0 and "--tasks-root" in help_result.stdout
    exports = {}
    scenarios = sorted({task["scenario"] for task in all_tasks})
    for scenario in [None, *scenarios]:
        label = "all" if scenario is None else scenario
        selected = all_tasks if scenario is None else [task for task in all_tasks if task["scenario"] == scenario]
        inputs = [ROOT / "runs" / "track_b"] if scenario is None else [ROOT / "runs" / "track_b" / task["task_id"] for task in selected]
        out_dir = export_root / label
        args = ["export", "--input", *inputs, "--out", out_dir, "--format", "all"]
        if supports_roots:
            roots = sorted({ROOT / "scenarios" / task["scenario"] / "tasks" for task in selected})
            args += ["--tasks-root", *roots]
        completed = ark(args, timeout=180)
        entry = {"exit_code": completed.returncode, "supports_tasks_root": supports_roots}
        manifest = out_dir / "export_manifest.json"
        if manifest.exists():
            entry["counts"] = json.loads(manifest.read_text(encoding="utf-8")).get("counts", {})
        else:
            entry["error"] = (completed.stdout + completed.stderr)[-1000:]
        exports[label] = entry
    return exports


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="runs/track_b_summary.json")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--faulty-repeats", type=int, default=1)
    args = parser.parse_args()
    if args.repeats < 1 or args.faulty_repeats < 1:
        raise ValueError("repeats must be positive")
    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = ROOT / out_path
    index = json.loads((ROOT / "scenarios" / "summary.json").read_text(encoding="utf-8"))
    tasks = []
    for scenario, entry in index["scenarios"].items():
        for relative in entry["tasks"]:
            task_dir = ROOT / "scenarios" / relative
            tasks.append({"scenario": scenario, "task_id": task_dir.name, "task_dir": task_dir})
    records = []
    per_task = []
    cli_errors = []
    timings = {"reset": [], "record": [], "verify": [], "pipeline": []}
    reproducibility = []
    for task in tasks:
        task_dir = task["task_dir"]
        task_id = task["task_id"]
        solutions = task_dir / "solutions"
        policies = [("correct", solutions / "solve_correct.py", args.repeats)]
        policies += [("faulty", path, args.faulty_repeats) for path in sorted(solutions.glob("solve_faulty_*.py"))]
        policies.append(("no_sidecar", solutions / "solve_correct.py", 1))
        task_view = {"task_id": task_id, "scenario": task["scenario"], "correct_verdicts": [], "faulty_results": {}, "correct_workspace_hash_identical": False, "mean_pipeline_ms": None}
        correct_states = []
        task_pipelines = []
        for kind, solution, repeats in policies:
            for repetition in range(1, repeats + 1):
                if kind == "correct":
                    label = f"correct_k{repetition}"
                elif kind == "faulty":
                    label = solution.stem if repetition == 1 else f"{solution.stem}_k{repetition}"
                else:
                    label = "no_sidecar"
                workspace = ROOT / "runs" / "_work" / "track_b_ws" / f"{task_id}_{label}"
                run_dir = ROOT / "runs" / "track_b" / task_id / label
                pipeline_ms = 0.0
                verdict = "ERROR"
                workspace_hash = None
                reset_args = ["reset", "--task", task_dir, "--workspace", workspace]
                completed, elapsed = timed_ark(reset_args)
                timings["reset"].append(elapsed)
                pipeline_ms += elapsed
                if completed.returncode != 0:
                    cli_errors.append({"task": task_id, "label": label, "stage": "reset", "rc": completed.returncode, "detail": (completed.stdout + completed.stderr)[-500:]})
                    records.append({"scenario": task["scenario"], "task_id": task_id, "kind": kind, "label": label, "verdict": verdict})
                    continue
                record_args = ["record", "--task", task_dir, "--workspace", workspace, "--out", run_dir, "--no-reset", "--agent-policy", label, "--", sys.executable, str(solution.resolve())]
                completed, elapsed = timed_ark(record_args, timeout=240)
                timings["record"].append(elapsed)
                pipeline_ms += elapsed
                if completed.returncode != 0:
                    cli_errors.append({"task": task_id, "label": label, "stage": "record", "rc": completed.returncode, "detail": (completed.stdout + completed.stderr)[-500:]})
                    records.append({"scenario": task["scenario"], "task_id": task_id, "kind": kind, "label": label, "verdict": verdict})
                    continue
                verify_args = ["verify", "--task", task_dir, "--workspace", workspace, "--trajectory", run_dir / "trajectory.json", "--out", run_dir / "verification_report.json"]
                if kind == "no_sidecar":
                    verify_args.append("--no-sidecar")
                completed, elapsed = timed_ark(verify_args)
                timings["verify"].append(elapsed)
                pipeline_ms += elapsed
                report_path = run_dir / "verification_report.json"
                if completed.returncode == 3 or not report_path.exists():
                    cli_errors.append({"task": task_id, "label": label, "stage": "verify", "rc": completed.returncode, "detail": (completed.stdout + completed.stderr)[-500:]})
                else:
                    report = json.loads(report_path.read_text(encoding="utf-8"))
                    verdict = report.get("verdict", "ERROR")
                    workspace_hash = report.get("workspace_manifest_sha256")
                    expected_rc = {"PASS": 0, "FAIL": 1, "UNVERIFIED": 2}.get(verdict)
                    if expected_rc is not None and completed.returncode != expected_rc:
                        cli_errors.append({"task": task_id, "label": label, "stage": "verify_rc_mismatch", "rc": completed.returncode, "detail": f"verdict={verdict}"})
                timings["pipeline"].append(pipeline_ms)
                task_pipelines.append(pipeline_ms)
                record = {"scenario": task["scenario"], "task_id": task_id, "kind": kind, "label": label, "verdict": verdict, "workspace_manifest_sha256": workspace_hash, "pipeline_ms": pipeline_ms}
                records.append(record)
                if kind == "correct":
                    task_view["correct_verdicts"].append(verdict)
                    correct_states.append((workspace_hash, verdict))
                elif kind == "faulty":
                    task_view["faulty_results"][label] = verdict
        task_view["correct_workspace_hash_identical"] = bool(correct_states) and len({state[0] for state in correct_states}) == 1
        task_view["mean_pipeline_ms"] = statistics.fmean(task_pipelines) if task_pipelines else None
        identical = bool(correct_states) and len(set(correct_states)) == 1
        reproducibility.append({"task_id": task_id, "states": correct_states, "identical": identical})
        per_task.append(task_view)
    tasks_identical = sum(item["identical"] for item in reproducibility)
    matching_runs = 0
    total_correct = 0
    for item in reproducibility:
        states = item["states"]
        if not states:
            continue
        first = states[0]
        matching_runs += sum(state == first for state in states)
        total_correct += len(states)
    overall = aggregate(records)
    overall.update({
        "cli_errors": {"count": len(cli_errors), "items": cli_errors},
        "reproducibility": {
            "tasks_total": len(tasks),
            "tasks_identical_workspace_hash_and_verdict_across_K": tasks_identical,
            "task_reproducibility_rate": ratio(tasks_identical, len(tasks)),
            "total_correct_runs_matching_first_hash_and_verdict": matching_runs,
            "run_state_match_rate": ratio(matching_runs, total_correct),
        },
        "timing_ms": {
            "reset_mean": statistics.fmean(timings["reset"]) if timings["reset"] else None,
            "reset_p50": statistics.median(timings["reset"]) if timings["reset"] else None,
            "record_mean": statistics.fmean(timings["record"]) if timings["record"] else None,
            "record_p50": statistics.median(timings["record"]) if timings["record"] else None,
            "verify_mean": statistics.fmean(timings["verify"]) if timings["verify"] else None,
            "verify_p50": statistics.median(timings["verify"]) if timings["verify"] else None,
            "pipeline_mean": statistics.fmean(timings["pipeline"]) if timings["pipeline"] else None,
        },
        "cost": {"api_calls": 0, "api_cost_cny": 0.0, "cost_note": "deterministic local reference policies; only local CPU wall time spent"},
    })
    per_scenario = {scenario: aggregate([record for record in records if record["scenario"] == scenario]) for scenario in sorted({task["scenario"] for task in tasks})}
    exports = run_exports(ROOT / "runs" / "track_b_exports", tasks)
    summary = {"per_scenario": per_scenario, "overall": overall, "per_task": per_task, "exports": exports}
    dump_json(out_path, summary)
    print("TRACK_B_SUMMARY " + json.dumps({
        "correct_pass_rate": overall["correct_pass_rate"],
        "faulty_interception_rate": overall["faulty_interception_rate"],
        "no_sidecar_unverified_rate": overall["no_sidecar_unverified_rate"],
        "task_reproducibility_rate": overall["reproducibility"]["task_reproducibility_rate"],
        "unexpected_correct": overall["correct_runs"] - overall["correct_pass"],
        "faulty_undetected": len(overall["faulty_undetected"]),
        "cli_errors": len(cli_errors),
        "out": str(out_path.relative_to(ROOT).as_posix()),
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
