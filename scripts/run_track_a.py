#!/usr/bin/env python3
"""Track A: scan real transcripts and replay a deterministic safe subset."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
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


def ark(*args, timeout=600):
    return subprocess.run([sys.executable, "-m", "agent_replay_kit", *map(str, args)], cwd=ROOT, env=environment(), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)


def dump_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def create_sandbox_task(task_dir):
    snapshot = task_dir / "snapshot"
    snapshot.mkdir(parents=True, exist_ok=True)
    payload = b"sandbox scratch workspace\n"
    (snapshot / "README.txt").write_bytes(payload)
    files = {"README.txt": {"sha256": hashlib.sha256(payload).hexdigest(), "size": len(payload)}}
    canonical = json.dumps(files, sort_keys=True, separators=(",", ":")).encode("utf-8")
    manifest = {"files": files, "snapshot_sha256": hashlib.sha256(canonical).hexdigest()}
    dump_json(task_dir / "snapshot.manifest.json", manifest)
    dump_json(task_dir / "task.json", {
        "task_id": "s1_replay_sandbox",
        "scenario": "s1_transcript_repair",
        "instruction": "Sandbox replay into a scratch workspace.",
        "snapshot_sha256": manifest["snapshot_sha256"],
    })


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="runs/track_a_summary.json")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--transcripts-dir", default=str(Path.home() / ".claude" / "transcripts"))
    parser.add_argument("--replay-samples", type=int, default=40)
    args = parser.parse_args()
    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = ROOT / out_path
    scan_path = ROOT / "runs" / "track_a_corpus_scan.json"
    scan_args = ["ingest-scan", "--dir", args.transcripts_dir, "--out", scan_path]
    if args.quick:
        scan_args += ["--limit", "3000"]
    started = time.perf_counter()
    completed = ark(*scan_args, timeout=900)
    scan_wall = time.perf_counter() - started
    if completed.returncode != 0:
        raise RuntimeError(f"ingest-scan rc={completed.returncode}: {completed.stdout}\n{completed.stderr}")
    scan = json.loads(scan_path.read_text(encoding="utf-8"))
    candidates = sorted(scan.get("sample_candidates", []), key=lambda item: item.get("path", ""))
    requested = min(len(candidates), max(0, args.replay_samples))
    selected = random.Random(42).sample(candidates, requested) if requested else []
    public_scan = {key: value for key, value in scan.items() if key != "sample_candidates"}
    public_scan["sample_candidates_count"] = len(candidates)
    sandbox_task = ROOT / "runs" / "_work" / "replay_empty_task"
    create_sandbox_task(sandbox_task)
    replay_root = ROOT / "runs" / "track_a_replay"
    replay_root.mkdir(parents=True, exist_ok=True)
    totals = {
        "steps_total": 0,
        "re_executed_steps": 0,
        "simulated_steps": 0,
        "skipped_unsafe_steps": 0,
        "orphan_results_skipped": 0,
        "re_executed_feedback_match_true": 0,
        "re_executed_feedback_match_false": 0,
    }
    errors = []
    completed_count = 0
    replay_started = time.perf_counter()
    for index, candidate in enumerate(selected):
        source = candidate.get("path")
        if not source:
            continue
        import_dir = replay_root / f"import_{index}"
        replay_dir = replay_root / f"replay_{index}"
        workspace = ROOT / "runs" / "_work" / f"replay_ws_{index}"
        try:
            record = ark("record", "--from-transcript", source, "--out", import_dir, "--task-id", f"s1_replay_{index}", "--rebase-prefix", str(Path.home()), timeout=120)
            if record.returncode != 0:
                raise RuntimeError(f"record rc={record.returncode}: {(record.stdout + record.stderr)[-800:]}")
            imported = import_dir / "trajectory.json"
            replay = ark("replay", "--trajectory", imported, "--task", sandbox_task, "--workspace", workspace, "--out", replay_dir, "--max-steps", 80, "--timeout-per-step", 10, timeout=240)
            if replay.returncode != 0:
                raise RuntimeError(f"replay rc={replay.returncode}: {(replay.stdout + replay.stderr)[-800:]}")
            trajectory = json.loads((replay_dir / "trajectory.json").read_text(encoding="utf-8"))
            source_stats = trajectory.get("run", {}).get("source", {})
            steps = trajectory.get("steps", [])
            totals["steps_total"] += len(steps)
            status_counts = {"re_executed": 0, "simulated_from_log": 0, "skipped_unsafe": 0}
            for step in steps:
                replay_info = step.get("replay") or {}
                status = replay_info.get("status")
                if status in status_counts:
                    status_counts[status] += 1
                if status == "re_executed" and replay_info.get("feedback_match") is True:
                    totals["re_executed_feedback_match_true"] += 1
                elif status == "re_executed" and replay_info.get("feedback_match") is False:
                    totals["re_executed_feedback_match_false"] += 1
            totals["re_executed_steps"] += int(source_stats.get("re_executed_steps", status_counts["re_executed"]))
            totals["simulated_steps"] += int(source_stats.get("simulated_steps", status_counts["simulated_from_log"]))
            totals["skipped_unsafe_steps"] += int(source_stats.get("skipped_unsafe_steps", status_counts["skipped_unsafe"]))
            totals["orphan_results_skipped"] += int(source_stats.get("orphan_results_skipped", trajectory.get("orphan_results_skipped", 0)))
            completed_count += 1
        except (subprocess.TimeoutExpired, RuntimeError, OSError, json.JSONDecodeError) as exc:
            errors.append({"sample_index": index, "source_file_sha256": candidate.get("file_sha256"), "error": str(exc)[-1000:]})
    replay_wall = time.perf_counter() - replay_started
    matches = totals["re_executed_feedback_match_true"] + totals["re_executed_feedback_match_false"]
    attempted = totals["re_executed_steps"] + totals["simulated_steps"] + totals["skipped_unsafe_steps"]
    subset = {
        "samples_requested": requested,
        "samples_completed": completed_count,
        "samples_failed": requested - completed_count,
        "max_steps_per_sample": 80,
        **totals,
        "feedback_match_rate": totals["re_executed_feedback_match_true"] / matches if matches else None,
        "re_executed_share_of_attempted": totals["re_executed_steps"] / attempted if attempted else None,
        "wall_time_sec": replay_wall,
        "replay_errors": errors[:10],
    }
    summary = {"corpus_scan": public_scan, "scan_cli_wall_sec": scan_wall, "replay_subset": subset}
    dump_json(out_path, summary)
    print("TRACK_A_SUMMARY " + json.dumps({
        "files_scanned": public_scan.get("files_scanned"),
        "samples_completed": completed_count,
        "samples_failed": requested - completed_count,
        "re_executed_steps": totals["re_executed_steps"],
        "feedback_match_rate": subset["feedback_match_rate"],
        "out": str(out_path.relative_to(ROOT).as_posix()),
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
