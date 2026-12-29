#!/usr/bin/env python3
"""One-command reproduction with strict unit-test and benchmark gates."""
from __future__ import annotations

import argparse
import json
import os
import re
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


def dump_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="Limit Track A scan and use one Track B repeat.")
    parser.add_argument("--with-llm", action="store_true", help="Run online local Ollama Track C before export.")
    parser.add_argument("--skip-track-a", action="store_true")
    parser.add_argument("--no-external-gate", action="store_true", help="Skip optional local cad-delivery-gate cross-check (for machines without it).")
    args = parser.parse_args()
    repro_started = time.perf_counter()
    logs = ROOT / "docs" / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    (ROOT / "runs").mkdir(exist_ok=True)
    stages = []

    def run_stage(name, argv, timeout):
        print(f"REPRODUCE_STAGE_START {name}", flush=True)
        started = time.perf_counter()
        try:
            completed = subprocess.run([sys.executable, *map(str, argv)], cwd=ROOT, env=environment(), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
            output = (completed.stdout or "") + (completed.stderr or "")
            returncode = completed.returncode
        except subprocess.TimeoutExpired as exc:
            output = (exc.stdout or "") + (exc.stderr or "") + f"\nTIMEOUT after {timeout}s"
            returncode = 124
        duration = time.perf_counter() - started
        (logs / f"reproduce_{name}.log").write_text(output, encoding="utf-8")
        tail = output.splitlines()[-15:]
        print(f"REPRODUCE_STAGE_END {name} rc={returncode} wall_sec={duration:.3f}")
        if tail:
            print("\n".join(tail))
        stages.append({"name": name, "exit_code": returncode, "wall_sec": duration, "log": f"docs/logs/reproduce_{name}.log"})
        return returncode, output

    def finish(status, failed_stage=None):
        summary = {"status": status, "failed_stage": failed_stage, "stages": stages, "wall_time_sec": time.perf_counter() - repro_started}
        track_b_path = ROOT / "runs" / "track_b_summary.json"
        if track_b_path.exists():
            overall = json.loads(track_b_path.read_text(encoding="utf-8")).get("overall", {})
            summary["track_b_metrics"] = {
                "correct_pass_rate": overall.get("correct_pass_rate"),
                "faulty_interception_rate": overall.get("faulty_interception_rate"),
                "no_sidecar_unverified_rate": overall.get("no_sidecar_unverified_rate"),
                "cli_errors": overall.get("cli_errors", {}).get("count"),
            }
        dump_json(ROOT / "runs" / "reproduce_summary.json", summary)
        print(f"REPRODUCE_STATUS={status}")
        return 0 if status == "PASS" else 1

    started = time.perf_counter()
    rc, output = run_stage("pytest", ["-m", "pytest", "-q"], 900)
    passed_match = re.search(r"(\d+) passed", output)
    failed_match = re.search(r"(\d+) failed", output)
    dump_json(ROOT / "runs" / "pytest_summary.json", {
        "passed": int(passed_match.group(1)) if passed_match else 0,
        "failed": int(failed_match.group(1)) if failed_match else 0,
        "exit_code": rc,
        "wall_sec": time.perf_counter() - started,
    })
    if rc != 0:
        return finish("FAIL", "pytest")
    rc, _ = run_stage("build_scenarios", ["scripts/build_scenarios.py"], 900)
    if rc != 0:
        return finish("FAIL", "build_scenarios")
    corpus_dir = Path.home() / ".claude" / "transcripts"
    corpus_available = corpus_dir.is_dir() and any(corpus_dir.glob("*.jsonl"))
    if args.skip_track_a or not corpus_available:
        reason = "skipped_by_flag" if args.skip_track_a else "no_local_transcript_corpus"
        print(f"TRACK_A_SKIPPED reason={reason} (private ~/.claude/transcripts is optional and never shipped)")
        stages.append({"name": "track_a", "exit_code": 0, "wall_sec": 0.0, "status": "SKIPPED", "reason": reason})
    else:
        track_a_args = ["scripts/run_track_a.py"] + (["--quick"] if args.quick else [])
        rc, _ = run_stage("track_a", track_a_args, 1500)
        if rc != 0:
            return finish("FAIL", "track_a")
    track_b_args = ["scripts/run_track_b.py"] + (["--repeats", "1"] if args.quick else [])
    rc, _ = run_stage("track_b", track_b_args, 1800)
    if rc != 0:
        return finish("FAIL", "track_b")
    if args.with_llm:
        rc, _ = run_stage("track_c", ["scripts/run_track_c.py"], 2400)
        if rc != 0:
            return finish("FAIL", "track_c")
        rc, _ = run_stage("track_c_summary", ["tools/summarize_track_c.py"], 300)
        if rc != 0:
            return finish("FAIL", "track_c_summary")
    cross_args = ["scripts/crosscheck_external.py"] + (["--no-external-gate"] if args.no_external_gate else [])
    rc, _ = run_stage("crosscheck", cross_args, 900)
    if rc != 0:
        return finish("FAIL", "crosscheck")
    rc, _ = run_stage("export_all", ["tools/export_all.py"], 600)
    if rc != 0:
        return finish("FAIL", "export_all")
    rc, _ = run_stage("figures", ["scripts/make_figures.py", "--pytest-json", ROOT / "runs" / "pytest_summary.json"], 600)
    if rc != 0:
        return finish("FAIL", "figures")
    track_b = json.loads((ROOT / "runs" / "track_b_summary.json").read_text(encoding="utf-8"))
    overall = track_b.get("overall", {})
    metrics_pass = (
        overall.get("correct_pass_rate") == 1.0
        and overall.get("faulty_interception_rate") == 1.0
        and overall.get("no_sidecar_unverified_rate") == 1.0
        and overall.get("cli_errors", {}).get("count", 0) == 0
    )
    return finish("PASS" if metrics_pass else "WARN_METRICS", None if metrics_pass else "track_b_metrics")


if __name__ == "__main__":
    raise SystemExit(main())
