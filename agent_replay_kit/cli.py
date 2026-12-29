"""Strict command-line interface for recording, replay, verification, and export."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from .recorder import record_command
from .replay import replay_trajectory
from .schema import read_trajectory, write_trajectory
from .transcript import normalize_transcript_file, scan_corpus
from .workspace import reset_workspace, snapshot_workspace


class CliUsageError(Exception):
    """An argument/usage failure; CLI reserves exit code 3 for this class."""


class StrictParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        raise CliUsageError(message)


def _print(value: object) -> None:
    print(json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str))


def _write_steps(steps: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        for step in steps:
            handle.write(json.dumps(step, ensure_ascii=False, default=str) + "\n")


def build_parser() -> StrictParser:
    parser = StrictParser(prog="agent-replay-kit", description="Record, normalize, replay, and verify agent trajectories.")
    subparsers = parser.add_subparsers(dest="command", required=True, parser_class=StrictParser)

    reset = subparsers.add_parser("reset", help="Restore a task snapshot into a workspace.")
    reset.add_argument("--task", required=True)
    reset.add_argument("--workspace", required=True)
    reset.add_argument("--force-non-ark-dir", action="store_true")

    record = subparsers.add_parser("record", help="Record a command or import a transcript.")
    record.add_argument("--task")
    record.add_argument("--workspace", default=".")
    record.add_argument("--out", required=True)
    record.add_argument("--from-transcript")
    record.add_argument("--rebase-prefix", action="append", default=[])
    record.add_argument("--task-id")
    record.add_argument("--agent-model")
    record.add_argument("--agent-policy")
    record.add_argument("--agent-framework")
    record.add_argument("--timeout", type=float, default=120.0)
    record.add_argument("--no-reset", action="store_true")
    record.add_argument("--force-non-ark-dir", action="store_true")
    record.add_argument("--cmd")
    record.add_argument("argv", nargs=argparse.REMAINDER, default=[])

    replay = subparsers.add_parser("replay", help="Replay a logged trajectory in a sandbox.")
    replay.add_argument("--trajectory", required=True)
    replay.add_argument("--task")
    replay.add_argument("--workspace", required=True)
    replay.add_argument("--out", required=True)
    replay.add_argument("--max-steps", type=int)
    replay.add_argument("--timeout-per-step", type=float, default=20.0)
    replay.add_argument("--force-non-ark-dir", action="store_true")

    verify = subparsers.add_parser("verify", help="Verify workspace artifacts against expectations.")
    verify.add_argument("--task", required=True)
    verify.add_argument("--workspace", required=True)
    verify.add_argument("--expect")
    verify.add_argument("--no-sidecar", action="store_true")
    verify.add_argument("--trajectory")
    verify.add_argument("--out")
    verify.add_argument("--timeout", type=float, default=120.0)

    export = subparsers.add_parser("export", help="Export trajectories as SFT, DPO, or benchmark data.")
    export.add_argument("--input", nargs="+", required=True)
    export.add_argument("--out", required=True)
    export.add_argument("--format", choices=("all", "sft", "dpo", "benchmark"), default="all")
    export.add_argument("--include-unverified", action="store_true")
    export.add_argument("--tasks-root", nargs="+", default=[])
    export.add_argument("--source-group", choices=("llm_rollout", "reference"), default=None)
    export.add_argument("--dedupe-policies", action="store_true")

    snapshot = subparsers.add_parser("snapshot", help="Create a deterministic task snapshot.")
    snapshot.add_argument("--workspace", required=True)
    snapshot.add_argument("--out", required=True)

    ingest = subparsers.add_parser("ingest-scan", help="Stream aggregate transcript-corpus statistics.")
    ingest.add_argument("--dir", required=True)
    ingest.add_argument("--out", required=True)
    ingest.add_argument("--limit", type=int)
    return parser


def _record(args: argparse.Namespace) -> int:
    prefixes = [
        part.strip()
        for value in args.rebase_prefix
        for part in value.split(",")
        if part.strip()
    ]
    if args.from_transcript:
        task_info: dict = {}
        if args.task:
            task_path = Path(args.task) / "task.json"
            if task_path.exists():
                loaded = json.loads(task_path.read_text(encoding="utf-8-sig"))
                if isinstance(loaded, dict):
                    task_info = loaded
            manifest_path = Path(args.task) / "snapshot.manifest.json"
            if manifest_path.exists():
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                task_info["snapshot_sha256"] = manifest.get("snapshot_sha256")
        if args.task_id:
            task_info["task_id"] = args.task_id
        elif not task_info.get("task_id"):
            task_info["task_id"] = Path(args.from_transcript).stem
        traj = normalize_transcript_file(
            args.from_transcript,
            rebase_prefixes=prefixes or None,
            task_info=task_info,
        )
        if args.agent_framework:
            traj["run"]["agent"]["framework"] = args.agent_framework
        out = Path(args.out)
        write_trajectory(traj, out / "trajectory.json")
        _write_steps(traj["steps"], out / "steps.jsonl")
        source = traj["run"]["source"]
        _print({
            "out": args.out,
            "trajectory_id": traj["trajectory_id"],
            "steps": len(traj["steps"]),
            "unpaired_tool_calls": source.get("unpaired_tool_calls", 0),
            "orphan_results": source.get("orphan_results", 0),
            "redactions_applied": source.get("redactions_applied", 0),
            "path_rebases": source.get("path_rebases", 0),
        })
        return 0

    positional = list(args.argv or [])
    if positional and positional[0] == "--":
        positional = positional[1:]
    command: str | list[str] | None = args.cmd if args.cmd is not None else (positional or None)
    if command is None:
        raise CliUsageError("record requires --cmd, positional command after --, or --from-transcript")
    agent = {
        "framework": args.agent_framework or "ark-recorder",
        "model": args.agent_model,
        "policy": args.agent_policy,
    }
    traj, command_exit = record_command(
        args.task,
        args.workspace,
        args.out,
        command,
        agent=agent,
        timeout=args.timeout,
        do_reset=not args.no_reset and bool(args.task),
        force_non_ark_dir=args.force_non_ark_dir,
    )
    _print({
        "out": args.out,
        "trajectory_id": traj["trajectory_id"],
        "steps": len(traj["steps"]),
        "command_exit_code": command_exit,
    })
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    try:
        args = build_parser().parse_args(argv)
        if args.command == "reset":
            _print(reset_workspace(args.task, args.workspace, force_non_ark_dir=args.force_non_ark_dir))
            return 0
        if args.command == "record":
            return _record(args)
        if args.command == "replay":
            logged = read_trajectory(args.trajectory)
            traj = replay_trajectory(
                logged,
                args.task,
                args.workspace,
                args.out,
                max_steps=args.max_steps,
                timeout_per_step=args.timeout_per_step,
                force_non_ark_dir=args.force_non_ark_dir,
            )
            source = traj["run"]["source"]
            _print({
                "out": args.out,
                "steps": len(traj["steps"]),
                "re_executed_steps": source.get("re_executed_steps", 0),
                "simulated_steps": source.get("simulated_steps", 0),
                "skipped_unsafe_steps": source.get("skipped_unsafe_steps", 0),
            })
            return 0
        if args.command == "verify":
            from .verify import verify_workspace

            expect_arg = "NONE" if args.no_sidecar else args.expect
            report, code = verify_workspace(
                task_dir=args.task,
                workspace=args.workspace,
                expect_path=expect_arg,
                trajectory_path=args.trajectory,
                out_report=args.out,
                cmd_timeout_default=args.timeout,
            )
            _print({
                "verdict": report["verdict"],
                "exit_code": code,
                "checks_passed": report["checks_passed"],
                "checks_total": report["checks_total"],
                "report": args.out or "",
            })
            return int(code)
        if args.command == "export":
            from .exporter import export_runs

            formats = ("sft", "dpo", "benchmark") if args.format == "all" else (args.format,)
            summary = export_runs(
                inputs=args.input,
                out_dir=args.out,
                formats=formats,
                include_unverified=args.include_unverified,
                tasks_roots=args.tasks_root,
                source_group=args.source_group,
                dedupe_policies=args.dedupe_policies,
            )
            _print(summary)
            return 0
        if args.command == "snapshot":
            _print(snapshot_workspace(args.workspace, args.out))
            return 0
        if args.command == "ingest-scan":
            result = scan_corpus(args.dir, limit=args.limit)
            report = Path(args.out)
            report.parent.mkdir(parents=True, exist_ok=True)
            report.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            summary = {key: value for key, value in result.items() if key != "sample_candidates"}
            _print(summary)
            return 0
        raise CliUsageError(f"unknown command: {args.command}")
    except CliUsageError as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 3
    except Exception as exc:
        print(json.dumps({"error": str(exc), "error_type": type(exc).__name__}, ensure_ascii=False), file=sys.stderr)
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
