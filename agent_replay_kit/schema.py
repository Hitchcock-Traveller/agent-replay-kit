"""Trajectory construction, validation, and portable JSON I/O."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "ark.schema/v1"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)


def make_tool_call_id(seed_text: str, index: int) -> str:
    """Return a stable, compact identifier for an unlabelled tool invocation."""
    digest = hashlib.sha256(f"{seed_text}:{index}".encode("utf-8")).hexdigest()
    return "call_" + digest[:20]


def new_trajectory(
    task_info: dict,
    run_info: dict | None = None,
    provenance: dict | None = None,
) -> dict:
    """Create a complete ark.schema/v1 trajectory with conservative defaults."""
    task_info = dict(task_info or {})
    run_info = dict(run_info or {})
    task = {
        "task_id": "adhoc",
        "title": "",
        "scenario": "general",
        "instruction": "",
        "language": "en",
        "tags": [],
        "snapshot_sha256": None,
    }
    task.update(task_info)

    agent = {"framework": "ark-recorder", "model": None, "policy": None}
    agent.update(run_info.get("agent") or {})
    environment = {
        "os": platform.system(),
        "python_version": platform.python_version(),
        "machine": platform.machine(),
    }
    environment.update(run_info.get("environment") or {})
    source = {
        "kind": "live",
        "source_file_sha256": None,
        "redactions_applied": 0,
        "path_rebases": 0,
        "re_executed_steps": 0,
        "simulated_steps": 0,
        "skipped_unsafe_steps": 0,
    }
    source.update(run_info.get("source") or {})
    run = {
        "run_id": uuid.uuid4().hex,
        "started_at": _utc_now(),
        "ended_at": None,
        "duration_ms": 0.0,
        "agent": agent,
        "environment": environment,
        "source": source,
    }
    for key, value in run_info.items():
        if key not in {"agent", "environment", "source"}:
            run[key] = value

    seed = _canonical({"task": task, "run_seed": run_info})
    trajectory_id = hashlib.sha256(seed.encode("utf-8")).hexdigest()[:24]
    prov = {
        "license": "CC-BY-4.0",
        "collector": "agent-replay-kit",
        "deidentified": True,
        "synthetic_cot": False,
    }
    prov.update(provenance or {})
    return {
        "schema_version": SCHEMA_VERSION,
        "trajectory_id": trajectory_id,
        "task": task,
        "run": run,
        "steps": [],
        "outcome": {
            "verdict": "UNVERIFIED",
            "exit_code": 2,
            "checks_passed": 0,
            "checks_total": 0,
            "self_report_consistent": None,
            "verified_at": None,
        },
        "provenance": prov,
    }


def validate_trajectory(traj: dict) -> list[str]:
    """Return human-readable structural errors; an empty list means valid."""
    errors: list[str] = []
    if not isinstance(traj, dict):
        return ["trajectory must be an object"]
    for key in ("schema_version", "trajectory_id", "task", "run", "steps", "outcome", "provenance"):
        if key not in traj:
            errors.append(f"missing required key: {key}")
    if errors:
        return errors
    if traj["schema_version"] != SCHEMA_VERSION:
        errors.append(f"schema_version must be {SCHEMA_VERSION}")
    if not isinstance(traj["trajectory_id"], str) or not traj["trajectory_id"]:
        errors.append("trajectory_id must be a non-empty string")
    if not isinstance(traj["task"], dict):
        errors.append("task must be an object")
    if not isinstance(traj["run"], dict):
        errors.append("run must be an object")
    if not isinstance(traj["provenance"], dict):
        errors.append("provenance must be an object")
    if not isinstance(traj["steps"], list):
        errors.append("steps must be an array")
        return errors

    outcome = traj["outcome"]
    if not isinstance(outcome, dict):
        errors.append("outcome must be an object")
    else:
        verdict = outcome.get("verdict")
        if verdict not in {"PASS", "FAIL", "UNVERIFIED"}:
            errors.append("outcome.verdict must be PASS, FAIL, or UNVERIFIED")
        expected_exit = {"PASS": 0, "FAIL": 1, "UNVERIFIED": 2}.get(verdict)
        if expected_exit is not None and outcome.get("exit_code") != expected_exit:
            errors.append(f"outcome.exit_code must be {expected_exit} for {verdict}")
        for key in ("checks_passed", "checks_total"):
            if not isinstance(outcome.get(key), int) or isinstance(outcome.get(key), bool):
                errors.append(f"outcome.{key} must be an integer")

    seen_ids: set[str] = set()
    for index, step in enumerate(traj["steps"]):
        prefix = f"steps[{index}]"
        if not isinstance(step, dict):
            errors.append(f"{prefix} must be an object")
            continue
        if not isinstance(step.get("step_index"), int) or isinstance(step.get("step_index"), bool):
            errors.append(f"{prefix}.step_index must be an integer")
        if not isinstance(step.get("tool_name"), str) or not step.get("tool_name"):
            errors.append(f"{prefix}.tool_name must be a non-empty string")
        call_id = step.get("tool_call_id")
        if not isinstance(call_id, str) or not call_id:
            errors.append(f"{prefix}.tool_call_id must be a non-empty string")
        if not isinstance(step.get("arguments"), dict):
            errors.append(f"{prefix}.arguments must be an object")
        result = step.get("result")
        if not isinstance(result, dict):
            errors.append(f"{prefix}.result must be an object")
        else:
            if result.get("content") is not None and not isinstance(result.get("content"), str):
                errors.append(f"{prefix}.result.content must be a string or null")
            if not isinstance(result.get("sha256"), str):
                errors.append(f"{prefix}.result.sha256 must be a string")
            if not isinstance(result.get("truncated"), bool):
                errors.append(f"{prefix}.result.truncated must be a boolean")
            if not isinstance(result.get("original_bytes"), int) or isinstance(result.get("original_bytes"), bool):
                errors.append(f"{prefix}.result.original_bytes must be an integer")
        feedback = step.get("feedback")
        status = None
        if not isinstance(feedback, dict):
            errors.append(f"{prefix}.feedback must be an object")
        else:
            if not isinstance(feedback.get("ok"), bool):
                errors.append(f"{prefix}.feedback.ok must be a boolean")
            status = feedback.get("status")
            if status not in {"ok", "error", "interrupted", "orphan_result"}:
                errors.append(f"{prefix}.feedback.status is invalid")
        if isinstance(call_id, str) and call_id and status != "orphan_result":
            if call_id in seen_ids:
                errors.append(f"{prefix}.tool_call_id is duplicated: {call_id}")
            seen_ids.add(call_id)
        artifacts = step.get("artifacts")
        if not isinstance(artifacts, dict):
            errors.append(f"{prefix}.artifacts must be an object")
        else:
            for key in ("created", "modified", "deleted"):
                if not isinstance(artifacts.get(key), list):
                    errors.append(f"{prefix}.artifacts.{key} must be an array")
        replay = step.get("replay")
        if not isinstance(replay, dict) or "status" not in replay:
            errors.append(f"{prefix}.replay must be an object containing status")
    return errors


def read_trajectory(path: str | os.PathLike[str]) -> dict:
    """Read canonical trajectory JSON, or wrap a line-oriented step file."""
    source = Path(path)
    text = source.read_text(encoding="utf-8-sig")
    if source.suffix.lower() == ".jsonl":
        steps = [json.loads(line) for line in text.splitlines() if line.strip()]
        traj = new_trajectory({})
        traj["steps"] = steps
        return traj
    value = json.loads(text)
    if not isinstance(value, dict):
        raise ValueError("trajectory JSON must contain one object")
    return value


def write_trajectory(traj: dict, path: str | os.PathLike[str]) -> None:
    """Write exactly one UTF-8 JSON object, creating parent directories."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(traj, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
