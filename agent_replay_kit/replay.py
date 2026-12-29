"""Sandboxed trajectory replay using the live Recorder as its step engine."""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
from typing import Any, Callable

from .recorder import Recorder
from .transcript import is_dangerous_command, _command_tokens
from .workspace import is_reparse_or_link, reset_workspace, sha256_file


def _jail_path(workspace: str | os.PathLike[str], path: str | os.PathLike[str]) -> Path:
    """Resolve a workspace-local path and reject escapes and reparse-point chains."""
    ws = Path(workspace).resolve()
    raw = str(path).replace("${WORKSPACE}", str(ws))
    candidate = Path(raw)
    if not candidate.is_absolute():
        candidate = ws / candidate
    resolved = candidate.resolve()
    if resolved != ws and ws not in resolved.parents:
        raise ValueError(f"path escapes workspace: {path}")
    current = resolved
    while current == ws or ws in current.parents:
        if current.exists() and is_reparse_or_link(current):
            raise ValueError(f"path contains a link or reparse point: {current}")
        if current == ws:
            break
        current = current.parent
    return resolved


def _logged_content(step: dict) -> str:
    content = (step.get("result") or {}).get("content")
    return content if isinstance(content, str) else ""


def _logged_exit_code(step: dict) -> int | None:
    value = (step.get("feedback") or {}).get("exit_code")
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _feedback_match(logged: dict, replayed: dict, workspace: Path) -> bool:
    expected: list[tuple[str, str]] = []
    artifacts = logged.get("artifacts") or {}
    for entry in artifacts.get("created") or []:
        if isinstance(entry, dict) and entry.get("path") and entry.get("sha256"):
            expected.append((entry["path"], entry["sha256"]))
    for entry in artifacts.get("modified") or []:
        if isinstance(entry, dict) and entry.get("path") and entry.get("after_sha256"):
            expected.append((entry["path"], entry["after_sha256"]))
    if expected:
        for relative, digest in expected:
            try:
                path = _jail_path(workspace, relative)
                if not path.is_file() or sha256_file(path) != digest:
                    return False
            except (OSError, ValueError):
                return False
        return True
    return bool((replayed.get("feedback") or {}).get("ok")) == bool((logged.get("feedback") or {}).get("ok"))


def _prepare_workspace(task_dir: str | None, workspace: str, force_non_ark_dir: bool = False) -> None:
    if task_dir:
        reset_workspace(task_dir, workspace, force_non_ark_dir=force_non_ark_dir)
        return
    path = Path(workspace)
    if path.exists() and any(path.iterdir()) and not (path / ".ark_workspace.json").exists():
        raise ValueError("refusing to clean non-ARK directory")
    path.mkdir(parents=True, exist_ok=True)
    marker = path / ".ark_workspace.json"
    if not marker.exists():
        marker.write_text(json.dumps({"task_id": "replay", "snapshot_sha256": None, "created_by": "agent-replay-kit"}, indent=2) + "\n", encoding="utf-8")


def replay_trajectory(
    traj: dict,
    task_dir: str | None,
    workspace: str,
    out_dir: str,
    max_steps: int | None = None,
    timeout_per_step: float = 20.0,
    force_non_ark_dir: bool = False,
) -> dict:
    """Re-execute safe file/shell tools and simulate all other tool outcomes."""
    _prepare_workspace(task_dir, workspace, force_non_ark_dir=force_non_ark_dir)
    ws = Path(workspace).resolve()
    counters = {
        "re_executed_steps": 0,
        "simulated_steps": 0,
        "skipped_unsafe_steps": 0,
        "orphan_results_skipped": 0,
    }
    seen_ids: set[str] = set()
    logged_steps = traj.get("steps") or []
    if max_steps is not None:
        logged_steps = logged_steps[:max_steps]

    with Recorder(
        ws,
        out_dir,
        task=copy.deepcopy(traj.get("task") or {}),
        agent=copy.deepcopy((traj.get("run") or {}).get("agent") or {}),
        source_kind="replay",
        redact=False,
    ) as recorder:
        for logged in logged_steps:
            feedback = logged.get("feedback") or {}
            if feedback.get("status") == "orphan_result":
                counters["orphan_results_skipped"] += 1
                continue
            original_name = str(logged.get("tool_name") or "unknown")
            name = original_name.lower()
            arguments = copy.deepcopy(logged.get("arguments") or {})
            content = _logged_content(logged)
            logged_exit = _logged_exit_code(logged)
            output: dict

            if name == "read":
                raw_path = arguments.get("filePath", arguments.get("file_path", arguments.get("path", "")))
                def read_file(path_value: Any = raw_path) -> str:
                    return _jail_path(ws, path_value).read_text(encoding="utf-8", errors="replace")
                output = recorder.tool_call(original_name, arguments, func=read_file, timeout=timeout_per_step)
                output["replay"] = {"status": "re_executed", "feedback_match": None}
                counters["re_executed_steps"] += 1
            elif name == "write":
                raw_path = arguments.get("filePath", arguments.get("file_path", arguments.get("path", "")))
                write_content = arguments.get("content", "")
                def write_file(path_value: Any = raw_path, text: Any = write_content) -> str:
                    target = _jail_path(ws, path_value)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_text(str(text), encoding="utf-8")
                    return f"File written: {target.relative_to(ws).as_posix()}"
                output = recorder.tool_call(original_name, arguments, func=write_file, timeout=timeout_per_step)
                output["replay"] = {"status": "re_executed", "feedback_match": None}
                counters["re_executed_steps"] += 1
            elif name == "edit":
                raw_path = arguments.get("filePath", arguments.get("file_path", arguments.get("path", "")))
                old = str(arguments.get("oldString", ""))
                new = str(arguments.get("newString", ""))
                replace_all = bool(arguments.get("replaceAll", False))
                def edit_file(path_value: Any = raw_path) -> str:
                    target = _jail_path(ws, path_value)
                    text = target.read_text(encoding="utf-8")
                    if old not in text:
                        raise ValueError("oldString not found")
                    text = text.replace(old, new) if replace_all else text.replace(old, new, 1)
                    target.write_text(text, encoding="utf-8")
                    return "File edited"
                output = recorder.tool_call(original_name, arguments, func=edit_file, timeout=timeout_per_step)
                output["replay"] = {"status": "re_executed", "feedback_match": None}
                counters["re_executed_steps"] += 1
            elif name == "bash":
                raw_command = arguments.get("command", "")
                command = " ".join(str(part) for part in raw_command) if isinstance(raw_command, list) else str(raw_command)
                unsafe, _reason = is_dangerous_command(command)
                if unsafe:
                    output = recorder.tool_call(
                        original_name,
                        {"command": command},
                        func=lambda text=content, code=logged_exit: {"content": text, "exit_code": code},
                        timeout=timeout_per_step,
                    )
                    output["result"] = copy.deepcopy(logged.get("result") or output["result"])
                    output["feedback"] = copy.deepcopy(logged.get("feedback") or output["feedback"])
                    output["replay"] = {"status": "skipped_unsafe", "feedback_match": None}
                    counters["skipped_unsafe_steps"] += 1
                else:
                    tokens = _command_tokens(command)
                    argv = [token.replace("${WORKSPACE}", str(ws)) for token in tokens]
                    output = recorder.run_shell(argv, timeout=timeout_per_step, tool_name=original_name)
                    output["arguments"] = copy.deepcopy(arguments)
                    output["replay"] = {"status": "re_executed", "feedback_match": None}
                    counters["re_executed_steps"] += 1
            else:
                output = recorder.tool_call(
                    original_name,
                    arguments,
                    func=lambda text=content, code=logged_exit: {"content": text, "exit_code": code},
                    timeout=timeout_per_step,
                )
                output["result"] = copy.deepcopy(logged.get("result") or output["result"])
                output["feedback"] = copy.deepcopy(logged.get("feedback") or output["feedback"])
                output["replay"] = {"status": "simulated_from_log", "feedback_match": None}
                counters["simulated_steps"] += 1

            if output["replay"]["status"] == "re_executed":
                output["replay"]["feedback_match"] = _feedback_match(logged, output, ws)
            index = len(recorder.steps) - 1
            original_id = str(logged.get("tool_call_id") or output["tool_call_id"])
            if original_id in seen_ids:
                original_id = f"{original_id}_r{index}"
            output["tool_call_id"] = original_id
            seen_ids.add(original_id)
            output["step_index"] = index
            output["step_id"] = f"s{index:04d}"

        source = recorder._trajectory["run"]["source"]
        source.update(counters)
        source.update({
            "kind": "replay",
            "replayed_from": traj.get("trajectory_id"),
            "max_steps": max_steps,
        })
        return recorder.finalize()
