"""Live tool/shell recording with deterministic artifact diffs and safe outputs."""

from __future__ import annotations

import json
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from .schema import make_tool_call_id, new_trajectory, write_trajectory
from .transcript import _redact_value, _rebase_string, redact_text, rebase_value
from .workspace import diff_manifests, reset_workspace, sha256_bytes, workspace_manifest


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _content_string(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, default=str)


class Recorder:
    """Collect tool steps and persist a schema-complete trajectory on exit."""

    def __init__(
        self,
        workspace: str | os.PathLike[str],
        out_dir: str | os.PathLike[str],
        task: dict | None = None,
        agent: dict | None = None,
        source_kind: str = "live",
        rebase_prefixes: list[str] | None = None,
        redact: bool = True,
        max_output_chars: int = 32000,
    ):
        self.workspace = Path(workspace)
        self.out_dir = Path(out_dir)
        self.task = dict(task or {})
        self.agent = dict(agent or {})
        self.source_kind = source_kind
        self.rebase_prefixes = rebase_prefixes
        self.redact = redact
        self.max_output_chars = max_output_chars
        self.steps: list[dict] = []
        self._last_manifest: dict = {}
        self._started = 0.0
        self._redactions = 0
        self._path_rebases = 0
        self._finalized = False
        self._trajectory: dict = {}

    def __enter__(self) -> "Recorder":
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self._started = time.monotonic()
        started_at = _utc_now()
        self._last_manifest = workspace_manifest(self.workspace)
        self.steps = []
        self._trajectory = new_trajectory(
            self.task,
            run_info={
                "started_at": started_at,
                "agent": self.agent,
                "source": {"kind": self.source_kind},
            },
        )
        self._finalized = False
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> bool:
        if not self._finalized:
            self.finalize()
        return False

    def tool_call(
        self,
        tool_name: str,
        arguments: dict,
        func: Callable[[], Any] | None = None,
        timeout: float = 120.0,
        tool_call_id: str | None = None,
    ) -> dict:
        """Execute or manually record one tool call and return its complete step."""
        del timeout  # Execution functions (notably run_shell) own their timeout policy.
        if not self._trajectory:
            raise RuntimeError("Recorder must be used as a context manager")
        original_arguments = dict(arguments or {})
        clean_arguments = {
            key: value for key, value in original_arguments.items() if key not in {"_result", "_exit_code"}
        }
        started_at = _utc_now()
        started = time.monotonic()
        error_type = None
        if func is None:
            raw = original_arguments.get("_result", "")
            exit_code = original_arguments.get("_exit_code", 0)
        else:
            try:
                raw = func()
                exit_code = 0
            except Exception as exc:
                raw = f"{type(exc).__name__}: {exc}"
                exit_code = 1
                error_type = type(exc).__name__
        if isinstance(raw, dict):
            content = _content_string(raw.get("content", ""))
            exit_code = raw.get("exit_code", exit_code)
            error_type = raw.get("error_type", error_type)
        elif isinstance(raw, str):
            content = raw
        else:
            content = _content_string(raw)
        duration_ms = max(0.0, (time.monotonic() - started) * 1000.0)

        current_manifest = workspace_manifest(self.workspace)
        artifacts = diff_manifests(self._last_manifest, current_manifest)
        self._last_manifest = current_manifest

        if self.redact:
            clean_arguments, count = _redact_value(clean_arguments)
            self._redactions += count
            content, count = redact_text(content)
            self._redactions += count
        clean_arguments, count = rebase_value(clean_arguments, self.rebase_prefixes)
        self._path_rebases += count
        prefixes = self.rebase_prefixes if self.rebase_prefixes is not None else [str(Path.home())]
        prefixes = [str(prefix) for prefix in prefixes if len(str(prefix)) >= 5]
        content, count = _rebase_string(content, prefixes)
        self._path_rebases += count

        full_bytes = content.encode("utf-8")
        stored = content[: self.max_output_chars]
        ok = (exit_code == 0) if exit_code is not None else error_type is None
        index = len(self.steps)
        step = {
            "step_index": index,
            "step_id": f"s{index:04d}",
            "tool_call_id": tool_call_id or make_tool_call_id(str(self.out_dir.resolve()), index),
            "parent_step_id": None,
            "timestamp_start": started_at,
            "timestamp_end": _utc_now(),
            "duration_ms": duration_ms,
            "tool_name": str(tool_name),
            "arguments": clean_arguments,
            "result": {
                "content": stored,
                "sha256": sha256_bytes(full_bytes),
                "stored_sha256": sha256_bytes(stored.encode("utf-8")),
                "truncated": len(stored) != len(content),
                "original_bytes": len(full_bytes),
            },
            "feedback": {
                "exit_code": exit_code,
                "ok": bool(ok),
                "status": "ok" if ok else "error",
                "error_type": error_type,
            },
            "artifacts": artifacts,
            "replay": {"status": None, "feedback_match": None},
        }
        self.steps.append(step)
        return step

    def run_shell(
        self,
        command: str | list[str],
        timeout: float = 120.0,
        tool_name: str = "bash",
    ) -> dict:
        """Run a subprocess with pipe-safe timeout and process-tree cleanup."""
        def execute() -> dict:
            env = os.environ.copy()
            env.update({
                "GIT_TERMINAL_PROMPT": "0",
                "GCM_INTERACTIVE": "never",
                "PYTHONIOENCODING": "utf-8",
                "ARK_SANDBOX": "1",
            })
            creationflags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
            process = subprocess.Popen(
                command,
                shell=isinstance(command, str),
                cwd=str(self.workspace),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=env,
                creationflags=creationflags,
            )
            timed_out = False
            try:
                output, _ = process.communicate(timeout=timeout)
            except subprocess.TimeoutExpired:
                timed_out = True
                if os.name == "nt":
                    try:
                        subprocess.run(
                            ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                            capture_output=True,
                            timeout=10,
                        )
                    except (OSError, subprocess.TimeoutExpired):
                        process.kill()
                else:
                    process.kill()
                try:
                    output, _ = process.communicate(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    output, _ = process.communicate()
            return {
                "content": output or "",
                "exit_code": -9 if timed_out else process.returncode,
                "error_type": "TimeoutExpired" if timed_out else None,
            }

        return self.tool_call(tool_name, {"command": command}, func=execute, timeout=timeout)

    def finalize(self, outcome: dict | None = None) -> dict:
        """Write trajectory.json and its line-oriented steps mirror."""
        self._trajectory["run"]["ended_at"] = _utc_now()
        self._trajectory["run"]["duration_ms"] = max(0.0, (time.monotonic() - self._started) * 1000.0)
        self._trajectory["run"]["source"]["redactions_applied"] = self._redactions
        self._trajectory["run"]["source"]["path_rebases"] = self._path_rebases
        if outcome:
            self._trajectory["outcome"].update(outcome)
        self._trajectory["steps"] = self.steps
        self.out_dir.mkdir(parents=True, exist_ok=True)
        write_trajectory(self._trajectory, self.out_dir / "trajectory.json")
        with open(self.out_dir / "steps.jsonl", "w", encoding="utf-8", newline="\n") as handle:
            for step in self.steps:
                handle.write(json.dumps(step, ensure_ascii=False, default=str) + "\n")
        self._finalized = True
        return self._trajectory


def record_command(
    task_dir: str | os.PathLike[str] | None,
    workspace: str | os.PathLike[str],
    out_dir: str | os.PathLike[str],
    command: str | list[str],
    agent: dict | None = None,
    timeout: float = 120.0,
    do_reset: bool = True,
    force_non_ark_dir: bool = False,
) -> tuple[dict, int]:
    """Record one command, separating recorder success from command exit status."""
    if do_reset and task_dir is not None:
        reset_workspace(task_dir, workspace, force_non_ark_dir=force_non_ark_dir)
    task_info: dict = {}
    if task_dir is not None:
        task_path = Path(task_dir) / "task.json"
        if task_path.exists():
            loaded = json.loads(task_path.read_text(encoding="utf-8-sig"))
            if isinstance(loaded, dict):
                task_info = {key: value for key, value in loaded.items() if key != "snapshot"}
        manifest_path = Path(task_dir) / "snapshot.manifest.json"
        if manifest_path.exists():
            manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
            task_info["snapshot_sha256"] = manifest_data.get("snapshot_sha256")
    with Recorder(workspace, out_dir, task=task_info, agent=agent) as recorder:
        step = recorder.run_shell(command, timeout=timeout)
        traj = recorder.finalize()
    exit_code = step["feedback"]["exit_code"]
    return traj, int(exit_code) if exit_code is not None else -1
