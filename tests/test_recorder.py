import json
import sys
from pathlib import Path

from agent_replay_kit.recorder import Recorder, record_command
from agent_replay_kit.schema import read_trajectory, validate_trajectory
from agent_replay_kit.workspace import snapshot_workspace


def test_manual_tool_call_strips_control_arguments(tmp_path):
    with Recorder(tmp_path / "ws", tmp_path / "out") as rec:
        step = rec.tool_call("manual", {"value": 1, "_result": "done", "_exit_code": 0})
    assert step["arguments"] == {"value": 1}
    assert step["result"]["content"] == "done"
    assert step["feedback"]["ok"] is True


def test_run_shell_captures_output_and_exit_code(tmp_path):
    with Recorder(tmp_path / "ws", tmp_path / "out") as rec:
        step = rec.run_shell([sys.executable, "-c", "print('hello')"])
    assert step["feedback"]["exit_code"] == 0
    assert "hello" in step["result"]["content"]
    assert step["feedback"]["status"] == "ok"


def test_run_shell_nonzero_is_recorded(tmp_path):
    with Recorder(tmp_path / "ws", tmp_path / "out") as rec:
        step = rec.run_shell([sys.executable, "-c", "import sys; sys.exit(7)"])
    assert step["feedback"]["exit_code"] == 7
    assert step["feedback"]["status"] == "error"


def test_tool_call_captures_real_artifact_diff(tmp_path):
    workspace = tmp_path / "ws"
    def make_file():
        (workspace / "created.txt").write_text("content", encoding="utf-8")
        return "made"
    with Recorder(workspace, tmp_path / "out") as rec:
        step = rec.tool_call("write", {"path": "created.txt"}, func=make_file)
    assert step["artifacts"]["created"][0]["path"] == "created.txt"
    assert len(step["artifacts"]["created"][0]["sha256"]) == 64


def test_tool_call_exception_becomes_error_step(tmp_path):
    def fail():
        raise RuntimeError("boom")
    with Recorder(tmp_path / "ws", tmp_path / "out") as rec:
        step = rec.tool_call("custom", {}, func=fail)
    assert step["feedback"]["ok"] is False
    assert step["feedback"]["error_type"] == "RuntimeError"
    assert "boom" in step["result"]["content"]


def test_recorder_redacts_and_truncates(tmp_path):
    secret = "sk-testCANARY0000000000000000"
    with Recorder(tmp_path / "ws", tmp_path / "out", max_output_chars=10) as rec:
        step = rec.tool_call("custom", {"token": secret}, func=lambda: secret + "abcdef")
        traj = rec.finalize()
    assert secret not in json.dumps(traj)
    assert step["result"]["truncated"] is True
    assert len(step["result"]["content"]) == 10
    assert traj["run"]["source"]["redactions_applied"] >= 2


def test_finalize_writes_json_and_jsonl(tmp_path):
    with Recorder(tmp_path / "ws", tmp_path / "out", task={"task_id": "written"}) as rec:
        rec.tool_call("manual", {"_result": "ok"})
        traj = rec.finalize()
    assert (tmp_path / "out" / "trajectory.json").is_file()
    assert len((tmp_path / "out" / "steps.jsonl").read_text().splitlines()) == 1
    assert read_trajectory(tmp_path / "out" / "trajectory.json") == traj
    assert validate_trajectory(traj) == []
    assert traj["run"]["ended_at"] is not None


def test_record_command_resets_snapshot_and_returns_command_exit(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "task.json").write_text("not task metadata")
    task = tmp_path / "task"
    snapshot_workspace(source, task)
    (task / "task.json").write_text(json.dumps({"task_id": "recorded"}), encoding="utf-8")
    workspace = tmp_path / "ws"
    traj, code = record_command(
        task,
        workspace,
        tmp_path / "run",
        [sys.executable, "-c", "import sys; sys.exit(5)"],
        timeout=30,
    )
    assert code == 5
    assert traj["task"]["task_id"] == "recorded"
    assert traj["task"]["snapshot_sha256"]
    assert (workspace / ".ark_workspace.json").exists()
