import copy

from agent_replay_kit.replay import _jail_path, replay_trajectory
from agent_replay_kit.schema import new_trajectory, validate_trajectory
from agent_replay_kit.workspace import sha256_bytes

import pytest


def _step(index, name, arguments, content="", exit_code=0, status="ok", call_id=None):
    return {
        "step_index": index,
        "step_id": f"s{index:04d}",
        "tool_call_id": call_id or f"logged-{index}",
        "parent_step_id": None,
        "timestamp_start": None,
        "timestamp_end": None,
        "duration_ms": 0.0,
        "tool_name": name,
        "arguments": arguments,
        "result": {
            "content": content,
            "sha256": sha256_bytes(content.encode()),
            "stored_sha256": sha256_bytes(content.encode()),
            "truncated": False,
            "original_bytes": len(content.encode()),
        },
        "feedback": {"exit_code": exit_code, "ok": exit_code == 0, "status": status, "error_type": None},
        "artifacts": {"created": [], "modified": [], "deleted": []},
        "replay": {"status": None, "feedback_match": None},
    }


def _trajectory(steps):
    traj = new_trajectory({"task_id": "replay-test"})
    traj["steps"] = steps
    return traj


def test_replay_reexecutes_write_read_edit(tmp_path):
    logged = _trajectory([
        _step(0, "write", {"filePath": "${WORKSPACE}/a.txt", "content": "one"}),
        _step(1, "read", {"filePath": "${WORKSPACE}/a.txt"}, "one"),
        _step(2, "edit", {"filePath": "${WORKSPACE}/a.txt", "oldString": "one", "newString": "two"}),
    ])
    workspace = tmp_path / "ws"
    result = replay_trajectory(logged, None, str(workspace), str(tmp_path / "out"))
    assert (workspace / "a.txt").read_text() == "two"
    assert result["run"]["source"]["re_executed_steps"] == 3
    assert [step["replay"]["status"] for step in result["steps"]] == ["re_executed"] * 3
    assert [step["tool_call_id"] for step in result["steps"]] == ["logged-0", "logged-1", "logged-2"]
    assert validate_trajectory(result) == []


def test_replay_skips_unsafe_and_preserves_logged_result(tmp_path):
    unsafe = _step(0, "bash", {"command": "rm -rf /"}, "historical", 1, "error")
    logged = _trajectory([unsafe])
    result = replay_trajectory(logged, None, str(tmp_path / "ws"), str(tmp_path / "out"))
    step = result["steps"][0]
    assert step["replay"] == {"status": "skipped_unsafe", "feedback_match": None}
    assert step["result"] == unsafe["result"]
    assert step["feedback"] == unsafe["feedback"]
    assert result["run"]["source"]["skipped_unsafe_steps"] == 1


def test_replay_simulates_unknown_tool(tmp_path):
    logged_step = _step(0, "custom_api", {"x": 1}, "answer")
    result = replay_trajectory(_trajectory([logged_step]), None, str(tmp_path / "ws"), str(tmp_path / "out"))
    assert result["steps"][0]["result"] == logged_step["result"]
    assert result["steps"][0]["replay"]["status"] == "simulated_from_log"
    assert result["run"]["source"]["simulated_steps"] == 1


def test_replay_drops_orphan_results(tmp_path):
    orphan = _step(0, "read", {}, "orphan", 0, "orphan_result")
    normal = _step(1, "write", {"path": "x", "content": "x"})
    result = replay_trajectory(_trajectory([orphan, normal]), None, str(tmp_path / "ws"), str(tmp_path / "out"))
    assert len(result["steps"]) == 1
    assert result["steps"][0]["step_index"] == 0
    assert result["run"]["source"]["orphan_results_skipped"] == 1


def test_replay_max_steps(tmp_path):
    logged = _trajectory([
        _step(0, "write", {"path": "a", "content": "a"}),
        _step(1, "write", {"path": "b", "content": "b"}),
    ])
    result = replay_trajectory(logged, None, str(tmp_path / "ws"), str(tmp_path / "out"), max_steps=1)
    assert len(result["steps"]) == 1
    assert not (tmp_path / "ws" / "b").exists()


def test_replay_feedback_match_uses_artifact_hash(tmp_path):
    step = _step(0, "write", {"path": "a.txt", "content": "expected"})
    step["artifacts"]["created"] = [{"path": "a.txt", "sha256": sha256_bytes(b"expected")}]
    result = replay_trajectory(_trajectory([step]), None, str(tmp_path / "ws"), str(tmp_path / "out"))
    assert result["steps"][0]["replay"]["feedback_match"] is True


def test_replay_safe_python_script_execution(tmp_path):
    logged = _trajectory([
        _step(0, "write", {"path": "build.py", "content": "open('made.txt', 'w').write('made')"}),
        _step(1, "bash", {"command": "python build.py"}, "ok"),
    ])
    result = replay_trajectory(logged, None, str(tmp_path / "ws"), str(tmp_path / "out"), timeout_per_step=30)
    assert (tmp_path / "ws" / "made.txt").read_text() == "made"
    assert result["steps"][1]["feedback"]["exit_code"] == 0


def test_replay_duplicate_ids_get_traceable_suffix(tmp_path):
    first = _step(0, "write", {"path": "a", "content": "a"}, call_id="same")
    second = _step(1, "write", {"path": "b", "content": "b"}, call_id="same")
    result = replay_trajectory(_trajectory([first, second]), None, str(tmp_path / "ws"), str(tmp_path / "out"))
    assert [step["tool_call_id"] for step in result["steps"]] == ["same", "same_r1"]


def test_jail_rejects_escape(tmp_path):
    with pytest.raises(ValueError):
        _jail_path(tmp_path / "ws", "../outside")


def test_replay_refuses_unmarked_nonempty_workspace(tmp_path):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    (workspace / "keep").write_text("x")
    with pytest.raises(ValueError, match="non-ARK"):
        replay_trajectory(_trajectory([]), None, str(workspace), str(tmp_path / "out"))
