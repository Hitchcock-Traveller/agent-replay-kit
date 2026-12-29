import json
from pathlib import Path

import pytest

from agent_replay_kit.schema import (
    SCHEMA_VERSION,
    make_tool_call_id,
    new_trajectory,
    read_trajectory,
    validate_trajectory,
    write_trajectory,
)
from agent_replay_kit.workspace import (
    diff_manifests,
    manifest_hash,
    reset_workspace,
    sha256_bytes,
    sha256_file,
    snapshot_workspace,
    workspace_manifest,
)


def test_sha256_helpers_and_stable_tool_id(tmp_path):
    path = tmp_path / "a.txt"
    path.write_bytes(b"abc")
    assert sha256_bytes(b"abc") == sha256_file(path)
    assert make_tool_call_id("seed", 4) == make_tool_call_id("seed", 4)
    assert make_tool_call_id("seed", 4).startswith("call_")


def test_manifest_excludes_state_and_is_deterministic(tmp_path):
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "a.txt").write_text("A", encoding="utf-8")
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "ignored").write_text("x", encoding="utf-8")
    (tmp_path / ".ark_workspace.json").write_text("{}", encoding="utf-8")
    first = workspace_manifest(tmp_path)
    assert list(first) == ["sub/a.txt"]
    assert first["sub/a.txt"]["size"] == 1
    assert manifest_hash(first) == manifest_hash(workspace_manifest(tmp_path))


def test_diff_manifests_created_modified_deleted():
    before = {"a": {"sha256": "1"}, "b": {"sha256": "2"}, "c": {"sha256": "3"}}
    after = {"a": {"sha256": "1"}, "b": {"sha256": "9"}, "d": {"sha256": "4"}}
    assert diff_manifests(before, after) == {
        "created": [{"path": "d", "sha256": "4"}],
        "modified": [{"path": "b", "before_sha256": "2", "after_sha256": "9"}],
        "deleted": [{"path": "c"}],
    }


def test_snapshot_and_reset_restore_files(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "hello.txt").write_text("hello", encoding="utf-8")
    task = tmp_path / "task"
    task.mkdir()
    (task / "task.json").write_text(json.dumps({"task_id": "demo"}), encoding="utf-8")
    snapshot = snapshot_workspace(source, task)
    work = tmp_path / "work"
    result = reset_workspace(task, work)
    assert (work / "hello.txt").read_text(encoding="utf-8") == "hello"
    assert result["files_restored"] == 1
    assert result["snapshot_sha256"] == snapshot["snapshot_sha256"]
    assert json.loads((work / ".ark_workspace.json").read_text())["task_id"] == "demo"


def test_reset_removes_stale_files(tmp_path):
    task = tmp_path / "task"
    source = tmp_path / "source"
    source.mkdir()
    (source / "initial.txt").write_text("new", encoding="utf-8")
    snapshot_workspace(source, task)
    work = tmp_path / "work"
    reset_workspace(task, work)
    (work / "stale.txt").write_text("old", encoding="utf-8")
    (work / "initial.txt").write_text("changed", encoding="utf-8")
    reset_workspace(task, work)
    assert not (work / "stale.txt").exists()
    assert (work / "initial.txt").read_text() == "new"


def test_reset_refuses_unmarked_nonempty_directory(tmp_path):
    task = tmp_path / "task"
    source = tmp_path / "source"
    source.mkdir()
    snapshot_workspace(source, task)
    work = tmp_path / "work"
    work.mkdir()
    (work / "valuable.txt").write_text("keep", encoding="utf-8")
    with pytest.raises(ValueError, match="non-ARK"):
        reset_workspace(task, work)
    assert (work / "valuable.txt").exists()


def test_force_reset_allows_unmarked_directory(tmp_path):
    task = tmp_path / "task"
    source = tmp_path / "source"
    source.mkdir()
    (source / "x").write_text("x")
    snapshot_workspace(source, task)
    work = tmp_path / "work"
    work.mkdir()
    (work / "valuable.txt").write_text("remove")
    reset_workspace(task, work, force_non_ark_dir=True)
    assert not (work / "valuable.txt").exists()
    assert (work / "x").exists()


def test_reset_refuses_home_and_task_ancestor(tmp_path):
    task = tmp_path / "parent" / "task"
    with pytest.raises(ValueError):
        reset_workspace(task, Path.home())
    with pytest.raises(ValueError):
        reset_workspace(task, tmp_path / "parent")


def test_snapshot_refuses_symlink_when_supported(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    target = tmp_path / "target.txt"
    target.write_text("secret")
    try:
        (source / "link.txt").symlink_to(target)
    except OSError as exc:
        pytest.skip(f"symlinks unavailable: {exc}")
    with pytest.raises(ValueError, match="link|reparse"):
        snapshot_workspace(source, tmp_path / "task")


def test_new_trajectory_defaults_and_outcome_validation():
    traj = new_trajectory({"task_id": "t"}, {"agent": {"model": "m"}}, {"collector": "test"})
    assert traj["schema_version"] == SCHEMA_VERSION
    assert traj["task"]["scenario"] == "general"
    assert traj["run"]["agent"] == {"framework": "ark-recorder", "model": "m", "policy": None}
    assert traj["outcome"]["verdict"] == "UNVERIFIED"
    assert validate_trajectory(traj) == []
    traj["outcome"]["exit_code"] = 0
    assert any("exit_code" in error for error in validate_trajectory(traj))


def test_trajectory_round_trip_and_jsonl_input(tmp_path):
    traj = new_trajectory({"task_id": "roundtrip"})
    path = tmp_path / "nested" / "trajectory.json"
    write_trajectory(traj, path)
    assert read_trajectory(path) == traj
    assert len(path.read_text(encoding="utf-8").splitlines()) > 1
    jsonl = tmp_path / "steps.jsonl"
    jsonl.write_text('{"step_index": 0}\n', encoding="utf-8")
    assert read_trajectory(jsonl)["steps"] == [{"step_index": 0}]


def test_validate_step_fields_and_duplicate_ids():
    traj = new_trajectory({})
    step = {
        "step_index": 0,
        "tool_name": "read",
        "tool_call_id": "same",
        "arguments": {},
        "result": {"content": "", "sha256": "x", "truncated": False, "original_bytes": 0},
        "feedback": {"ok": True, "status": "ok"},
        "artifacts": {"created": [], "modified": [], "deleted": []},
        "replay": {"status": None},
    }
    traj["steps"] = [step, dict(step)]
    errors = validate_trajectory(traj)
    assert any("duplicated" in error for error in errors)
    traj["steps"][1]["tool_call_id"] = "different"
    assert validate_trajectory(traj) == []
