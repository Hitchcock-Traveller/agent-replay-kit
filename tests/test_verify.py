from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

from agent_replay_kit.stl_utils import measure_stl, write_binary_stl
from agent_replay_kit.verify import verify_workspace


def box_triangles(x=20.0, y=30.0, z=10.0):
    c = {
        "000": (0.0, 0.0, 0.0), "100": (x, 0.0, 0.0),
        "110": (x, y, 0.0), "010": (0.0, y, 0.0),
        "001": (0.0, 0.0, z), "101": (x, 0.0, z),
        "111": (x, y, z), "011": (0.0, y, z),
    }
    faces = [
        ("000", "010", "110"), ("000", "110", "100"),
        ("001", "101", "111"), ("001", "111", "011"),
        ("000", "100", "101"), ("000", "101", "001"),
        ("010", "011", "111"), ("010", "111", "110"),
        ("000", "001", "011"), ("000", "011", "010"),
        ("100", "110", "111"), ("100", "111", "101"),
    ]
    return [[c[a], c[b], c[d]] for a, b, d in faces]


@pytest.fixture
def ark_dirs(tmp_path):
    task = tmp_path / "task"
    workspace = tmp_path / "workspace"
    task.mkdir()
    workspace.mkdir()
    (task / "task.json").write_text(
        json.dumps({"task_id": "unit-task"}), encoding="utf-8"
    )
    return task, workspace


def put_expect(task, checks):
    (task / "expect.json").write_text(json.dumps({"checks": checks}), encoding="utf-8")


def test_missing_sidecar_is_unverified(ark_dirs):
    task, workspace = ark_dirs
    report, code = verify_workspace(task, workspace)
    assert code == 2
    assert report["verdict"] == "UNVERIFIED"
    assert report["checks"] == []
    assert report["checks_total"] == report["checks_passed"] == 0
    assert report["self_report_consistent"] is None
    assert report["task_id"] == "unit-task"


def test_expect_none_overrides_existing_sidecar(ark_dirs):
    task, workspace = ark_dirs
    (workspace / "x").write_text("x", encoding="utf-8")
    put_expect(task, [{"type": "file_exists", "path": "x"}])
    report, code = verify_workspace(task, workspace, expect_path="NONE")
    assert (report["verdict"], code) == ("UNVERIFIED", 2)
    assert report["expect_path"] is None


@pytest.mark.parametrize("contents", ["not-json", json.dumps({"checks": []})])
def test_bad_or_empty_sidecar_is_unverified(ark_dirs, contents):
    task, workspace = ark_dirs
    (task / "expect.json").write_text(contents, encoding="utf-8")
    report, code = verify_workspace(task, workspace)
    assert (report["verdict"], code) == ("UNVERIFIED", 2)
    assert report["expect_sha256"] == hashlib.sha256(contents.encode()).hexdigest()


def test_file_checks_and_manifest_hash(ark_dirs):
    task, workspace = ark_dirs
    (workspace / "artifact.txt").write_text("12345", encoding="utf-8")
    put_expect(
        task,
        [
            {"type": "file_exists", "path": "artifact.txt"},
            {"type": "file_nonempty", "path": "artifact.txt", "min_bytes": 5},
        ],
    )
    report, code = verify_workspace(task, workspace)
    assert (report["verdict"], code, report["checks_passed"]) == ("PASS", 0, 2)
    assert len(report["workspace_manifest_sha256"]) == 64


def test_sha256_pass_and_failure(ark_dirs):
    task, workspace = ark_dirs
    payload = b"independent bytes"
    (workspace / "data.bin").write_bytes(payload)
    expected = hashlib.sha256(payload).hexdigest().upper()
    put_expect(task, [{"type": "sha256", "path": "data.bin", "value": expected}])
    report, code = verify_workspace(task, workspace)
    assert code == 0
    assert report["checks"][0]["measured"]["sha256"] == expected.lower()
    put_expect(task, [{"type": "sha256", "path": "data.bin", "value": "0" * 64}])
    report, code = verify_workspace(task, workspace)
    assert code == 1
    assert "mismatch" in report["checks"][0]["detail"]


def test_json_field_nested_indices_and_set_membership(ark_dirs):
    task, workspace = ark_dirs
    value = {"a": {"b": [{"c": 1.25}]}, "n": 5, "word": "beta"}
    (workspace / "value.json").write_text(json.dumps(value), encoding="utf-8")
    put_expect(
        task,
        [
            {"type": "json_field", "path": "value.json", "field": "a.b.0.c", "op": "approx", "value": 1.25001, "tol": 0.001},
            {"type": "json_field", "path": "value.json", "field": "n", "op": "eq", "value": 5},
            {"type": "json_field", "path": "value.json", "field": "word", "op": "in", "value": ["beta", "gamma"]},
        ],
    )
    report, code = verify_workspace(task, workspace)
    assert code == 0
    assert report["checks_passed"] == 3


@pytest.mark.parametrize("operation,expected", [("gt", 4), ("ge", 5), ("lt", 6), ("le", 5)])
def test_json_field_order_operations(ark_dirs, operation, expected):
    task, workspace = ark_dirs
    (workspace / "value.json").write_text('{"n":5}', encoding="utf-8")
    put_expect(task, [{"type": "json_field", "path": "value.json", "field": "n", "op": operation, "value": expected}])
    assert verify_workspace(task, workspace)[1] == 0


def test_missing_json_field_fails_with_field_path(ark_dirs):
    task, workspace = ark_dirs
    (workspace / "value.json").write_text('{"a":{}}', encoding="utf-8")
    put_expect(task, [{"type": "json_field", "path": "value.json", "field": "a.b.c", "value": 1}])
    report, code = verify_workspace(task, workspace)
    assert code == 1
    assert "a.b.c" in report["checks"][0]["detail"]


def test_text_contains_casefold_and_multiline_regex(ark_dirs):
    task, workspace = ark_dirs
    (workspace / "notes.txt").write_text("First\nSeCoNd\nthird", encoding="utf-8")
    put_expect(
        task,
        [
            {"type": "text_contains", "path": "notes.txt", "pattern": "second", "case_sensitive": False},
            {"type": "text_regex", "path": "notes.txt", "pattern": "^SeCoNd$"},
        ],
    )
    assert verify_workspace(task, workspace)[1] == 0


def test_case_sensitive_text_mismatch_fails(ark_dirs):
    task, workspace = ark_dirs
    (workspace / "notes.txt").write_text("Second", encoding="utf-8")
    put_expect(task, [{"type": "text_contains", "path": "notes.txt", "pattern": "second"}])
    assert verify_workspace(task, workspace)[1] == 1


def test_absolute_and_escaping_paths_fail_cleanly(ark_dirs):
    task, workspace = ark_dirs
    (workspace / "ok.txt").write_text("ok", encoding="utf-8")
    put_expect(
        task,
        [
            {"type": "file_exists", "path": str(workspace / "ok.txt")},
            {"type": "file_exists", "path": "../outside.txt"},
        ],
    )
    report, code = verify_workspace(task, workspace)
    assert code == 1
    assert "forbidden" in report["checks"][0]["detail"]
    assert "escapes" in report["checks"][1]["detail"]


def test_stl_geometry_passes_with_measured_facts(ark_dirs):
    task, workspace = ark_dirs
    write_binary_stl(workspace / "box.stl", box_triangles())
    put_expect(task, [{"type": "stl_geometry", "path": "box.stl", "volume_mm3": 6000, "area_mm2": 2200, "com_mm": [10, 15, 5], "bbox_mm": [0, 0, 0, 20, 30, 10], "min_facets": 12, "require_watertight": True}])
    report, code = verify_workspace(task, workspace)
    assert code == 0
    assert report["checks"][0]["measured"]["volume_mm3"] == pytest.approx(6000)
    assert report["checks"][0]["defects"] == []


def test_stl_geometry_reports_numeric_and_topology_defects(ark_dirs):
    task, workspace = ark_dirs
    write_binary_stl(workspace / "open.stl", box_triangles()[:-2])
    put_expect(task, [{"type": "stl_geometry", "path": "open.stl", "volume_mm3": 1, "min_facets": 20, "require_watertight": True}])
    report, code = verify_workspace(task, workspace)
    result = report["checks"][0]
    assert code == 1
    assert len(result["defects"]) == 3
    assert result["measured"]["boundary_edges"] == 4


def test_command_placeholders_cwd_and_combined_output_regex(ark_dirs):
    task, workspace = ark_dirs
    put_expect(task, [{"type": "command", "cmd": ["{python}", "-c", "import sys; print(sys.argv[1]); print('stderr-marker', file=sys.stderr)", "{workspace}"], "cwd": ".", "stdout_regex": "stderr-marker", "timeout": 20}])
    report, code = verify_workspace(task, workspace)
    assert code == 0
    measured = report["checks"][0]["measured"]
    assert str(workspace.resolve()) in measured["stdout_tail"]
    assert "stderr-marker" in measured["stderr_tail"]


def test_command_expected_nonzero_exit(ark_dirs):
    task, workspace = ark_dirs
    put_expect(task, [{"type": "command", "cmd": ["{python}", "-c", "raise SystemExit(7)"], "expect_exit_code": 7}])
    assert verify_workspace(task, workspace)[1] == 0


def test_command_timeout_kills_process_and_fails(ark_dirs):
    task, workspace = ark_dirs
    put_expect(task, [{"type": "command", "cmd": ["{python}", "-c", "import time; time.sleep(20)"], "timeout": 0.1}])
    started = time.monotonic()
    report, code = verify_workspace(task, workspace)
    assert code == 1
    assert "timed out" in report["checks"][0]["detail"]
    assert time.monotonic() - started < 8


def test_self_report_stl_volume_consistency(ark_dirs):
    task, workspace = ark_dirs
    write_binary_stl(workspace / "box.stl", box_triangles())
    (workspace / "claim.json").write_text('{"metrics":{"volume":6000}}', encoding="utf-8")
    put_expect(task, [{"type": "self_report_match", "report_file": "claim.json", "field": "metrics.volume", "measure": {"kind": "stl_volume", "path": "box.stl"}}])
    report, code = verify_workspace(task, workspace)
    assert code == 0
    assert report["self_report_consistent"] is True
    assert report["checks"][0]["measured"]["actual"] == pytest.approx(6000)


def test_self_report_mismatch_and_nonnumeric_claim_fail(ark_dirs):
    task, workspace = ark_dirs
    (workspace / "actual.json").write_text('{"area":10}', encoding="utf-8")
    (workspace / "claim.json").write_text('{"area":20}', encoding="utf-8")
    check = {"type": "self_report_match", "report_file": "claim.json", "field": "area", "measure": {"kind": "json_field", "path": "actual.json", "field": "area"}}
    put_expect(task, [check])
    report, code = verify_workspace(task, workspace)
    assert code == 1
    assert report["self_report_consistent"] is False
    (workspace / "claim.json").write_text('{"area":"ten"}', encoding="utf-8")
    report, code = verify_workspace(task, workspace)
    assert code == 1
    assert "not numeric" in report["checks"][0]["detail"]


def minimal_trajectory():
    return {
        "schema_version": "ark.schema/v1",
        "trajectory_id": "verify-traj",
        "task": {"task_id": "unit-task", "instruction": "make a file"},
        "run": {"duration_ms": 0, "agent": {}, "source": {}},
        "steps": [],
        "outcome": {"verdict": "UNVERIFIED", "exit_code": 2, "checks_passed": 0, "checks_total": 0},
        "provenance": {},
    }


def test_trajectory_health_outcome_and_default_report(ark_dirs):
    task, workspace = ark_dirs
    (workspace / "ok").write_text("ok", encoding="utf-8")
    put_expect(task, [{"type": "file_exists", "path": "ok"}])
    trajectory_path = task / "run" / "trajectory.json"
    trajectory_path.parent.mkdir()
    trajectory_path.write_text(json.dumps(minimal_trajectory()), encoding="utf-8")
    report, code = verify_workspace(task, workspace, trajectory_path=trajectory_path)
    updated = json.loads(trajectory_path.read_text(encoding="utf-8"))
    assert code == 0
    assert updated["outcome"]["verdict"] == "PASS"
    assert report["trajectory_health"]["schema_valid"] is True
    assert (trajectory_path.parent / "verification_report.json").is_file()


def test_custom_report_path_and_unknown_check(ark_dirs, tmp_path):
    task, workspace = ark_dirs
    put_expect(task, [{"type": "not-a-check"}])
    destination = tmp_path / "reports" / "custom.json"
    report, code = verify_workspace(task, workspace, out_report=destination)
    # Unsupported expectation types are unverifiable (UNVERIFIED, exit 2), never a false PASS or task FAIL.
    assert code == 2
    assert "unsupported" in report["checks"][0]["detail"]
    assert json.loads(destination.read_text(encoding="utf-8"))["verdict"] == "UNVERIFIED"


def _find_key(value, key):
    if isinstance(value, dict):
        if key in value:
            return value[key]
        for child in value.values():
            found = _find_key(child, key)
            if found is not None:
                return found
    elif isinstance(value, list):
        for child in value:
            found = _find_key(child, key)
            if found is not None:
                return found
    return None


def test_external_delivery_gate_crosscheck_closed_and_open(tmp_path):
    gate = Path.home() / ".agents" / "skills" / "cad-delivery-gate" / "scripts" / "delivery_gate.py"
    if not gate.is_file():
        pytest.skip("local cad-delivery-gate is unavailable")
    task = tmp_path / "task"
    workspace = tmp_path / "workspace"
    task.mkdir()
    workspace.mkdir()
    closed = workspace / "closed.stl"
    write_binary_stl(closed, box_triangles())

    # A closed 20x30x10 box has 2200 mm^2 total surface area, not half that.
    closed_report_path = tmp_path / "closed-gate.json"
    closed_process = subprocess.run(
        [sys.executable, str(gate), "--artifact", str(closed), "--expect-volume-mm3", "6000", "--expect-area-mm2", "2200", "--require-watertight", "--tol-relative", "0.01", "--json-out", str(closed_report_path)],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=90,
    )
    assert closed_process.returncode == 0, closed_process.stdout + closed_process.stderr
    put_expect(task, [{"type": "stl_geometry", "path": "closed.stl", "volume_mm3": 6000, "area_mm2": 2200, "require_watertight": True}])
    ark_closed, ark_closed_code = verify_workspace(task, workspace)
    assert ark_closed_code == 0
    external_closed = json.loads(closed_report_path.read_text(encoding="utf-8"))
    local_closed = measure_stl(closed)
    assert _find_key(external_closed, "abs_volume_mm3") == pytest.approx(local_closed["abs_volume_mm3"], rel=1e-6)
    assert _find_key(external_closed, "surface_area_mm2") == pytest.approx(local_closed["area_mm2"], rel=1e-6)

    opened = workspace / "opened.stl"
    write_binary_stl(opened, box_triangles()[:-2])
    open_report_path = tmp_path / "open-gate.json"
    open_process = subprocess.run(
        [sys.executable, str(gate), "--artifact", str(opened), "--require-watertight", "--json-out", str(open_report_path)],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=90,
    )
    assert open_process.returncode == 1, open_process.stdout + open_process.stderr
    put_expect(task, [{"type": "stl_geometry", "path": "opened.stl", "require_watertight": True}])
    ark_open, ark_open_code = verify_workspace(task, workspace)
    assert ark_open_code == 1
    external_open = json.loads(open_report_path.read_text(encoding="utf-8"))
    local_open = measure_stl(opened)
    assert local_open["boundary_edges"] > 0
    assert _find_key(external_open, "boundary_edges") == local_open["boundary_edges"]
    assert ark_open["checks"][0]["measured"]["boundary_edges"] == local_open["boundary_edges"]
