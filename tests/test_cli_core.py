import json
import subprocess
import sys
from pathlib import Path

import jsonschema

from agent_replay_kit.cli import main
from agent_replay_kit.schema import read_trajectory


def test_module_help_lists_all_commands():
    result = subprocess.run(
        [sys.executable, "-m", "agent_replay_kit", "--help"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert result.returncode == 0
    for command in ("reset", "record", "replay", "verify", "export", "snapshot", "ingest-scan"):
        assert command in result.stdout


def test_usage_error_returns_three_not_two(capsys):
    assert main([]) == 3
    assert json.loads(capsys.readouterr().err)["error"]


def test_record_requires_a_mode(tmp_path, capsys):
    code = main(["record", "--workspace", str(tmp_path / "ws"), "--out", str(tmp_path / "out")])
    assert code == 3
    assert "record requires" in capsys.readouterr().err


def test_snapshot_reset_record_cli_end_to_end(tmp_path, capsys):
    source = tmp_path / "source"
    source.mkdir()
    (source / "input.txt").write_text("input", encoding="utf-8")
    task = tmp_path / "task"
    workspace = tmp_path / "ws"
    out = tmp_path / "run"
    assert main(["snapshot", "--workspace", str(source), "--out", str(task)]) == 0
    assert main(["reset", "--task", str(task), "--workspace", str(workspace)]) == 0
    code = main([
        "record", "--task", str(task), "--workspace", str(workspace), "--out", str(out),
        "--", sys.executable, "-c", "import sys; sys.exit(9)",
    ])
    assert code == 0
    summary = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert summary["command_exit_code"] == 9
    traj = read_trajectory(out / "trajectory.json")
    assert len(traj["steps"]) == 1


def test_record_transcript_import_cli(tmp_path, capsys):
    transcript = tmp_path / "input.jsonl"
    transcript.write_text(
        json.dumps({"type": "tool_use", "id": "a", "tool_name": "read", "tool_input": {"path": "x"}}) + "\n"
        + json.dumps({"type": "tool_result", "tool_use_id": "a", "tool_output": "ok"}) + "\n",
        encoding="utf-8",
    )
    out = tmp_path / "imported"
    assert main(["record", "--from-transcript", str(transcript), "--out", str(out), "--task-id", "imported", "--agent-framework", "test-framework"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["steps"] == 1
    traj = read_trajectory(out / "trajectory.json")
    assert traj["task"]["task_id"] == "imported"
    assert traj["run"]["agent"]["framework"] == "test-framework"
    assert (out / "steps.jsonl").is_file()


def test_replay_cli_from_imported_trajectory(tmp_path, capsys):
    transcript = tmp_path / "input.jsonl"
    records = [
        {"type": "tool_use", "id": "w", "tool_name": "write", "tool_input": {"filePath": "made.txt", "content": "ok"}},
        {"type": "tool_result", "tool_use_id": "w", "tool_output": "written"},
    ]
    transcript.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
    imported = tmp_path / "imported"
    assert main(["record", "--from-transcript", str(transcript), "--out", str(imported)]) == 0
    replayed = tmp_path / "replayed"
    code = main(["replay", "--trajectory", str(imported / "trajectory.json"), "--workspace", str(tmp_path / "ws"), "--out", str(replayed)])
    assert code == 0
    assert (tmp_path / "ws" / "made.txt").read_text() == "ok"
    assert json.loads(capsys.readouterr().out.strip().splitlines()[-1])["re_executed_steps"] == 1


def test_ingest_scan_writes_full_report(tmp_path, capsys):
    transcripts = tmp_path / "transcripts"
    transcripts.mkdir()
    (transcripts / "a.jsonl").write_text(json.dumps({"type": "user", "content": "hello"}) + "\n", encoding="utf-8")
    report = tmp_path / "report.json"
    assert main(["ingest-scan", "--dir", str(transcripts), "--out", str(report), "--limit", "1"]) == 0
    assert json.loads(capsys.readouterr().out)["files_scanned"] == 1
    written = json.loads(report.read_text())
    assert written["user_records"] == 1
    assert "sample_candidates" in written


def test_generated_trajectory_matches_installed_jsonschema(tmp_path):
    project = Path(__file__).resolve().parents[1]
    schema = json.loads((project / "schemas" / "ark.schema.v1.json").read_text(encoding="utf-8"))
    source = tmp_path / "source"
    source.mkdir()
    (source / "x").write_text("x")
    task = tmp_path / "task"
    run = tmp_path / "run"
    main(["snapshot", "--workspace", str(source), "--out", str(task)])
    main(["record", "--task", str(task), "--workspace", str(tmp_path / "ws"), "--out", str(run), "--cmd", "python missing_script.py"])
    trajectory = read_trajectory(run / "trajectory.json")
    jsonschema.Draft202012Validator.check_schema(schema)
    jsonschema.validate(trajectory, schema)
