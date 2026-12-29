import json
from pathlib import Path

import pytest

from agent_replay_kit.schema import validate_trajectory
from agent_replay_kit.transcript import (
    is_dangerous_command,
    normalize_transcript_file,
    rebase_value,
    redact_text,
    scan_corpus,
)


def _write_jsonl(path: Path, records: list[dict]) -> None:
    path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")


def test_redact_common_tokens_and_private_key():
    text = "sk-testCANARY0000000000000000 " + "ghp_" + "abcdefghijklmnopqrstuv" + " " + "AKIA" + "ABCDEFGHIJKLMNOP"
    redacted, count = redact_text(text)
    assert count == 3
    assert redacted.count("[REDACTED_SECRET]") == 3
    key = "-----BEGIN PRIVATE KEY-----\nabc\n-----END PRIVATE KEY-----"
    assert redact_text(key)[1] == 1


def test_redaction_is_idempotent():
    original = '{"api_key": "sk-testCANARY0000000000000000", "password": "abcdef123456"}'
    once, first_count = redact_text(original)
    twice, second_count = redact_text(once)
    assert first_count >= 2
    assert second_count == 0
    assert twice == once
    json.loads(once)


def test_redaction_nested_command_keeps_json_valid():
    record = {"command": "export API_KEY='abcdef1234567890' && python x.py"}
    encoded = json.dumps(record)
    redacted, count = redact_text(encoded)
    assert count == 1
    decoded = json.loads(redacted)
    assert "[REDACTED_SECRET]" in decoded["command"]
    assert "abcdef1234567890" not in redacted


def test_bearer_redaction_keeps_scheme():
    redacted, count = redact_text("Authorization: Bearer abcdefghijklmno")
    assert count == 1
    assert redacted == "Authorization: Bearer [REDACTED_SECRET]"


def test_rebase_recurses_keys_values_and_normalizes_slashes(tmp_path):
    home = str(Path.home())
    value = {home + "\\folder": [home + "\\folder\\file.txt"]}
    rebased, count = rebase_value(value, [home])
    assert count == 2
    assert rebased == {"${WORKSPACE}/folder": ["${WORKSPACE}/folder/file.txt"]}


def test_rebase_ignores_short_prefix():
    assert rebase_value("C:/x", ["C:"]) == ("C:/x", 0)


@pytest.mark.parametrize("command", ["rm -rf x", "python -c print(1)", "curl example.com", "echo x > y", "python ../x.py", "C:\\Windows\\system32\\cmd.exe"])
def test_dangerous_commands_rejected(command):
    assert is_dangerous_command(command)[0] is True


@pytest.mark.parametrize("command", ["python script.py", "echo hello", "mkdir output", "python ${WORKSPACE}/script.py"])
def test_safe_commands_allowed(command):
    assert is_dangerous_command(command) == (False, "ok")


def test_normalize_flat_interleaved_results_and_stats(tmp_path):
    path = tmp_path / "flat.jsonl"
    _write_jsonl(path, [
        {"type": "user", "content": "do work", "timestamp": "2026-01-01T00:00:00Z"},
        {"type": "tool_use", "id": "a", "tool_name": "read", "tool_input": {"path": "a"}, "timestamp": "2026-01-01T00:00:01Z"},
        {"type": "tool_use", "id": "b", "tool_name": "read", "tool_input": {"path": "b"}, "timestamp": "2026-01-01T00:00:02Z"},
        {"type": "tool_result", "tool_use_id": "b", "tool_output": {"output": "B", "exit_code": 0}, "timestamp": "2026-01-01T00:00:03Z"},
        {"type": "tool_result", "tool_use_id": "a", "tool_output": {"output": "A", "exit_code": 0}, "timestamp": "2026-01-01T00:00:04Z"},
    ])
    traj = normalize_transcript_file(path, task_info={"task_id": "flat"})
    assert [step["result"]["content"] for step in traj["steps"]] == ["A", "B"]
    assert traj["run"]["source"]["id_pairs"] == 2
    assert traj["run"]["source"]["non_adjacent_pairs"] == 1
    assert traj["run"]["source"]["user_message_samples"] == ["do work"]
    assert validate_trajectory(traj) == []


def test_normalize_orphan_and_interrupted(tmp_path):
    path = tmp_path / "repair.jsonl"
    _write_jsonl(path, [
        {"type": "tool_use", "tool_name": "read", "tool_input": {"path": "a"}},
        {"type": "tool_use", "tool_name": "write", "tool_input": {"path": "b"}},
        {"type": "tool_result", "tool_name": "read", "tool_output": "ok"},
        {"type": "tool_result", "tool_output": "orphan"},
    ])
    traj = normalize_transcript_file(path)
    assert [step["feedback"]["status"] for step in traj["steps"]] == ["ok", "interrupted", "orphan_result"]
    assert traj["run"]["source"]["unpaired_tool_calls"] == 1
    assert traj["run"]["source"]["orphan_results"] == 1
    assert validate_trajectory(traj) == []


def test_normalize_redacts_rebases_and_truncates_before_stored_hash(tmp_path):
    home = str(Path.home())
    secret = "sk-testCANARY0000000000000000"
    path = tmp_path / "sensitive.jsonl"
    _write_jsonl(path, [
        {"type": "tool_use", "id": "x", "tool_name": "bash", "tool_input": {"command": home + "\\run.py", "api_key": secret}},
        {"type": "tool_result", "tool_use_id": "x", "tool_output": secret + "z" * 20},
    ])
    traj = normalize_transcript_file(path, max_output_chars=12)
    step = traj["steps"][0]
    assert step["arguments"]["command"] == "${WORKSPACE}/run.py"
    assert secret not in json.dumps(traj)
    assert step["result"]["truncated"] is True
    assert step["result"]["original_bytes"] > 12
    assert len(step["result"]["sha256"]) == 64
    assert traj["run"]["source"]["redactions_applied"] >= 2


def test_normalize_claude_nested_blocks(tmp_path):
    path = tmp_path / "claude.jsonl"
    _write_jsonl(path, [
        {"type": "assistant", "message": {"content": [{"type": "tool_use", "id": "n1", "name": "read", "input": {"path": "x"}}]}},
        {"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": "n1", "content": "nested ok"}]}},
    ])
    traj = normalize_transcript_file(path)
    assert len(traj["steps"]) == 1
    assert traj["steps"][0]["result"]["content"] == "nested ok"
    assert traj["steps"][0]["feedback"]["ok"] is True


def test_normalize_exit_code_and_empty_output(tmp_path):
    path = tmp_path / "exit.jsonl"
    _write_jsonl(path, [
        {"type": "tool_use", "id": "x", "tool_name": "bash", "tool_input": {}},
        {"type": "tool_result", "tool_use_id": "x", "tool_output": "Exit code: 7"},
        {"type": "tool_use", "id": "y", "tool_name": "bash", "tool_input": {}},
        {"type": "tool_result", "tool_use_id": "y", "tool_output": {}},
    ])
    traj = normalize_transcript_file(path)
    assert traj["steps"][0]["feedback"]["exit_code"] == 7
    assert traj["steps"][0]["feedback"]["status"] == "error"
    assert traj["steps"][1]["result"]["content"] == "{}"
    assert traj["run"]["source"]["empty_tool_output_dicts"] == 1


def test_scan_corpus_aggregates_without_raw_content(tmp_path):
    path = tmp_path / "one.jsonl"
    _write_jsonl(path, [
        {"type": "user", "content": "private words"},
        {"type": "tool_use", "id": "x", "tool_name": "read", "tool_input": {"api_key": "abcdef123456"}},
        {"type": "tool_result", "tool_use_id": "x", "tool_output": {}},
    ])
    (tmp_path / "broken.jsonl").write_text("not json\n", encoding="utf-8")
    result = scan_corpus(str(tmp_path))
    assert result["files_total"] == 2
    assert result["files_scanned"] == 2
    assert result["json_error_lines"] == 1
    assert result["paired_total"] == 1
    assert result["empty_tool_output_dicts"] == 1
    assert result["top_tools"] == {"read": 1}
    assert "private words" not in json.dumps(result)
