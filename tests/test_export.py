from __future__ import annotations

import hashlib
import json

from agent_replay_kit.exporter import (
    SYSTEM_PROMPT_CONST,
    export_runs,
    trajectory_to_sft_messages,
    validate_sft_messages,
)


def assistant_call(call_id="call-a", arguments="{}", name="tool"):
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [{"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}],
    }


def tool_response(call_id="call-a", content="ok"):
    return {"role": "tool", "tool_call_id": call_id, "name": "tool", "content": content}


def make_step(index=0, status="ok", content="done", call_id=None):
    return {
        "step_index": index,
        "tool_name": "run_python",
        "tool_call_id": call_id or f"call-{index}",
        "arguments": {"code": "print('ok')"},
        "result": {"content": content, "sha256": "result-hash", "truncated": False, "original_bytes": len(str(content)) if content is not None else 0},
        "feedback": {"ok": status == "ok", "status": status},
        "artifacts": {"created": [], "modified": [], "deleted": []},
        "replay": {"status": "not_replayed"},
    }


def make_traj(trajectory_id, verdict="PASS", task_id="task-a", steps=None, duration=100, policy="reference", redactions=0):
    if steps is None:
        steps = [make_step()]
    exit_code = {"PASS": 0, "FAIL": 1, "UNVERIFIED": 2}[verdict]
    return {
        "schema_version": "ark.schema/v1",
        "trajectory_id": trajectory_id,
        "task": {"task_id": task_id, "title": "Task title", "scenario": "unit", "instruction": f"Solve {task_id}", "language": "en", "tags": ["test"]},
        "run": {
            "duration_ms": duration,
            "agent": {"policy": policy, "framework": "unit-framework", "model": "unit-model"},
            "source": {"kind": "live", "redactions_applied": redactions},
        },
        "steps": steps,
        "outcome": {"verdict": verdict, "exit_code": exit_code, "checks_passed": 1 if verdict == "PASS" else 0, "checks_total": 1},
        "provenance": {"synthetic_cot": False},
    }


def write_run(root, name, trajectory):
    directory = root / name
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "trajectory.json"
    path.write_text(json.dumps(trajectory), encoding="utf-8")
    return path


def read_jsonl(path):
    text = path.read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line]


def test_valid_tool_exchange_has_no_errors():
    messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}, assistant_call(), tool_response()]
    assert validate_sft_messages(messages) == []


def test_plain_conversation_without_tool_calls_is_valid():
    assert validate_sft_messages([{"role": "user", "content": "hello"}, {"role": "assistant", "content": "done"}]) == []


def test_invalid_role_is_reported():
    errors = validate_sft_messages([{"role": "robot", "content": "x"}])
    assert any("invalid role" in error for error in errors)


def test_orphan_tool_message_is_reported():
    errors = validate_sft_messages([tool_response("missing")])
    assert any("orphan tool message" in error for error in errors)


def test_unanswered_tool_call_at_end_is_reported():
    errors = validate_sft_messages([assistant_call("pending")])
    assert any("unanswered tool_calls at end" in error for error in errors)


def test_new_assistant_call_cannot_skip_pending_response():
    messages = [assistant_call("a"), assistant_call("b"), tool_response("a"), tool_response("b")]
    errors = validate_sft_messages(messages)
    assert any("before next assistant" in error for error in errors)


def test_assistant_without_calls_cannot_skip_pending_response():
    errors = validate_sft_messages([assistant_call("a"), {"role": "assistant", "content": "done"}])
    assert any("with unanswered tool_calls" in error for error in errors)
    assert any("at end" in error for error in errors)


def test_duplicate_tool_call_id_is_reported():
    messages = [assistant_call("same"), tool_response("same"), assistant_call("same"), tool_response("same")]
    errors = validate_sft_messages(messages)
    assert any("duplicate id" in error for error in errors)


def test_function_type_and_json_arguments_are_validated():
    message = assistant_call("bad", arguments="{not-json")
    message["tool_calls"][0]["type"] = "tool"
    errors = validate_sft_messages([message, tool_response("bad")])
    assert any("type must be function" in error for error in errors)
    assert any("invalid JSON" in error for error in errors)


def test_converter_repairs_interrupted_drops_orphans_and_truncates():
    trajectory = {
        "task": {"instruction": "do work"},
        "steps": [
            make_step(0, content="abcdefgh"),
            make_step(1, status="interrupted", content=None),
            make_step(2, status="orphan_result", content="orphan"),
        ],
    }
    messages, meta = trajectory_to_sft_messages(trajectory, max_tool_chars=5)
    assert len(messages) == 6
    assert messages[0]["content"] == SYSTEM_PROMPT_CONST
    assert messages[2]["content"] is None
    assert messages[3]["content"] == "abcde"
    assert messages[5]["content"] == "[ENV "
    assert meta == {"repaired_interrupted_steps": 1, "dropped_orphan_results": 1, "prompt_source": "canonical_template"}
    assert validate_sft_messages(messages) == []


def test_interrupted_marker_is_complete_at_default_limit():
    trajectory = {"task": {}, "steps": [make_step(0, status="interrupted", content=None)]}
    messages, meta = trajectory_to_sft_messages(trajectory)
    assert messages[-1]["content"] == "[ENV INTERRUPTED: no tool result recorded]"
    assert meta["repaired_interrupted_steps"] == 1


def test_converter_repairs_duplicate_ids_without_fabricating_content():
    trajectory = {"task": {"instruction": "x"}, "steps": [make_step(0, call_id="dup"), make_step(1, call_id="dup")]}
    messages, _ = trajectory_to_sft_messages(trajectory)
    ids = [message["tool_calls"][0]["id"] for message in messages if message["role"] == "assistant"]
    assert ids == ["dup", "dup_1"]
    assert all(message["content"] is None for message in messages if message["role"] == "assistant")
    assert validate_sft_messages(messages) == []


def test_converter_serializes_nonstring_tool_content():
    trajectory = {"task": {}, "steps": [make_step(content={"value": 3})]}
    messages, _ = trajectory_to_sft_messages(trajectory)
    assert json.loads(messages[-1]["content"]) == {"value": 3}


def test_sft_defaults_to_pass_only_and_writes_hashed_manifest(tmp_path):
    runs = tmp_path / "runs"
    write_run(runs, "pass", make_traj("pass", "PASS", redactions=2))
    write_run(runs, "fail", make_traj("fail", "FAIL"))
    write_run(runs, "unknown", make_traj("unknown", "UNVERIFIED"))
    output = tmp_path / "export"
    manifest = export_runs([str(runs)], str(output), formats=("sft",))
    records = read_jsonl(output / "sft.jsonl")
    assert len(records) == 1
    assert records[0]["meta"]["trajectory_id"] == "pass"
    assert records[0]["meta"]["license"] == "CC-BY-4.0"
    assert records[0]["meta"]["redactions_applied"] == 2
    assert manifest["counts"]["pass"] == manifest["counts"]["fail"] == manifest["counts"]["unverified"] == 1
    payload = (output / "sft.jsonl").read_bytes()
    assert manifest["files"]["sft.jsonl"]["bytes"] == len(payload)
    assert manifest["files"]["sft.jsonl"]["sha256"] == hashlib.sha256(payload).hexdigest()


def test_include_unverified_broadens_verdict_filter_with_warning(tmp_path):
    runs = tmp_path / "runs"
    for verdict in ("PASS", "FAIL", "UNVERIFIED"):
        write_run(runs, verdict, make_traj(verdict, verdict))
    manifest = export_runs([str(runs)], str(tmp_path / "out"), formats=("sft",), include_unverified=True)
    assert manifest["counts"]["sft_records"] == 3
    assert manifest["include_unverified_warning"] is not None


def test_schema_invalid_pass_is_counted_and_excluded(tmp_path):
    runs = tmp_path / "runs"
    invalid = make_traj("invalid", "PASS")
    del invalid["trajectory_id"]
    write_run(runs, "invalid", invalid)
    manifest = export_runs([str(runs)], str(tmp_path / "out"), formats=("sft",))
    assert manifest["counts"]["sft_records"] == 0
    assert manifest["counts"]["sft_skipped_invalid"] == 1
    assert manifest["counts"]["schema_invalid_skipped"] == 1
    assert (tmp_path / "out" / "sft.jsonl").read_text(encoding="utf-8") == ""


def test_glob_discovery_deduplicates_and_never_reads_steps_jsonl(tmp_path):
    runs = tmp_path / "runs"
    trajectory_path = write_run(runs, "one", make_traj("one"))
    (trajectory_path.parent / "steps.jsonl").write_text("not json and must not be read", encoding="utf-8")
    pattern = str(runs / "*" / "trajectory.json")
    manifest = export_runs([pattern, str(trajectory_path)], str(tmp_path / "out"), formats=("sft",))
    assert manifest["counts"]["trajectories_scanned"] == 1
    assert manifest["counts"]["sft_records"] == 1


def test_dpo_pairs_shortest_pass_with_fail_only(tmp_path):
    runs = tmp_path / "runs"
    write_run(runs, "pass-short", make_traj("pass-short", "PASS", duration=50, policy="good"))
    write_run(runs, "pass-long", make_traj("pass-long", "PASS", steps=[make_step(0), make_step(1)], duration=10))
    write_run(runs, "fail", make_traj("fail", "FAIL", duration=200, policy="faulty"))
    write_run(runs, "unverified", make_traj("unverified", "UNVERIFIED", steps=[], duration=1, policy="unknown"))
    output = tmp_path / "out"
    manifest = export_runs([str(runs)], str(output), formats=("dpo",))
    records = read_jsonl(output / "dpo.jsonl")
    assert manifest["counts"]["dpo_pairs"] == 1
    record = records[0]
    assert len(record["prompt"]) == 2
    assert record["chosen"][0]["role"] == "assistant"
    assert record["meta"]["chosen_trajectory_id"] == "pass-short"
    assert record["meta"]["rejected_trajectory_id"] == "fail"
    assert record["meta"]["rejected_source"] == "faulty"
    assert record["meta"]["rejected_verdict"] == "FAIL"


def test_dpo_does_not_turn_unverified_into_rejected(tmp_path):
    runs = tmp_path / "runs"
    write_run(runs, "pass", make_traj("pass", "PASS"))
    write_run(runs, "unknown", make_traj("unknown", "UNVERIFIED"))
    output = tmp_path / "out"
    manifest = export_runs([str(runs)], str(output), formats=("dpo",))
    assert manifest["counts"]["dpo_pairs"] == 0
    assert (output / "dpo.jsonl").read_bytes() == b""


def test_benchmark_inlines_expect_snapshot_and_reference_stats(tmp_path):
    runs = tmp_path / "runs"
    for verdict in ("PASS", "FAIL", "UNVERIFIED"):
        write_run(runs, verdict, make_traj(verdict, verdict, task_id="box-task"))
    tasks = tmp_path / "tasks"
    task_dir = tasks / "box-task"
    task_dir.mkdir(parents=True)
    (task_dir / "task.json").write_text(json.dumps({"task_id": "box-task", "title": "Box", "scenario": "cad", "instruction": "Build a box", "language": "en", "tags": ["stl"]}), encoding="utf-8")
    expect = {"checks": [{"type": "file_exists", "path": "box.stl"}]}
    (task_dir / "expect.json").write_text(json.dumps(expect), encoding="utf-8")
    (task_dir / "snapshot.manifest.json").write_text('{"snapshot_sha256":"snapshot-hash"}', encoding="utf-8")
    output = tmp_path / "out"
    manifest = export_runs([str(runs)], str(output), formats=("benchmark",), tasks_roots=[str(tasks)])
    records = read_jsonl(output / "benchmark.jsonl")
    assert manifest["counts"]["benchmark_tasks"] == 1
    assert records[0]["expect"] == expect
    assert records[0]["snapshot_sha256"] == "snapshot-hash"
    assert records[0]["reference_stats"] == {"num_pass": 1, "num_fail": 1, "num_unverified": 1}
    assert "\\" not in records[0]["task_path"]


def test_empty_export_still_writes_empty_jsonl_and_truthful_card(tmp_path):
    output = tmp_path / "out"
    manifest = export_runs([], str(output))
    assert manifest["counts"]["sft_records"] == 0
    for name in ("sft.jsonl", "dpo.jsonl", "benchmark.jsonl"):
        assert (output / name).read_bytes() == b""
    card = (output / "dataset_card.md").read_text(encoding="utf-8")
    assert "continuations" in card
    assert "does not invent" in card
    assert "CC-BY-4.0" in card and "MIT" in card
    assert "| Trajectories scanned | 0 |" in card
    assert (output / "export_manifest.json").is_file()
