"""Regression tests for findings from cross-family review (oracle U-20261229-12)."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

from agent_replay_kit.exporter import (
    export_runs,
    trajectory_to_sft_messages,
    validate_sft_messages,
)
from agent_replay_kit.recorder import record_command
from agent_replay_kit.replay import replay_trajectory
from agent_replay_kit.transcript import normalize_transcript_file, redact_text
from agent_replay_kit.verify import verify_workspace
from agent_replay_kit.workspace import reset_workspace, snapshot_workspace


# ---------- H5: redaction of env-prefixed keys, JWT, hf_, AIza ----------


def test_redact_env_prefixed_credentials_and_idempotency():
    # Key-shaped values are assembled at runtime via concatenation so source files never
    # contain contiguous secret-shaped literals (prevents GitHub Secret Scanning false alarms).
    fake_jwt = "eyJ" + "hbGciOiJIUzI1NiJ9." + "eyJzdWIiOiIxIn0." + "abcdefghijk12345"
    fake_google = "AI" + "zaSyA" + "1234567890" + "abcdefghijklmnopqrstuv"
    assert len(fake_google) == 39  # exact Google key length exercised at runtime
    fake_aws_secret = "syntheticSecretValue9876543210"
    samples = [
        'ZHIPU_PLAN_API_KEY=9f8e7d6c5b4a3b2c1d',
        'export MINIMAX_API_KEY="' + fake_jwt + '"',
        "HF_TOKEN=" + "hf_" + "abcdefghijklmnopqrstuvwx",
        'AWS_SECRET_ACCESS_KEY="' + fake_aws_secret + '"',
        "KIMI_CODING_API_KEY = sk-abcdefghij1234567890",
        "x-api-key: abcdefghijkl123456",
        "password = 'hunter2secretpass'",
        "google_key = " + fake_google,
    ]
    for s in samples:
        red, cnt = redact_text(s)
        assert cnt >= 1, f"not redacted: {s} -> {red}"
        assert "[REDACTED_SECRET]" in red
        assert "9f8e7d6c5b4a3b2c1d" not in red
        assert fake_aws_secret not in red
        assert fake_google not in red
        red2, cnt2 = redact_text(red)
        assert cnt2 == 0 and red2 == red, f"not idempotent: {red} -> {red2}"


def test_redact_standalone_jwt_and_hf_token():
    fake_jwt = "eyJ" + "hbGciOiJIUzI1NiJ9." + "eyJzdWIiOiIxIn0." + "SflKxwRJSMeKKF2QT4"
    fake_hf = "hf_" + "AbCdEfGhIjKlMnOpQrStUvWx"
    red, cnt = redact_text("use token " + fake_jwt + " and " + fake_hf)
    assert cnt == 2
    assert fake_jwt not in red and fake_hf not in red and "eyJ" not in red and "hf_" not in red


# ---------- M1: fingerprint matching when result lacks tool_name ----------


def test_fingerprint_match_result_without_tool_name(tmp_path: Path):
    f = tmp_path / "s.jsonl"
    rows = [
        {"type": "tool_use", "timestamp": "2026-12-29T00:00:00Z", "tool_name": "read", "tool_input": {"filePath": "a.txt"}},
        {"type": "tool_result", "timestamp": "2026-12-29T00:00:01Z", "tool_input": {"filePath": "a.txt"}, "tool_output": {"output": "hello"}},
    ]
    f.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    traj = normalize_transcript_file(str(f), redact=False)
    assert traj["run"]["source"]["fingerprint_pairs"] == 1
    assert traj["run"]["source"]["orphan_results"] == 0
    non_orphan = [s for s in traj["steps"] if s["feedback"]["status"] != "orphan_result"]
    assert len(non_orphan) == 1 and non_orphan[0]["result"]["content"] == "hello"


# ---------- H3: real NTFS junction must never be descended into or have target deleted ----------


@pytest.mark.skipif(os.name != "nt", reason="NTFS junction test on Windows only")
def test_reset_never_follows_ntfs_junction_into_external_target(tmp_path: Path):
    import _winapi

    external = tmp_path / "external_target"
    external.mkdir()
    (external / "precious_keep_me.txt").write_text("DO NOT DELETE", encoding="utf-8")
    (external / "sub").mkdir()
    (external / "sub" / "nested.txt").write_text("NESTED", encoding="utf-8")

    src = tmp_path / "task_src"
    src.mkdir()
    (src / "initial.txt").write_text("fresh snapshot", encoding="utf-8")
    task = tmp_path / "task"
    snapshot_workspace(src, task)

    ws = tmp_path / "ws"
    reset_workspace(task, ws)
    # Put extra files inside ARK workspace AND an NTFS junction pointing to external dir
    (ws / "junk").mkdir()
    (ws / "junk" / "old.txt").write_text("old", encoding="utf-8")
    junction = ws / "link_to_outside"
    _winapi.CreateJunction(str(external), str(junction))
    assert junction.exists()

    reset_workspace(task, ws)  # should clean ws without touching external target

    assert (external / "precious_keep_me.txt").read_text(encoding="utf-8") == "DO NOT DELETE"
    assert (external / "sub" / "nested.txt").read_text(encoding="utf-8") == "NESTED"
    assert not junction.exists()
    assert (ws / "initial.txt").read_text(encoding="utf-8") == "fresh snapshot"


# ---------- H2: record / replay must not wipe non-ARK directories by default ----------


def _make_task(tmp_path: Path) -> Path:
    src = tmp_path / "src"
    src.mkdir()
    (src / "a.txt").write_text("snapshot-content", encoding="utf-8")
    task = tmp_path / "task"
    snapshot_workspace(src, task)
    return task


def test_record_refuses_unmarked_non_empty_workspace_by_default(tmp_path: Path):
    task = _make_task(tmp_path)
    ws = tmp_path / "precious_project"
    ws.mkdir()
    (ws / "precious.txt").write_text("keep me", encoding="utf-8")

    with pytest.raises(ValueError):
        record_command(task, ws, tmp_path / "run_refused", [sys.executable, "-c", "print(1)"])
    assert (ws / "precious.txt").read_text(encoding="utf-8") == "keep me"

    # Explicit opt-in flag works:
    traj, code = record_command(
        task, ws, tmp_path / "run_forced", [sys.executable, "-c", "print(1)"], force_non_ark_dir=True
    )
    assert code == 0
    assert not (ws / "precious.txt").exists()


def test_replay_refuses_unmarked_non_empty_workspace_by_default(tmp_path: Path):
    task = _make_task(tmp_path)
    ws = tmp_path / "precious_replay"
    ws.mkdir()
    (ws / "keep.txt").write_text("keep", encoding="utf-8")
    from agent_replay_kit.recorder import Recorder

    with Recorder(ws, tmp_path / "seed_out", task={"task_id": "seed"}) as rec:
        rec.tool_call("write", {"filePath": "out/x.txt", "content": "hi"}, func=lambda: (ws / "out").mkdir(exist_ok=True) or (ws / "out" / "x.txt").write_text("hi") or "ok")
        traj = rec.finalize()

    with pytest.raises(ValueError):
        replay_trajectory(traj, str(task), str(ws), str(tmp_path / "replay_out"))
    assert (ws / "keep.txt").read_text(encoding="utf-8") == "keep"


# ---------- M6: snapshot stale removal + tamper hash pin ----------


def test_snapshot_clears_stale_files_and_reset_verifies_pin(tmp_path: Path):
    src = tmp_path / "s"
    src.mkdir()
    (src / "keep.txt").write_text("1", encoding="utf-8")
    (src / "stale.txt").write_text("old", encoding="utf-8")
    task = tmp_path / "t"
    snapshot_workspace(src, task)
    assert (task / "snapshot" / "stale.txt").exists()

    (src / "stale.txt").unlink()
    snapshot_workspace(src, task)
    assert not (task / "snapshot" / "stale.txt").exists()

    # Tamper snapshot content without updating manifest -> reset must refuse BEFORE wiping ws.
    ws = tmp_path / "ws"
    reset_workspace(task, ws)
    (task / "snapshot" / "keep.txt").write_text("TAMPERED", encoding="utf-8")
    with pytest.raises(ValueError, match="snapshot integrity mismatch"):
        reset_workspace(task, ws)
    assert (ws / "keep.txt").read_text(encoding="utf-8") == "1"


# ---------- M2: verify BOM sidecar, unsupported check types, unresolved vs fail ----------


def test_verify_utf8_bom_sidecar_passes(tmp_path: Path):
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "out.txt").write_text("answer 42", encoding="utf-8")
    task = tmp_path / "task"
    task.mkdir()
    (task / "task.json").write_text(json.dumps({"task_id": "bom_task"}), encoding="utf-8")
    payload = {"version": "1.0", "checks": [{"type": "text_contains", "path": "out.txt", "pattern": "answer 42"}]}
    (task / "expect.json").write_bytes(b"\xef\xbb\xbf" + json.dumps(payload).encode("utf-8"))
    report, code = verify_workspace(task, ws)
    assert code == 0 and report["verdict"] == "PASS"


def test_verify_unsupported_check_type_is_unverified_not_fail(tmp_path: Path):
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "out.txt").write_text("answer 42", encoding="utf-8")
    task = tmp_path / "task"
    task.mkdir()
    (task / "task.json").write_text(json.dumps({"task_id": "unsupported_task"}), encoding="utf-8")
    payload = {
        "checks": [
            {"type": "text_contains", "path": "out.txt", "pattern": "answer 42"},
            {"type": "future_ml_judge", "prompt": "is it good?"},
        ]
    }
    (task / "expect.json").write_text(json.dumps(payload), encoding="utf-8")
    report, code = verify_workspace(task, ws)
    assert code == 2 and report["verdict"] == "UNVERIFIED"

    # A definite failing check still yields FAIL (1) even alongside unresolved checks.
    payload["checks"][0]["pattern"] = "WRONG_PATTERN"
    (task / "expect.json").write_text(json.dumps(payload), encoding="utf-8")
    report, code = verify_workspace(task, ws)
    assert code == 1 and report["verdict"] == "FAIL"


# ---------- H1 / M3 / M4: exporter prompt fidelity, source_group, dedupe, robustness ----------


def _step(i: int, tool="write", args=None):
    return {
        "step_index": i,
        "tool_name": tool,
        "tool_call_id": f"call_{i}",
        "arguments": args if args is not None else {"path": "out/a.txt", "content": "x"},
        "result": {"content": "ok", "sha256": "ab", "truncated": False, "original_bytes": 2},
        "feedback": {"exit_code": 0, "ok": True, "status": "ok", "error_type": None},
        "artifacts": {"created": [], "modified": [], "deleted": []},
        "replay": {"status": None, "feedback_match": None},
    }


def _traj(tid: str, verdict: str, policy: str, framework: str = "ollama-local", instruction="Solve it", with_prompt=False, steps=None):
    code = {"PASS": 0, "FAIL": 1, "UNVERIFIED": 2}[verdict]
    run = {
        "run_id": tid,
        "started_at": "2026-12-29T00:00:00Z",
        "ended_at": "2026-12-29T00:00:01Z",
        "duration_ms": 10.0,
        "agent": {"framework": framework, "model": "m", "policy": policy},
        "environment": {"os": "win32", "python_version": "3.12", "machine": "amd64"},
        "source": {"kind": "live", "source_file_sha256": None, "redactions_applied": 0, "path_rebases": 0, "re_executed_steps": 0, "simulated_steps": 0, "skipped_unsafe_steps": 0},
    }
    if with_prompt:
        run["prompt_messages"] = [
            {"role": "system", "content": "REAL_SYSTEM_PROMPT"},
            {"role": "user", "content": instruction + "\nREAL_TIPS_SUFFIX"},
        ]
    return {
        "schema_version": "ark.schema/v1",
        "trajectory_id": tid,
        "task": {"task_id": "task_x", "title": "T", "scenario": "test", "instruction": instruction, "language": "en", "tags": [], "snapshot_sha256": None},
        "run": run,
        "steps": steps if steps is not None else [_step(0)],
        "outcome": {"verdict": verdict, "exit_code": code, "checks_passed": 1 if code == 0 else 0, "checks_total": 1, "self_report_consistent": None, "verified_at": None},
        "provenance": {"license": "CC-BY-4.0", "collector": "agent-replay-kit", "deidentified": True, "synthetic_cot": False},
    }


def test_sft_uses_recorded_prompt_and_tags_source():
    t = _traj("t1", "PASS", "llm_rollout_temp0.2", with_prompt=True)
    msgs, meta = trajectory_to_sft_messages(t)
    assert msgs[0]["content"] == "REAL_SYSTEM_PROMPT"
    assert msgs[1]["content"].endswith("REAL_TIPS_SUFFIX")
    assert meta["prompt_source"] == "recorded_rollout_prompt"
    assert validate_sft_messages(msgs) == []

    t2 = _traj("t2", "PASS", "solve_correct", framework="ark-recorder", with_prompt=False)
    _, meta2 = trajectory_to_sft_messages(t2)
    assert meta2["prompt_source"] == "canonical_template"


def test_export_source_group_filter_dedupe_and_dpo_instruction_guard(tmp_path: Path):
    runs = tmp_path / "runs"
    trajs = [
        _traj("llm_pass_1", "PASS", "llm_rollout_temp0.2", with_prompt=True),
        _traj("llm_fail_1", "FAIL", "llm_rollout_temp0.8", with_prompt=True),
        # Three duplicate reference runs with same policy -> dedupe_policies collapses to 1 SFT
        _traj("ref_pass_1", "PASS", "correct", framework="ark-recorder"),
        _traj("ref_pass_2", "PASS", "correct", framework="ark-recorder"),
        _traj("ref_pass_3", "PASS", "correct", framework="ark-recorder"),
        _traj("ref_fail_1", "FAIL", "solve_faulty_a", framework="ark-recorder"),
        # Same task_id but DIFFERENT instruction in reference group? Put distinct task_id so no clash;
        # For instruction mismatch guard create two same task_id different instructions via direct call below.
    ]
    for i, t in enumerate(trajs):
        d = runs / f"r{i}"
        d.mkdir(parents=True)
        (d / "trajectory.json").write_text(json.dumps(t), encoding="utf-8")

    out_llm = tmp_path / "llm_export"
    m_llm = export_runs([str(runs)], str(out_llm), source_group="llm_rollout")
    assert m_llm["counts"]["sft_records"] == 1
    assert m_llm["counts"]["dpo_pairs"] == 1
    sft_line = json.loads((out_llm / "sft.jsonl").read_text(encoding="utf-8").strip())
    assert sft_line["meta"]["source_group"] == "llm_rollout"
    assert sft_line["meta"]["prompt_source"] == "recorded_rollout_prompt"
    assert sft_line["messages"][0]["content"] == "REAL_SYSTEM_PROMPT"

    out_ref = tmp_path / "ref_export"
    m_ref = export_runs([str(runs)], str(out_ref), source_group="reference", dedupe_policies=True)
    assert m_ref["counts"]["sft_records"] == 1  # 3 correct_k deduped to 1
    assert m_ref["counts"]["dpo_pairs"] == 1

    # DPO instruction mismatch guard: two trajectories sharing task_id in reference group but different instructions.
    other = _traj("other_task_id", "FAIL", "other_pol", framework="ark-recorder", instruction="DIFFERENT instruction")
    d = runs / "mismatch"
    d.mkdir()
    (d / "trajectory.json").write_text(json.dumps(other), encoding="utf-8")
    # Put PASS with instruction A and FAIL with instruction B under SAME task_id by custom single dir set:
    iso = tmp_path / "iso_runs"
    for name, t in [("a", _traj("pA", "PASS", "pol1", framework="ark-recorder", instruction="INSTR_A")),
                    ("b", _traj("pB", "FAIL", "pol2", framework="ark-recorder", instruction="INSTR_B"))]:
        sub = iso / name
        sub.mkdir(parents=True)
        (sub / "trajectory.json").write_text(json.dumps(t), encoding="utf-8")
    m_iso = export_runs([str(iso)], str(tmp_path / "iso_out"))
    assert m_iso["counts"]["dpo_pairs"] == 0
    assert m_iso["counts"]["dpo_skipped_instruction_mismatch"] == 1
