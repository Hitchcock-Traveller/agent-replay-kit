"""Tests for top-level tool_input fingerprint pairing and naive-FIFO mispair metric."""
from __future__ import annotations

import json
from pathlib import Path

from agent_replay_kit.transcript import normalize_transcript_file, scan_corpus


def test_interleaved_same_tool_results_matched_by_tool_input_fingerprint(tmp_path: Path) -> None:
    """read(A), read(B), result(B), result(A): naive FIFO would swap A/B."""
    f = tmp_path / "interleaved.jsonl"
    rows = [
        {"type": "tool_use", "timestamp": "2026-12-29T00:00:00Z", "tool_name": "read",
         "tool_input": {"filePath": "A.txt"}},
        {"type": "tool_use", "timestamp": "2026-12-29T00:00:01Z", "tool_name": "read",
         "tool_input": {"filePath": "B.txt"}},
        {"type": "tool_result", "timestamp": "2026-12-29T00:00:02Z", "tool_name": "read",
         "tool_input": {"filePath": "B.txt"}, "tool_output": {"output": "content of B"}},
        {"type": "tool_result", "timestamp": "2026-12-29T00:00:03Z", "tool_name": "read",
         "tool_input": {"filePath": "A.txt"}, "tool_output": {"output": "content of A"}},
    ]
    f.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    traj = normalize_transcript_file(str(f), redact=False, rebase_prefixes=["${WORKSPACE}"])
    assert traj["run"]["source"]["fingerprint_pairs"] == 2
    assert traj["run"]["source"]["queue_fallback_pairs"] == 0
    steps = [s for s in traj["steps"] if s["feedback"]["status"] != "orphan_result"]
    assert len(steps) == 2
    assert steps[0]["arguments"]["filePath"].endswith("A.txt")
    assert steps[0]["result"]["content"] == "content of A"
    assert steps[1]["arguments"]["filePath"].endswith("B.txt")
    assert steps[1]["result"]["content"] == "content of B"


def test_scan_corpus_reports_naive_fifo_mispairings(tmp_path: Path) -> None:
    d = tmp_path / "corpus"
    d.mkdir()
    rows = [
        {"type": "tool_use", "timestamp": "2026-12-29T00:00:00Z", "tool_name": "bash",
         "tool_input": {"command": "echo first"}},
        {"type": "tool_use", "timestamp": "2026-12-29T00:00:01Z", "tool_name": "bash",
         "tool_input": {"command": "echo second"}},
        {"type": "tool_result", "timestamp": "2026-12-29T00:00:02Z", "tool_name": "bash",
         "tool_input": {"command": "echo second"}, "tool_output": {"output": "second"}},
        {"type": "tool_result", "timestamp": "2026-12-29T00:00:03Z", "tool_name": "bash",
         "tool_input": {"command": "echo first"}, "tool_output": {"output": "first"}},
    ]
    (d / "s1.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    stats = scan_corpus(str(d))
    assert stats["tool_result_records"] == 2
    assert stats["paired_total"] == 2
    assert stats["orphan_tool_results"] == 0
    assert stats["unpaired_tool_use"] == 0
    assert stats["fingerprint_pairs"] == 2
    # Both results would be attached to the wrong bash call under naive FIFO.
    assert stats["naive_fifo_mispairings"] == 2
    assert stats["naive_fifo_mispair_rate"] == 1.0
