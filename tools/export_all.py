"""Produce cleanly separated training vs reference-fixture exports.

Outputs:
  results/dataset/                  -> LLM training data ONLY for sft/dpo (source_group=llm_rollout)
                                       + executable benchmark.jsonl for all tasks.
  results/reference_fixtures/       -> deterministic reference-policy harness fixtures
                                       (sft.jsonl deduplicated per (task_id, policy), dpo.jsonl),
                                       explicitly labeled for harness self-test, NOT training data.

If there are 0 LLM rollouts (e.g. pure offline `reproduce.py` without --with-llm),
results/dataset/sft.jsonl and dpo.jsonl are written empty and export_manifest.json reports
sft_records=0 / dpo_pairs=0 honestly (never padded with reference scripts).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agent_replay_kit.exporter import export_runs


def find_inputs() -> list[str]:
    inputs = []
    for rel in ("runs/track_b", "runs/track_c"):
        p = ROOT / rel
        if p.is_dir():
            inputs.append(str(p))
    return inputs


def find_task_roots() -> list[str]:
    roots = []
    for scenario in sorted((ROOT / "scenarios").iterdir()):
        tdir = scenario / "tasks"
        if tdir.is_dir():
            roots.append(str(tdir))
    examples_task = ROOT / "examples" / "quickstart"
    return roots


def main() -> int:
    inputs = find_inputs()
    tasks_roots = find_task_roots()
    llm_manifest = export_runs(
        inputs=inputs,
        out_dir=str(ROOT / "results" / "dataset"),
        formats=("sft", "dpo", "benchmark"),
        tasks_roots=tasks_roots,
        source_group="llm_rollout",
        dedupe_policies=False,
    )
    ref_manifest = export_runs(
        inputs=inputs,
        out_dir=str(ROOT / "results" / "reference_fixtures"),
        formats=("sft", "dpo"),
        tasks_roots=None,
        source_group="reference",
        dedupe_policies=True,
    )
    # Append clear purpose banners to the generated data cards.
    ds_card = ROOT / "results" / "dataset" / "dataset_card.md"
    banner = (
        "\n\n> **Composition note**: `sft.jsonl` and `dpo.jsonl` in this directory contain ONLY live LLM rollouts "
        "(`source_group=llm_rollout`, PASS-only SFT and PASS-vs-FAIL DPO with recorded rollout prompts). "
        "If empty (0 records), no qualifying LLM PASS/DPO rollouts were present — nothing is padded with scripted runs. "
        "`benchmark.jsonl` lists task definitions (`expect` field contains reference answers — never show to an agent).\n"
    )
    ds_card.write_text(ds_card.read_text(encoding="utf-8") + banner, encoding="utf-8", newline="\n")

    rf_card = ROOT / "results" / "reference_fixtures" / "dataset_card.md"
    rf_banner = (
        "\n\n> **PURPOSE WARNING — harness self-test fixtures, NOT training data**: records in this folder were produced "
        "by deterministic reference scripts (`solutions/solve_correct.py` and `solutions/solve_faulty_*.py`), deduplicated "
        "per `(task_id, policy)`. Assistant tool calls invoke reference script paths, so training a general model on these "
        "would teach script-name shortcuts. Use them to test `agent-replay-kit` reset/verify/export plumbing only.\n"
    )
    rf_card.write_text(rf_card.read_text(encoding="utf-8") + rf_banner, encoding="utf-8", newline="\n")

    summary = {
        "llm_training": llm_manifest["counts"],
        "reference_fixtures": ref_manifest["counts"],
        "inputs": len(inputs),
        "task_roots": len(tasks_roots),
    }
    (ROOT / "runs" / "export_all_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("EXPORT_ALL_OK " + json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
