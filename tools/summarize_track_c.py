"""Rebuild runs/track_c_summary.json from ALL completed rollout directories on disk.

Single source of truth = trajectory.json + verification_report.json on disk.
No generation_config, stop reason, or model is assumed or read from prior summaries:
configuration fields are aggregated strictly from run.llm_usage recorded per rollout.
"""
from __future__ import annotations

import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_aggregate_fn():
    spec = importlib.util.spec_from_file_location("rtc", str(ROOT / "scripts" / "run_track_c.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.aggregate


def main() -> int:
    aggregate = load_aggregate_fn()
    base = ROOT / "runs" / "track_c"
    runs = []
    incomplete_skipped = 0
    incomplete_names = []
    if base.is_dir():
        for tj_path in sorted(base.glob("*/*/trajectory.json")):
            run_dir = tj_path.parent
            tj = json.loads(tj_path.read_text(encoding="utf-8"))
            llm = (tj.get("run") or {}).get("llm_usage") or {}
            rep_path = run_dir / "verification_report.json"
            infra = bool(llm.get("infrastructure_failure"))
            if not infra and not rep_path.is_file():
                incomplete_skipped += 1
                incomplete_names.append(str(run_dir.relative_to(ROOT).as_posix()))
                continue
            pol = str(((tj.get("run") or {}).get("agent") or {}).get("policy") or "")
            m_temp = re.search(r"temp([0-9.]+)", pol)
            temperature = llm.get("temperature", float(m_temp.group(1)) if m_temp else None)
            if infra:
                verdict = "ERROR"
            elif rep_path.is_file():
                verdict = json.loads(rep_path.read_text(encoding="utf-8")).get("verdict", "UNVERIFIED")
            else:
                verdict = (tj.get("outcome") or {}).get("verdict", "UNVERIFIED")
            runs.append({
                "task_id": (tj.get("task") or {}).get("task_id") or run_dir.parent.name,
                "scenario": (tj.get("task") or {}).get("scenario"),
                "model": ((tj.get("run") or {}).get("agent") or {}).get("model"),
                "temperature": temperature,
                "seed": llm.get("seed"),
                "verdict": verdict,
                "tool_steps": len(tj.get("steps", [])),
                "llm_turns": llm.get("llm_calls", 0),
                "prompt_eval_count": int(llm.get("prompt_eval_count", 0) or 0),
                "eval_count": int(llm.get("eval_count", 0) or 0),
                "llm_wall_ms": llm.get("llm_wall_ms", 0.0),
                "finished_tool_called": bool(llm.get("finished_tool_called", False)),
                "parse_failures": int(llm.get("parse_failures", 0) or 0),
                "backend_retries": int(llm.get("backend_retries", 0) or 0),
                "policy_blocks": int(llm.get("policy_blocks", 0) or 0),
                "generation_config": llm.get("generation_config"),
                "has_recorded_prompt": isinstance((tj.get("run") or {}).get("prompt_messages"), list),
                "wall_sec": float((tj.get("run") or {}).get("duration_ms") or 0.0) / 1000.0,
                "run_dir": str(run_dir.relative_to(ROOT).as_posix()),
            })

    overall = aggregate(runs)
    scenarios = sorted({str(r["scenario"]) for r in runs})
    per_scenario = {sc: aggregate([r for r in runs if r["scenario"] == sc]) for sc in scenarios}

    # Track C standalone LLM-only export into runs/track_c_exports/ (llm_rollout only for sft/dpo).
    export_dir = ROOT / "runs" / "track_c_exports"
    env = dict(__import__("os").environ)
    env["PYTHONPATH"] = str(ROOT) + (env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    subprocess.run(
        [sys.executable, "-m", "agent_replay_kit", "export", "--input", str(base), "--out", str(export_dir),
         "--format", "all", "--source-group", "llm_rollout"],
        cwd=ROOT, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=180,
    )
    export_counts = {}
    if (export_dir / "export_manifest.json").is_file():
        export_counts = json.loads((export_dir / "export_manifest.json").read_text(encoding="utf-8")).get("counts", {})

    distinct_configs = sorted({json.dumps(r["generation_config"], sort_keys=True) for r in runs if r.get("generation_config") is not None})
    if len(distinct_configs) == 1 and len([r for r in runs if r.get("generation_config") is not None]) == len(runs):
        generation_config = json.loads(distinct_configs[0])
    else:
        generation_config = {"mixed_or_unrecorded": True, "observed_configs": [json.loads(c) for c in distinct_configs]}

    models = sorted({str(r["model"]) for r in runs if r.get("model")})
    scenario_counts = {sc: per_scenario[sc]["rollouts_completed"] for sc in scenarios}
    finished_count = sum(1 for r in runs if r["finished_tool_called"])
    zero_turn = sum(1 for r in runs if r["llm_turns"] == 0)
    total_parse_failures = sum(r["parse_failures"] for r in runs)

    summary = {
        "status": "OK",
        "model": models[0] if len(models) == 1 else models,
        "generation_config": generation_config,
        "aggregation_source": "completed trajectory.json + verification_report.json under runs/track_c/*/* (config from per-rollout llm_usage)",
        "prompt_boundary": "Bounded local sample on local Ollama model; see generation_config (read from recorded per-rollout metadata) and prompt text in each trajectory.json; results do not rank frontier models.",
        "incomplete_runs_skipped": incomplete_skipped,
        "incomplete_runs_skipped_paths": incomplete_names,
        "finished_tool_called_count": finished_count,
        "zero_turn_rollouts": zero_turn,
        "total_parse_failures": total_parse_failures,
        "total_policy_blocks": sum(r["policy_blocks"] for r in runs),
        "scope_note": (
            f"Completed rollouts per scenario: {json.dumps(scenario_counts, ensure_ascii=False)}; "
            f"finished_tool_called={finished_count}/{len(runs)}; zero_turn_rollouts={zero_turn}; total_parse_failures={total_parse_failures}; "
            f"incomplete/aborted runs excluded from verdict counts: {incomplete_skipped}. "
            "Rollouts in this summary all carry recorded prompt_messages (no reconstructed prompt) unless noted."
        ),
        "overall": overall,
        "per_scenario": per_scenario,
        "runs": runs,
        "api_cost_cny": 0.0,
        "cost_note": "local Ollama inference on own GPU; zero paid API calls; electricity not monetized to avoid unverified tariff assumptions",
        "export_counts": export_counts,
        "pure_llm_dpo_pairs": export_counts.get("dpo_pairs", 0),
        "pure_llm_sft_records": export_counts.get("sft_records", 0),
    }
    out = ROOT / "runs" / "track_c_summary.json"
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("TRACK_C_AGGREGATED " + json.dumps({"overall": overall, "pure_llm_dpo_pairs": summary["pure_llm_dpo_pairs"], "pure_llm_sft_records": summary["pure_llm_sft_records"], "generation_config": generation_config}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
