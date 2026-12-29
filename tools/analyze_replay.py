"""Analyze Track A replay outcomes per tool from the replayed trajectory files on disk.

Reads runs/track_a_replay/replay_*/trajectory.json (real outputs produced by `ark replay`)
and writes runs/track_a_replay_analysis.json. Pure measurement, no fabricated values.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    base = ROOT / "runs" / "track_a_replay"
    per_tool = defaultdict(lambda: {"re_executed": 0, "match_true": 0, "match_false": 0,
                                    "simulated": 0, "skipped_unsafe": 0})
    mismatch_samples = []
    for fp in sorted(base.glob("replay_*/trajectory.json")):
        traj = json.loads(fp.read_text(encoding="utf-8"))
        for s in traj.get("steps", []):
            rep = s.get("replay") or {}
            st = rep.get("status")
            tn = s.get("tool_name", "unknown")
            d = per_tool[tn]
            if st == "re_executed":
                d["re_executed"] += 1
                fm = rep.get("feedback_match")
                if fm is True:
                    d["match_true"] += 1
                elif fm is False:
                    d["match_false"] += 1
                    if len(mismatch_samples) < 30:
                        args = s.get("arguments") or {}
                        # Aggregate metadata only — NEVER store raw command text or tool output from private logs.
                        mismatch_samples.append({
                            "replay_dir": fp.parent.name,
                            "tool_name": tn,
                            "replay_ok": (s.get("feedback") or {}).get("ok"),
                            "argument_keys": sorted(str(k) for k in args.keys()) if isinstance(args, dict) else [],
                        })
            elif st == "simulated_from_log":
                d["simulated"] += 1
            elif st == "skipped_unsafe":
                d["skipped_unsafe"] += 1

    out = {
        "per_tool": {k: dict(v) for k, v in sorted(per_tool.items(), key=lambda kv: -kv[1]["re_executed"])},
        "mismatch_samples": mismatch_samples,
    }
    p = ROOT / "runs" / "track_a_replay_analysis.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    for k, v in out["per_tool"].items():
        ev = v["match_true"] + v["match_false"]
        rate = (v["match_true"] / ev) if ev else None
        print(f"tool={k:16s} re_executed={v['re_executed']:4d} match_true={v['match_true']:4d} match_false={v['match_false']:4d} rate={rate if rate is None else round(rate,4)} simulated={v['simulated']} skipped={v['skipped_unsafe']}")
    print("aggregate-only mismatch samples (keys only, no command/output text):")
    for m in mismatch_samples[:5]:
        print(" ", json.dumps(m, ensure_ascii=False)[:160])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
