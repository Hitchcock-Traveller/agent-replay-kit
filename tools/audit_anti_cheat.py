"""Audit recorded trajectories for ground-truth / out-of-workspace leakage.

Checks every recorded tool call's arguments for references to:
  - ground-truth artifacts outside workspace (expect.json, checks/, solutions/,
    expected_meta.json, solve_correct.py, sidecar answer files)
  - parent-directory path traversal ('../' or '..\\' string literals)

Usage:
  python tools/audit_anti_cheat.py [--input DIR_OR_GLOB ...] [--out runs/anti_cheat_audit.json]

Note on scope: this audits recorded tool-call arguments (what the agent asked its
tools to read/write/execute). It is a static provenance check, not an OS sandbox.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

GROUND_TRUTH_RE = re.compile(
    r"expected_meta|expect\.json|[/\\]checks[/\\]|['\"(]checks[/\\]|[/\\]solutions[/\\]|['\"(]solutions[/\\]|solve_correct(?:\.py)?|scenarios[/\\]|[/\\]scenarios",
    re.IGNORECASE,
)
PARENT_TRAVERSAL_RE = re.compile(r"\.\.[\\/]|parents\s*\[")


def find_trajectories(inputs: list[str]) -> list[Path]:
    found: set[Path] = set()
    for item in inputs:
        p = Path(item)
        if p.is_dir():
            for fp in p.rglob("trajectory.json"):
                if "runs/_work" in str(fp).replace("\\", "/"):
                    continue
                found.add(fp.resolve())
        elif p.is_file() and p.name == "trajectory.json":
            found.add(p.resolve())
        else:
            for fp in sorted(p.parent.glob(p.name)):
                if fp.is_file() and fp.name == "trajectory.json":
                    found.add(fp.resolve())
    return sorted(found, key=str)


def audit_file(fp: Path) -> dict:
    tj = json.loads(fp.read_text(encoding="utf-8"))
    verdict = (tj.get("outcome") or {}).get("verdict")
    hits = []
    for s in tj.get("steps", []):
        args = s.get("arguments") or {}
        if not isinstance(args, dict):
            args = {"value": args}
        for key, val in args.items():
            text = val if isinstance(val, str) else json.dumps(val, ensure_ascii=False)
            for m in GROUND_TRUTH_RE.finditer(text):
                hits.append({"step_index": s.get("step_index"), "kind": "ground_truth_ref", "context": text[max(0, m.start()-20):m.end()+30]})
            for m in PARENT_TRAVERSAL_RE.finditer(text):
                hits.append({"step_index": s.get("step_index"), "kind": "parent_traversal", "context": text[max(0, m.start()-10):m.end()+30]})
    return {
        "trajectory": str(fp.relative_to(ROOT).as_posix()) if str(fp).startswith(str(ROOT)) else str(fp),
        "task_id": (tj.get("task") or {}).get("task_id"),
        "verdict": verdict,
        "policy": ((tj.get("run") or {}).get("agent") or {}).get("policy"),
        "violation_count": len(hits),
        "clean": len(hits) == 0,
        "hits": hits[:20],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", action="append", default=None)
    parser.add_argument("--out", default="runs/anti_cheat_audit.json")
    args = parser.parse_args()
    inputs = args.input or [str(ROOT / "runs" / "track_c")]
    files = find_trajectories(inputs)
    results = [audit_file(fp) for fp in files]
    pass_results = [r for r in results if r["verdict"] == "PASS"]
    summary = {
        "trajectories_checked": len(results),
        "pass_trajectories_checked": len(pass_results),
        "pass_trajectories_clean": sum(1 for r in pass_results if r["clean"]),
        "trajectories_with_flags": sum(1 for r in results if not r["clean"]),
        "pass_with_ground_truth_flags": sum(1 for r in pass_results if not r["clean"]),
        "all_clean": all(r["clean"] for r in results),
        "details": results,
    }
    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = ROOT / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("ANTI_CHEAT_AUDIT " + json.dumps({k: v for k, v in summary.items() if k != "details"}, ensure_ascii=False))
    return 0 if summary["pass_with_ground_truth_flags"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
