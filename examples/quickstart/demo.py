"""Cross-platform 30-second quickstart demo for agent-replay-kit.

Runs reset -> record -> verify -> export on three cases:
  1. correct policy  -> PASS (exit 0)
  2. faulty policy   -> FAIL (exit 1) even though its command exited 0
  3. no sidecar      -> UNVERIFIED (exit 2)
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
TASK = HERE / "task"


def run_ark(args: list[str]) -> tuple[int, str, str]:
    p = subprocess.run(
        [sys.executable, "-m", "agent_replay_kit", *args],
        cwd=str(REPO),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    return p.returncode, p.stdout, p.stderr


def main() -> int:
    base_out = REPO / "runs" / "quickstart"
    base_ws = REPO / "runs" / "_work" / "quickstart_ws"
    base_out.mkdir(parents=True, exist_ok=True)

    cases = [
        ("correct", "solve_good.py", False),
        ("faulty_no_valid_filter", "solve_bad.py", False),
        ("no_sidecar_control", "solve_good.py", True),
    ]
    rows = []
    for label, script, no_sidecar in cases:
        run_dir = base_out / label
        rc_r, out_r, err_r = run_ark([
            "reset", "--task", str(TASK), "--workspace", str(base_ws),
        ])
        if rc_r != 0:
            print(err_r)
            return rc_r
        rc_rec, out_rec, err_rec = run_ark([
            "record", "--task", str(TASK), "--workspace", str(base_ws),
            "--out", str(run_dir), "--no-reset", "--agent-policy", label,
            "--", sys.executable, str(HERE / script),
        ])
        v_args = [
            "verify", "--task", str(TASK), "--workspace", str(base_ws),
            "--trajectory", str(run_dir / "trajectory.json"),
            "--out", str(run_dir / "verification_report.json"),
        ]
        if no_sidecar:
            v_args.append("--no-sidecar")
        rc_v, out_v, err_v = run_ark(v_args)
        rep_path = run_dir / "verification_report.json"
        rep = json.loads(rep_path.read_text(encoding="utf-8")) if rep_path.is_file() else {}
        rows.append((label, rep.get("verdict", "ERROR"), rc_v, rep.get("checks_passed", 0), rep.get("checks_total", 0), run_dir))

    exp_dir = REPO / "runs" / "quickstart_export"
    rc_e, out_e, err_e = run_ark([
        "export", "--input", str(base_out), "--out", str(exp_dir),
        "--format", "all", "--tasks-root", str(HERE),
    ])
    manifest = {}
    if (exp_dir / "export_manifest.json").is_file():
        manifest = json.loads((exp_dir / "export_manifest.json").read_text(encoding="utf-8"))

    print("=== agent-replay-kit quickstart (real CLI runs) ===")
    print(f"{'case':24s} {'verdict':12s} {'exit':>4s} {'checks':>8s}")
    for label, verdict, code, cp, ct, _ in rows:
        print(f"{label:24s} {verdict:12s} {code:4d} {cp:3d}/{ct:<4d}")
    print("export counts:", json.dumps(manifest.get("counts", {}), ensure_ascii=False))
    print("export dir:", exp_dir)

    verdicts = {label: v for label, v, *_ in rows}
    expected = {"correct": "PASS", "faulty_no_valid_filter": "FAIL", "no_sidecar_control": "UNVERIFIED"}
    ok = (verdicts == expected) and (manifest.get("counts", {}).get("sft_records") == 1)
    print("QUICKSTART_STATUS=" + ("OK" if ok else "MISMATCH"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
