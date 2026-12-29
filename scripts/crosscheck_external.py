#!/usr/bin/env python3
"""Cross-check ARK STL geometry verdicts against local cad-delivery-gate."""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def environment():
    env = dict(os.environ)
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(ROOT) + (os.pathsep + existing if existing else "")
    env.update({"GIT_TERMINAL_PROMPT": "0", "GCM_INTERACTIVE": "never", "PYTHONIOENCODING": "utf-8", "PYTHONDONTWRITEBYTECODE": "1"})
    return env


def _strip_host_paths(obj):
    if isinstance(obj, dict):
        return {_strip_host_paths(key): _strip_host_paths(value) for key, value in obj.items()}
    if isinstance(obj, list):
        return [_strip_host_paths(value) for value in obj]
    if isinstance(obj, tuple):
        return [_strip_host_paths(value) for value in obj]
    if not isinstance(obj, str):
        return obj
    text = obj
    roots = {str(ROOT), str(ROOT).replace("\\", "/"), str(Path.home()), str(Path.home()).replace("\\", "/")}
    for source in sorted((item for item in roots if item), key=len, reverse=True):
        text = text.replace(source, "<LOCAL_ROOT>")
    text = re.sub(r"[A-Za-z]:[\\/]Users[\\/][^\\/\s\"']+", "<USER_HOME>", text)
    text = re.sub(r"(?<![A-Za-z0-9])/Users/[^/\s\"']+", "<USER_HOME>", text)
    return text


def dump_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(_strip_host_paths(value), ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    assert re.search(r"[A-Za-z]:[\\/]Users[\\/]", serialized) is None, "absolute Windows profile path in JSON output"
    assert re.search(r"(?<![A-Za-z0-9])/Users/", serialized) is None, "absolute macOS profile path in JSON output"
    path.write_text(serialized, encoding="utf-8")


def relative_name(path):
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return path.name


def matched_task(stl, task_entries):
    parts = set(stl.parts)
    for task_id, task_dir, geometry in task_entries:
        if task_id in parts or any(part.startswith(task_id + "_") for part in parts):
            return task_id, task_dir, geometry
    return None


def relative_difference(left, right):
    if abs(right) < 1e-12:
        return 0.0 if abs(left) < 1e-12 else 100.0
    return abs(left - right) / abs(right) * 100.0


def ark_only_summary(stl_files):
    summary = {
        "available": False,
        "stl_files_found": len(stl_files),
        "readable_stl_count": 0,
        "unreadable_stl_count": 0,
        "measurements": [],
        "unreadable_stl": [],
    }
    try:
        sys.path.insert(0, str(ROOT))
        from agent_replay_kit.stl_utils import measure_stl
    except (ImportError, FileNotFoundError) as exc:
        summary["reason"] = f"{type(exc).__name__}: ARK STL utilities unavailable"
        return summary
    summary["available"] = True
    for stl in stl_files:
        try:
            measurement = measure_stl(stl)
        except Exception:
            summary["unreadable_stl"].append(relative_name(stl))
            continue
        summary["measurements"].append({"stl": relative_name(stl), "measured": measurement})
    summary["readable_stl_count"] = len(summary["measurements"])
    summary["unreadable_stl_count"] = len(summary["unreadable_stl"])
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="runs/external_crosscheck.json")
    parser.add_argument("--no-external-gate", action="store_true", help="Skip delivery_gate.py and mesh_probe.py; write an ARK-only summary")
    args = parser.parse_args()
    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = ROOT / out_path
    stls = set()
    for name in ("track_b_ws", "track_c_ws"):
        root = ROOT / "runs" / "_work" / name
        if root.exists():
            stls.update(path.resolve() for path in root.rglob("part.stl"))
    if not stls and (ROOT / "runs").exists():
        stls.update(path.resolve() for path in (ROOT / "runs").rglob("part.stl"))
    stl_files = sorted(stls, key=lambda path: relative_name(path))

    gate_dir = Path.home() / ".agents" / "skills" / "cad-delivery-gate" / "scripts"
    gate_cli = gate_dir / "delivery_gate.py"
    mesh_probe_cli = gate_dir / "mesh_probe.py"

    def skip_gate(reason):
        summary = {
            "status": "SKIPPED_GATE_UNAVAILABLE",
            "reason": reason,
            "stl_files_checked": len(stl_files),
            "stl_ark_only_summary": ark_only_summary(stl_files),
        }
        dump_json(out_path, summary)
        print("EXTERNAL_CROSSCHECK " + json.dumps(_strip_host_paths(summary), ensure_ascii=False))
        return 0

    if args.no_external_gate:
        return skip_gate("external gate disabled by --no-external-gate")
    if os.environ.get("ARK_NO_EXTERNAL_GATE") == "1":
        return skip_gate("external gate disabled by ARK_NO_EXTERNAL_GATE=1")
    missing = [path.name for path in (gate_cli, mesh_probe_cli) if not path.is_file()]
    if missing:
        return skip_gate("external gate files unavailable: " + ", ".join(missing))
    if not stl_files:
        summary = {"status": "NO_STL_FOUND", "stl_files_checked": 0}
        dump_json(out_path, summary)
        print("EXTERNAL_CROSSCHECK " + json.dumps(summary))
        return 0

    sys.path.insert(0, str(gate_dir))
    try:
        import mesh_probe
    except (ImportError, FileNotFoundError) as exc:
        return skip_gate(f"mesh_probe import unavailable: {type(exc).__name__}")

    sys.path.insert(0, str(ROOT))
    from agent_replay_kit.stl_utils import measure_stl
    from agent_replay_kit.verify import verify_workspace

    task_entries = []
    for task_dir in sorted((ROOT / "scenarios" / "s2_cad_delivery" / "tasks").glob("*")):
        expect_path = task_dir / "expect.json"
        if not expect_path.exists():
            continue
        expect = json.loads(expect_path.read_text(encoding="utf-8"))
        geometry = next((check for check in expect.get("checks", []) if check.get("type") == "stl_geometry"), None)
        if geometry:
            task_entries.append((task_dir.name, task_dir, geometry))

    details = []
    exact_agreements = 0
    binary_agreements = 0
    max_volume_diff = 0.0
    raw_volume_diffs = []
    unreadable_files = []
    max_area_diff = 0.0
    topology_mismatches = 0
    for stl in stl_files:
        match = matched_task(stl, task_entries)
        detail = {"stl": relative_name(stl), "matched_with_expect": match is not None}
        if match is None:
            details.append(detail)
            continue
        task_id, task_dir, geometry = match
        detail["task_id"] = task_id
        try:
            ark_measurement = measure_stl(stl)
        except Exception:
            ark_measurement = None
        external = None
        try:
            external = mesh_probe.probe_mesh(stl)
        except Exception:
            external = None
        if ark_measurement is not None and external is not None:
            raw_meshprobe_volume_diff = relative_difference(float(ark_measurement["abs_volume_mm3"]), float(external.abs_volume_mm3))
            raw_volume_diffs.append(raw_meshprobe_volume_diff)
            area_diff = relative_difference(float(ark_measurement["area_mm2"]), float(external.surface_area_mm2))
            max_area_diff = max(max_area_diff, area_diff)
            topology_mismatch = []
            for key in ("boundary_edges", "non_manifold_edges"):
                if int(ark_measurement.get(key, -1)) != int(getattr(external, key)):
                    topology_mismatch.append({"field": key, "ark": ark_measurement.get(key), "mesh_probe": getattr(external, key)})
            topology_mismatches += len(topology_mismatch)
        else:
            raw_meshprobe_volume_diff = None
            area_diff = None
            topology_mismatch = []
            unreadable_files.append(relative_name(stl))
        with tempfile.TemporaryDirectory(prefix="ark_crosscheck_") as temp:
            temp_path = Path(temp)
            gate_report_path = temp_path / "gate.json"
            command = [
                sys.executable, str(gate_cli), "--artifact", str(stl),
                "--expect-volume-mm3", str(geometry["volume_mm3"]),
                "--expect-area-mm2", str(geometry["area_mm2"]),
                "--require-watertight", "--tol-relative", "0.01",
                "--json-out", str(gate_report_path),
            ]
            gate = subprocess.run(command, cwd=ROOT, env=environment(), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120)
            gate_report = None
            if gate_report_path.exists():
                gate_report = json.loads(gate_report_path.read_text(encoding="utf-8"))
            temp_task = temp_path / "task"
            temp_task.mkdir()
            geometry_only = {"checks": [geometry]}
            dump_json(temp_task / "expect.json", geometry_only)
            dump_json(temp_task / "task.json", {"task_id": task_id + "_geometry_only", "instruction": "geometry cross-check"})
            workspace = stl.parent.parent
            try:
                ark_report, ark_code = verify_workspace(task_dir=temp_task, workspace=workspace, expect_path=temp_task / "expect.json")
            except TypeError:
                ark_report, ark_code = verify_workspace(temp_task, workspace, temp_task / "expect.json")
        gate_measured = {}

        def _collect_measured(obj):
            if isinstance(obj, dict):
                if isinstance(obj.get("measured"), dict) and "volume_mm3" in obj["measured"]:
                    gate_measured.update(obj["measured"])
                for value in obj.values():
                    _collect_measured(value)
            elif isinstance(obj, list):
                for value in obj:
                    _collect_measured(value)

        _collect_measured(gate_report)
        gate_vol = gate_measured.get("volume_mm3")
        if ark_measurement is not None and isinstance(gate_vol, (int, float)):
            volume_diff = relative_difference(float(ark_measurement["abs_volume_mm3"]), float(gate_vol))
            max_volume_diff = max(max_volume_diff, volume_diff)
        else:
            volume_diff = None
        exact = gate.returncode == ark_code
        binary = (gate.returncode == 0) == (ark_code == 0)
        exact_agreements += int(exact)
        binary_agreements += int(binary)
        detail.update({
            "gate_exit_code": gate.returncode,
            "ark_geometry_exit_code": ark_code,
            "exact_code_agreement": exact,
            "binary_pass_fail_agreement": binary,
            "ark_verdict": ark_report.get("verdict"),
            "volume_rel_diff_pct": volume_diff,
            "raw_meshprobe_unsigned_sum_volume_rel_diff_pct": raw_meshprobe_volume_diff,
            "area_rel_diff_pct": area_diff,
            "topology_mismatches": topology_mismatch,
            "ark_measurement": ark_measurement,
            "gate_report": gate_report,
        })
        details.append(detail)
    matched = sum(detail["matched_with_expect"] for detail in details)
    summary = {
        "status": "OK",
        "stl_files_checked": len(stl_files),
        "unreadable_stl_count": len(unreadable_files),
        "matched_with_expect": matched,
        "exact_code_agreement": exact_agreements,
        "exact_code_agreement_rate": exact_agreements / matched if matched else None,
        "binary_agreement_rate": binary_agreements / matched if matched else None,
        "max_volume_rel_diff_pct": max_volume_diff,
        "max_raw_meshprobe_unsigned_sum_volume_diff_pct": max(raw_volume_diffs) if raw_volume_diffs else None,
        "volume_comparison_basis": "ARK abs_volume_mm3 vs delivery_gate.py --json-out measured.volume_mm3 (= abs(signed_volume_mm3)). Raw mesh_probe.abs_volume_mm3 uses unsigned per-tetra sum before normalization and is reported separately.",
        "max_area_rel_diff_pct": max_area_diff,
        "topology_mismatch_count": topology_mismatches,
        "details": details,
    }
    dump_json(out_path, summary)
    log_path = ROOT / "docs" / "logs" / "cad_crosscheck.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "cad-delivery-gate independent cross-check",
        f"STL files checked: {len(stl_files)}",
        f"Matched with expectations: {matched}",
        f"Exact exit-code agreement: {exact_agreements}/{matched}",
        f"Binary PASS/FAIL agreement: {binary_agreements}/{matched}",
        f"Maximum relative volume difference vs delivery_gate normalized volume_mm3 (%): {max_volume_diff}",
        f"Maximum relative volume difference vs raw mesh_probe unsigned tetra sum (%): {max(raw_volume_diffs) if raw_volume_diffs else 'N/A'}",
        f"Maximum relative area difference (%): {max_area_diff}",
        f"Topology field mismatches: {topology_mismatches}",
    ]
    log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("EXTERNAL_CROSSCHECK " + json.dumps({key: value for key, value in summary.items() if key != "details"}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
