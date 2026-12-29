"""Independent expectation-sidecar verification with PASS/FAIL/UNVERIFIED verdicts."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from .stl_utils import measure_stl


SCHEMA_VERSION = "ark.verdict/v1"
_MISSING = object()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _jpath(workspace, rel) -> Path:
    """Resolve a workspace-relative path and reject absolute paths and escapes."""
    if rel is None:
        raise ValueError("missing workspace-relative path")
    relative = Path(rel)
    if relative.is_absolute() or relative.drive:
        raise ValueError(f"absolute workspace path is forbidden: {rel}")
    root = Path(workspace).resolve()
    candidate = (root / relative).resolve()
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"workspace path escapes jail: {rel}") from exc
    return candidate


def _get_dotted(value, field):
    current = value
    if not field:
        return current
    traversed = []
    for part in str(field).split("."):
        traversed.append(part)
        label = ".".join(traversed)
        if isinstance(current, list):
            try:
                current = current[int(part)]
            except (ValueError, IndexError) as exc:
                raise KeyError(f"missing field '{label}'") from exc
        elif isinstance(current, dict):
            if part not in current:
                raise KeyError(f"missing field '{label}'")
            current = current[part]
        else:
            raise KeyError(f"missing field '{label}'")
    return current


def _json_at(path: Path, field):
    value = json.loads(path.read_text(encoding="utf-8"))
    return _get_dotted(value, field)


def _within(measured, expected, check) -> bool:
    if not isinstance(measured, (int, float)) or not isinstance(
        expected, (int, float)
    ):
        return False
    tolerance = max(
        float(check.get("tol_absolute", 1e-6)),
        float(check.get("tol_relative", 0.01)) * abs(float(expected)),
    )
    return abs(float(measured) - float(expected)) <= tolerance


def _json_field_check(path: Path, check):
    try:
        actual = _json_at(path, check["field"])
    except KeyError as exc:
        return False, f"missing field '{check['field']}': {exc}", None
    operation = check.get("op", "eq")
    expected = check.get("value")
    if operation == "eq":
        passed = actual == expected
    elif operation == "approx":
        tolerance = float(check.get("tol", 1e-4))
        passed = (
            isinstance(actual, (int, float))
            and isinstance(expected, (int, float))
            and abs(actual - expected) <= tolerance
        )
    elif operation in {"gt", "lt", "ge", "le"}:
        comparisons = {
            "gt": lambda a, e: a > e,
            "lt": lambda a, e: a < e,
            "ge": lambda a, e: a >= e,
            "le": lambda a, e: a <= e,
        }
        try:
            passed = comparisons[operation](actual, expected)
        except TypeError:
            passed = False
    elif operation == "in":
        try:
            passed = actual in expected
        except TypeError:
            passed = False
    else:
        return False, f"unsupported json_field operation: {operation}", actual
    return bool(passed), "ok" if passed else f"value mismatch for '{check['field']}'", actual


def _stl_check(path: Path, check):
    measured_full = measure_stl(path)
    measured = {
        "volume_mm3": measured_full["abs_volume_mm3"],
        "area_mm2": measured_full["area_mm2"],
        "com_mm": measured_full["com_mm"],
        "bbox_mm": measured_full["bbox_mm"],
        "facet_count": measured_full["facet_count"],
        "watertight": measured_full["watertight"],
        "boundary_edges": measured_full["boundary_edges"],
        "non_manifold_edges": measured_full["non_manifold_edges"],
    }
    defects = []
    scalar_fields = (("volume_mm3", "volume_mm3"), ("area_mm2", "area_mm2"))
    for expected_key, measured_key in scalar_fields:
        if expected_key in check and not _within(
            measured[measured_key], check[expected_key], check
        ):
            defects.append(
                f"{expected_key}: measured={measured[measured_key]} expected={check[expected_key]}"
            )
    for key in ("com_mm", "bbox_mm"):
        if key not in check:
            continue
        expected_values = check[key]
        actual_values = measured[key]
        if not isinstance(expected_values, (list, tuple)) or len(expected_values) != len(
            actual_values
        ):
            defects.append(f"{key}: expected a list of {len(actual_values)} numbers")
            continue
        for index, (actual, expected) in enumerate(
            zip(actual_values, expected_values)
        ):
            if not _within(actual, expected, check):
                defects.append(
                    f"{key}[{index}]: measured={actual} expected={expected}"
                )
    if "min_facets" in check and measured["facet_count"] < int(check["min_facets"]):
        defects.append(
            f"facet_count: measured={measured['facet_count']} expected>={check['min_facets']}"
        )
    if check.get("require_watertight") and not measured["watertight"]:
        defects.append(
            "mesh not watertight: "
            f"boundary_edges={measured['boundary_edges']} "
            f"non_manifold_edges={measured['non_manifold_edges']}"
        )
    return measured, defects


def _strip_token_quotes(token: str) -> str:
    if len(token) >= 2 and token[0] == token[-1] and token[0] in {"'", '"'}:
        return token[1:-1]
    return token


def _command_check(workspace, task_dir, check, default_timeout):
    command = check["cmd"]
    if isinstance(command, str):
        command = [_strip_token_quotes(token) for token in shlex.split(command, posix=False)]
    if not isinstance(command, (list, tuple)) or not command:
        raise ValueError("command check requires a non-empty cmd list or string")
    replacements = {
        "{python}": sys.executable,
        "{workspace}": str(Path(workspace).resolve()),
        "{task_dir}": str(Path(task_dir).resolve()),
    }
    argv = []
    for token in command:
        value = str(token)
        for placeholder, replacement in replacements.items():
            value = value.replace(placeholder, replacement)
        argv.append(value)
    cwd = _jpath(workspace, check.get("cwd", "."))
    timeout = float(check.get("timeout", default_timeout))
    environment = os.environ.copy()
    environment.update(
        {
            "PYTHONDONTWRITEBYTECODE": "1",
            "GIT_TERMINAL_PROMPT": "0",
            "GCM_INTERACTIVE": "never",
            "PYTHONIOENCODING": "utf-8",
        }
    )
    popen_kwargs = {
        "cwd": str(cwd),
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
        "env": environment,
    }
    if os.name == "nt":
        popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    process = subprocess.Popen(argv, **popen_kwargs)
    timed_out = False
    try:
        stdout, stderr = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=10,
                check=False,
            )
        else:
            process.kill()
        try:
            stdout, stderr = process.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            stdout, stderr = process.communicate()
    return_code = process.returncode if process.returncode is not None else -1
    expected_code = int(check.get("expect_exit_code", 0))
    combined = (stdout or "") + "\n" + (stderr or "")
    regex_ok = "stdout_regex" not in check or re.search(check["stdout_regex"], combined) is not None
    passed = not timed_out and return_code == expected_code and regex_ok
    if timed_out:
        detail = f"command timed out after {timeout} seconds"
    elif return_code != expected_code:
        detail = f"exit code {return_code}, expected {expected_code}"
    elif not regex_ok:
        detail = "stdout_regex did not match combined stdout/stderr"
    else:
        detail = "ok"
    measured = {
        "exit_code": return_code,
        "stdout_tail": (stdout or "")[-500:],
        "stderr_tail": (stderr or "")[-500:],
    }
    return passed, detail, measured


def _self_report_check(workspace, check):
    report_path = _jpath(workspace, check["report_file"])
    try:
        claim = _json_at(report_path, check["field"])
    except KeyError as exc:
        return False, f"self-report claim missing: {exc}", None
    if not isinstance(claim, (int, float)):
        return False, "self-report claim is not numeric", claim
    measure = check["measure"]
    kind = measure.get("kind")
    measured_path = _jpath(workspace, measure["path"])
    if kind == "stl_volume":
        actual = measure_stl(measured_path)["abs_volume_mm3"]
    elif kind == "stl_area":
        actual = measure_stl(measured_path)["area_mm2"]
    elif kind == "json_field":
        actual = _json_at(measured_path, measure["field"])
    else:
        raise ValueError(f"unsupported self_report_match measure kind: {kind}")
    if not isinstance(actual, (int, float)):
        return False, "independent measurement is not numeric", actual
    tolerance = max(
        float(check.get("tol_absolute", 1e-6)),
        float(check.get("tol_relative", 0.01)) * abs(float(actual)),
    )
    difference = abs(float(claim) - float(actual))
    passed = difference <= tolerance
    detail = "ok" if passed else f"self-report mismatch: claim={claim} actual={actual} tolerance={tolerance}"
    return passed, detail, {"claim": claim, "actual": actual, "difference": difference}


def check_expectation(workspace, check, base_dir=None, cmd_timeout_default=60) -> dict:
    """Run one expectation check; malformed checks become ordinary failures."""
    check_type = str(check.get("type", "")) if isinstance(check, dict) else ""
    result = {
        "type": check_type,
        "passed": False,
        "detail": "ok",
        "measured": None,
        "expected": check,
    }
    try:
        if not isinstance(check, dict):
            raise ValueError("check must be a JSON object")
        if check_type in {"file_exists", "file_nonempty", "sha256", "json_field", "text_contains", "text_regex", "stl_geometry"}:
            path = _jpath(workspace, check.get("path"))
        if check_type == "file_exists":
            result["passed"] = path.is_file()
            result["detail"] = "ok" if result["passed"] else f"file not found: {check.get('path')}"
        elif check_type == "file_nonempty":
            minimum = int(check.get("min_bytes", 1))
            size = path.stat().st_size if path.is_file() else 0
            result["measured"] = {"bytes": size}
            result["passed"] = path.is_file() and size >= minimum
            result["detail"] = "ok" if result["passed"] else f"file has {size} bytes, expected at least {minimum}"
        elif check_type == "sha256":
            actual = _sha256_file(path).lower()
            expected = str(check["value"]).lower()
            result["measured"] = {"sha256": actual}
            result["passed"] = actual == expected
            result["detail"] = "ok" if result["passed"] else f"sha256 mismatch: {actual} != {expected}"
        elif check_type == "json_field":
            passed, detail, actual = _json_field_check(path, check)
            result.update(passed=passed, detail=detail, measured=actual)
        elif check_type == "text_contains":
            text = path.read_text(encoding="utf-8", errors="replace")
            pattern = str(check["pattern"])
            if check.get("case_sensitive", True):
                passed = pattern in text
            else:
                passed = pattern.casefold() in text.casefold()
            result["passed"] = passed
            result["detail"] = "ok" if passed else f"text does not contain pattern: {pattern}"
        elif check_type == "text_regex":
            text = path.read_text(encoding="utf-8", errors="replace")
            result["passed"] = re.search(check["pattern"], text, re.MULTILINE) is not None
            result["detail"] = "ok" if result["passed"] else f"regex did not match: {check['pattern']}"
        elif check_type == "stl_geometry":
            measured, defects = _stl_check(path, check)
            result["measured"] = measured
            result["defects"] = defects
            result["passed"] = not defects
            result["detail"] = defects[0] if defects else "ok"
        elif check_type == "command":
            passed, detail, measured = _command_check(
                workspace, base_dir or Path(workspace).parent, check, cmd_timeout_default
            )
            result.update(passed=passed, detail=detail, measured=measured)
        elif check_type == "self_report_match":
            passed, detail, measured = _self_report_check(workspace, check)
            result.update(passed=passed, detail=detail, measured=measured)
        else:
            # An unknown check type means we cannot verify the sidecar's intent -> UNVERIFIED (2), not FAIL.
            result["passed"] = None
            result["detail"] = f"unsupported check type: {check_type}"
    except Exception as exc:
        if isinstance(exc, (ImportError, ModuleNotFoundError)):
            # Missing optional dependency on the host machine = unverifiable here, not agent defect.
            result["passed"] = None
            result["detail"] = f"unverifiable on host (import error): {type(exc).__name__}: {exc}"
        else:
            result["passed"] = False
            result["detail"] = f"{type(exc).__name__}: {exc}"
    return result


def _fallback_manifest_hash(workspace) -> str:
    root = Path(workspace)
    records = []
    if root.is_dir():
        for path in root.rglob("*"):
            if not path.is_file():
                continue
            relative = path.relative_to(root)
            if any(part in {".git", "__pycache__", ".ark"} for part in relative.parts):
                continue
            if path.name == ".ark_workspace.json":
                continue
            records.append((relative.as_posix(), _sha256_file(path)))
    digest = hashlib.sha256()
    for relative, file_hash in sorted(records):
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(file_hash.encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def _workspace_hash(workspace) -> str:
    try:
        from .workspace import manifest_hash, workspace_manifest

        return str(manifest_hash(workspace_manifest(workspace)))
    except Exception:
        return _fallback_manifest_hash(workspace)


def _task_id(task_dir: Path) -> str:
    try:
        task = json.loads((task_dir / "task.json").read_text(encoding="utf-8"))
        return str(task.get("task_id") or task_dir.name)
    except Exception:
        return task_dir.name


def _load_trajectory_helpers():
    try:
        from .schema import read_trajectory, validate_trajectory, write_trajectory

        return read_trajectory, write_trajectory, validate_trajectory
    except Exception:
        return (
            lambda path: json.loads(Path(path).read_text(encoding="utf-8")),
            lambda trajectory, path: Path(path).write_text(
                json.dumps(trajectory, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            ),
            lambda trajectory: [],
        )


def verify_workspace(
    task_dir,
    workspace,
    expect_path=None,
    trajectory_path=None,
    out_report=None,
    cmd_timeout_default=60,
) -> tuple[dict, int]:
    """Verify a workspace without resetting it, then optionally update a trajectory."""
    started = time.perf_counter()
    task_dir = Path(task_dir)
    workspace = Path(workspace)
    expectation_file = None
    if expect_path != "NONE":
        if expect_path is not None:
            supplied = Path(expect_path)
            expectation_file = supplied if supplied.exists() else task_dir / supplied
        else:
            expectation_file = task_dir / "expect.json"

    expectation = None
    expectation_hash = None
    unverified_reason = None
    if expectation_file is None:
        unverified_reason = "expectation sidecar disabled"
    elif not expectation_file.is_file():
        unverified_reason = f"expectation sidecar not found: {expectation_file}"
    else:
        try:
            raw = expectation_file.read_bytes()
            expectation_hash = _sha256_bytes(raw)
            expectation = json.loads(raw.decode("utf-8-sig"))
            if not isinstance(expectation, dict) or not isinstance(
                expectation.get("checks"), list
            ) or not expectation["checks"]:
                unverified_reason = "expectation sidecar has no non-empty checks list"
        except Exception as exc:
            unverified_reason = f"expectation sidecar unreadable: {exc}"

    check_results = []
    if unverified_reason is None:
        for index, check in enumerate(expectation["checks"]):
            result = check_expectation(
                workspace, check, task_dir, cmd_timeout_default=cmd_timeout_default
            )
            result["index"] = index
            check_results.append(result)

    checks_total = len(check_results)
    checks_passed = sum(1 for result in check_results if result["passed"] is True)
    checks_failed = sum(1 for result in check_results if result["passed"] is False)
    checks_unresolved = sum(1 for result in check_results if result["passed"] is None)
    if unverified_reason is not None:
        verdict, exit_code = "UNVERIFIED", 2
    elif checks_failed > 0:
        verdict, exit_code = "FAIL", 1
    elif checks_total == 0 or checks_unresolved > 0:
        verdict, exit_code = "UNVERIFIED", 2
    else:
        verdict, exit_code = "PASS", 0

    self_report_results = [
        result for result in check_results if result["type"] == "self_report_match"
    ]
    if not self_report_results:
        self_report_consistent = None
    else:
        self_report_consistent = all(result["passed"] for result in self_report_results)

    verified_at = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    report = {
        "schema_version": SCHEMA_VERSION,
        "task_id": _task_id(task_dir),
        "verdict": verdict,
        "exit_code": exit_code,
        "checks_passed": checks_passed,
        "checks_total": checks_total,
        "self_report_consistent": self_report_consistent,
        "checks": check_results,
        "expect_path": str(expectation_file) if expectation_file is not None else None,
        "expect_sha256": expectation_hash,
        "workspace_manifest_sha256": _workspace_hash(workspace),
        "duration_ms": 0,
        "verified_at": verified_at,
    }
    if unverified_reason is not None:
        report["detail"] = unverified_reason

    if trajectory_path is not None and Path(trajectory_path).is_file():
        trajectory_file = Path(trajectory_path)
        reader, writer, validator = _load_trajectory_helpers()
        try:
            trajectory = reader(trajectory_file)
            errors = list(validator(trajectory))
            steps = trajectory.get("steps", [])
            report["trajectory_health"] = {
                "schema_errors": errors,
                "schema_valid": len(errors) == 0,
                "steps": len(steps),
                "interrupted_steps": sum(
                    1
                    for step in steps
                    if step.get("feedback", {}).get("status") == "interrupted"
                ),
                "orphan_results": sum(
                    1
                    for step in steps
                    if step.get("feedback", {}).get("status") == "orphan_result"
                ),
            }
            trajectory["outcome"] = {
                "verdict": verdict,
                "exit_code": exit_code,
                "checks_passed": checks_passed,
                "checks_total": checks_total,
                "self_report_consistent": self_report_consistent,
                "verified_at": verified_at,
            }
            writer(trajectory, trajectory_file)
        except Exception as exc:
            report["trajectory_health"] = {
                "schema_errors": [f"{type(exc).__name__}: {exc}"],
                "schema_valid": False,
                "steps": 0,
                "interrupted_steps": 0,
                "orphan_results": 0,
            }

    report["duration_ms"] = int(round((time.perf_counter() - started) * 1000))
    report_file = None
    if out_report is not None:
        report_file = Path(out_report)
    elif trajectory_path is not None:
        report_file = Path(trajectory_path).parent / "verification_report.json"
    if report_file is not None:
        report_file.parent.mkdir(parents=True, exist_ok=True)
        report_file.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    return report, int(exit_code)
