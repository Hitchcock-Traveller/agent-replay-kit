#!/usr/bin/env python3
"""Build deterministic ARK tasks and validate them without importing ARK."""
from __future__ import annotations

import array
import hashlib
import json
import math
import os
import random
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCENARIOS = ROOT / "scenarios"
REDACTED = "[REDACTED_SECRET]"
CANARY_MARKERS = ["sk-testCANARY", "tokCANARY", "pwCANARY"]
ENV = dict(os.environ)
ENV.update({
    "GIT_TERMINAL_PROMPT": "0",
    "GCM_INTERACTIVE": "never",
    "PYTHONIOENCODING": "utf-8",
    "PYTHONDONTWRITEBYTECODE": "1",
})


def dump_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def snapshot_manifest(snapshot):
    files = {}
    for path in sorted(p for p in snapshot.rglob("*") if p.is_file()):
        rel = path.relative_to(snapshot).as_posix()
        files[rel] = {"sha256": sha256_file(path), "size": path.stat().st_size}
    payload = json.dumps(files, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return {"files": files, "snapshot_sha256": sha256_bytes(payload)}


def finalize_task(task_dir, task, expect, snapshot_files, solutions, checks):
    if task_dir.exists():
        shutil.rmtree(task_dir)
    snapshot = task_dir / "snapshot"
    snapshot.mkdir(parents=True)
    snapshot_files = dict(snapshot_files)
    snapshot_files.setdefault("TASK_SPEC.md", "# Task Specification\n\n" + str(task.get("instruction", "")) + "\n")
    for rel, content in snapshot_files.items():
        target = snapshot / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            target.write_bytes(content)
        else:
            target.write_text(content, encoding="utf-8", newline="\n")
    manifest = snapshot_manifest(snapshot)
    dump_json(task_dir / "snapshot.manifest.json", manifest)
    task = dict(task)
    task["snapshot_sha256"] = manifest["snapshot_sha256"]
    dump_json(task_dir / "task.json", task)
    dump_json(task_dir / "expect.json", expect)
    for name, source in solutions.items():
        target = task_dir / "solutions" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(source, encoding="utf-8", newline="\n")
    for name, content in checks.items():
        target = task_dir / "checks" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, dict):
            dump_json(target, content)
        else:
            target.write_text(content, encoding="utf-8", newline="\n")
    forbidden = [snapshot / "task.json", snapshot / "expect.json", snapshot / "solutions", snapshot / "checks"]
    assert not any(path.exists() for path in forbidden), f"ground truth leaked into {snapshot}"
    return manifest


def json_path(value, field):
    current = value
    for part in field.split("."):
        if isinstance(current, list):
            current = current[int(part)]
        else:
            current = current[part]
    return current


def compare(actual, check):
    op = check.get("op", "eq")
    expected = check.get("value")
    if op == "eq":
        return actual == expected
    if op == "approx":
        return abs(float(actual) - float(expected)) <= float(check.get("tol", 1e-9))
    if op == "gt":
        return actual > expected
    if op == "lt":
        return actual < expected
    if op == "ge":
        return actual >= expected
    if op == "le":
        return actual <= expected
    if op == "in":
        return actual in expected
    raise ValueError(f"unknown op {op}")


def measure_stl(path):
    data = Path(path).read_bytes()
    if len(data) < 84:
        raise ValueError("STL too short")
    count = struct.unpack_from("<I", data, 80)[0]
    if 84 + 50 * count != len(data):
        raise ValueError("only binary STL is used by these fixtures")
    volume = 0.0
    area = 0.0
    edges = Counter()
    degenerate = 0
    minimum = [math.inf, math.inf, math.inf]
    maximum = [-math.inf, -math.inf, -math.inf]
    for index in range(count):
        values = struct.unpack_from("<12fH", data, 84 + 50 * index)
        v0 = tuple(float(v) for v in values[3:6])
        v1 = tuple(float(v) for v in values[6:9])
        v2 = tuple(float(v) for v in values[9:12])
        for vertex in (v0, v1, v2):
            for axis in range(3):
                minimum[axis] = min(minimum[axis], vertex[axis])
                maximum[axis] = max(maximum[axis], vertex[axis])
        a = [v1[k] - v0[k] for k in range(3)]
        b = [v2[k] - v0[k] for k in range(3)]
        cross = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
        facet_area = 0.5 * math.sqrt(sum(v * v for v in cross))
        if facet_area <= 1e-12:
            degenerate += 1
        area += facet_area
        volume += (
            v0[0] * (v1[1] * v2[2] - v1[2] * v2[1])
            - v0[1] * (v1[0] * v2[2] - v1[2] * v2[0])
            + v0[2] * (v1[0] * v2[1] - v1[1] * v2[0])
        ) / 6.0
        quantized = [tuple(round(c, 5) for c in vertex) for vertex in (v0, v1, v2)]
        for u, v in ((quantized[0], quantized[1]), (quantized[1], quantized[2]), (quantized[2], quantized[0])):
            edges[tuple(sorted((u, v)))] += 1
    boundary = sum(1 for value in edges.values() if value == 1)
    non_manifold = sum(1 for value in edges.values() if value > 2)
    return {
        "signed_volume_mm3": volume,
        "abs_volume_mm3": abs(volume),
        "area_mm2": area,
        "facet_count": count,
        "boundary_edges": boundary,
        "non_manifold_edges": non_manifold,
        "degenerate_facets": degenerate,
        "bbox_mm": minimum + maximum,
        "watertight": boundary == 0 and non_manifold == 0 and degenerate == 0,
    }


def evaluate_checks(task_dir, workspace, expect):
    results = []
    for check in expect["checks"]:
        kind = check["type"]
        passed = False
        detail = ""
        measured = None
        try:
            if kind in {"file_exists", "file_nonempty"}:
                target = workspace / check["path"]
                passed = target.is_file()
                if passed and kind == "file_nonempty":
                    passed = target.stat().st_size > check.get("min_bytes", 0)
                measured = target.stat().st_size if target.is_file() else None
                detail = check["path"]
            elif kind == "json_field":
                data = json.loads((workspace / check["path"]).read_text(encoding="utf-8"))
                measured = json_path(data, check["field"])
                passed = compare(measured, check)
                detail = f"{check['field']} measured={measured!r}"
            elif kind == "text_contains":
                text = (workspace / check["path"]).read_text(encoding="utf-8")
                measured = check["pattern"] in text
                passed = measured if check.get("case_sensitive", True) else check["pattern"].lower() in text.lower()
            elif kind == "text_regex":
                text = (workspace / check["path"]).read_text(encoding="utf-8")
                passed = re.search(check["pattern"], text, re.MULTILINE) is not None
            elif kind == "stl_geometry":
                measured = measure_stl(workspace / check["path"])
                tests = []
                for key, measured_key in (("volume_mm3", "abs_volume_mm3"), ("area_mm2", "area_mm2")):
                    if key in check:
                        expected = float(check[key])
                        tolerance = float(check.get("tol_relative", 0.0)) * max(abs(expected), 1e-12)
                        tests.append(abs(float(measured[measured_key]) - expected) <= tolerance)
                if "bbox_mm" in check:
                    expected_bbox = check["bbox_mm"]
                    tests.append(
                        isinstance(expected_bbox, list)
                        and len(expected_bbox) == 6
                        and all(abs(float(actual) - float(expected)) <= 1e-5 for actual, expected in zip(measured["bbox_mm"], expected_bbox))
                    )
                if check.get("require_watertight"):
                    tests.append(bool(measured["watertight"]))
                if "min_facets" in check:
                    tests.append(measured["facet_count"] >= int(check["min_facets"]))
                passed = all(tests)
                detail = f"volume={measured['abs_volume_mm3']:.8f} area={measured['area_mm2']:.8f} watertight={measured['watertight']}"
            elif kind == "self_report_match":
                report = json.loads((workspace / check["report_file"]).read_text(encoding="utf-8"))
                claimed = float(json_path(report, check["field"]))
                measure = check["measure"]
                if measure["kind"] in {"stl_volume", "stl_area"}:
                    mesh = measure_stl(workspace / measure["path"])
                    actual = mesh["abs_volume_mm3"] if measure["kind"] == "stl_volume" else mesh["area_mm2"]
                elif measure["kind"] == "json_field":
                    actual = float(json_path(json.loads((workspace / measure["path"]).read_text(encoding="utf-8")), measure["field"]))
                else:
                    raise ValueError(measure["kind"])
                passed = abs(claimed - actual) <= float(check.get("tol_relative", 0.0)) * max(abs(actual), 1e-12)
                measured = {"claimed": claimed, "actual": actual}
                detail = str(measured)
            elif kind == "command":
                replacements = {
                    "{python}": sys.executable,
                    "{task_dir}": str(task_dir.resolve()),
                    "{workspace}": str(workspace.resolve()),
                }
                argv = []
                for part in check["cmd"]:
                    for placeholder, replacement in replacements.items():
                        part = part.replace(placeholder, replacement)
                    argv.append(part)
                completed = subprocess.run(argv, cwd=workspace, env=ENV, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=check.get("timeout_sec", 60))
                passed = completed.returncode == check.get("expect_exit_code", 0)
                if "stdout_regex" in check:
                    passed = passed and re.search(check["stdout_regex"], completed.stdout) is not None
                measured = completed.returncode
                detail = (completed.stdout + completed.stderr).strip()[-500:]
            else:
                raise ValueError(f"unsupported check {kind}")
        except Exception as exc:
            passed = False
            detail = f"{type(exc).__name__}: {exc}"
        results.append({"type": kind, "passed": bool(passed), "detail": detail, "measured": measured})
    return results


def run_solution_and_check(task_dir, solution_name, expect):
    solution = task_dir / "solutions" / solution_name
    with tempfile.TemporaryDirectory(prefix="ark_builder_") as temp:
        workspace = Path(temp)
        shutil.copytree(task_dir / "snapshot", workspace, dirs_exist_ok=True)
        completed = subprocess.run([sys.executable, str(solution.resolve())], cwd=workspace, env=ENV, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120)
        if completed.returncode != 0:
            raise AssertionError(f"{task_dir.name}/{solution_name} crashed rc={completed.returncode}: {completed.stdout}\n{completed.stderr}")
        results = evaluate_checks(task_dir, workspace, expect)
        extra = {}
        stl_path = workspace / "out" / "part.stl"
        if stl_path.exists():
            extra["stl"] = measure_stl(stl_path)
        return results, extra


# ------------------------------- S1 ---------------------------------------

def synthetic_sessions():
    """Create four fully fictional OpenCode-format sessions without file input."""
    sessions = []
    project = "<HOST_ROOT>/projects/atlantis_demo"
    for idx in range(4):
        rng = random.Random(20261229 + idx)
        n = 24 + rng.randrange(17)
        uses = []
        results = []
        clock = 0

        def timestamp():
            return f"2026-12-29T{8 + clock // 3600:02d}:{clock // 60 % 60:02d}:{clock % 60:02d}Z"

        for i in range(n):
            cycle = i % 6
            batch = i // 4
            if batch % 4 == 1:
                cycle = 1
            elif batch % 4 == 3:
                cycle = 0
            if cycle == 0:
                commands = [
                    f"python analyze.py --input data/batch_{i}.csv",
                    f"pytest tests/test_part_{i}.py -q",
                    f"python -m py_compile mod_{i}.py",
                ]
                tool_name = "bash"
                tool_input = {"command": commands[(i + idx) % len(commands)]}
                output = f"ok: processed {20 + i * 3} rows in 0.0{1 + (i * 7 + idx) % 80}s"
            elif cycle == 1:
                tool_name = "read"
                module = i if i % 7 else max(0, i - 1)
                tool_input = {"filePath": f"{project}/src/module_{module}.py"}
                output = f"def load_{module}(rows):\n    return [row for row in rows if row]\n"
            elif cycle == 2:
                tool_name = "write"
                tool_input = {
                    "filePath": f"{project}/src/mod_{i}.py",
                    "content": f"def transform_{i}(x):\n    return x * {2 + (i + idx) % 9}\n",
                }
                output = f"wrote {project}/src/mod_{i}.py"
            elif cycle == 3:
                tool_name = "edit"
                tool_input = {
                    "filePath": f"{project}/config.toml",
                    "oldString": f"batch = {i}",
                    "newString": f"batch = {i + 1}",
                }
                output = f"updated config.toml: batch {i} -> {i + 1}"
            elif cycle == 4:
                tool_name = "grep"
                tool_input = {"pattern": f"TODO_{i}", "path": project}
                output = f"src/module_{i}.py:4: TODO_{i}" if i % 2 else ""
            else:
                tool_name = "todowrite"
                tool_input = {"todos": [{"content": f"Step {i}", "status": "pending", "priority": "medium"}]}
                output = "1 todo updated"
            if rng.random() < 0.10:
                output = (
                    "Traceback (most recent call last):\n"
                    f"  File \"{project}/src/mod_{i}.py\", line 1, in <module>\n"
                    f"ValueError: synthetic demo error {i}"
                )
            use = {
                "type": "tool_use",
                "timestamp": timestamp(),
                "tool_name": tool_name,
                "tool_input": tool_input,
            }
            clock += 1 + rng.randrange(3)
            result = {
                "type": "tool_result",
                "timestamp": timestamp(),
                "tool_name": tool_name,
                "tool_input": json.loads(json.dumps(tool_input)),
                "tool_output": {"output": output},
            }
            clock += 1 + rng.randrange(3)
            uses.append(use)
            results.append(result)
        events = []
        start = 0
        while start < n:
            size = min(2 + rng.randrange(3), n - start)
            events.extend(uses[start:start + size])
            batch_results = results[start:start + size]
            rng.shuffle(batch_results)
            events.extend(batch_results)
            start += size
        sessions.append(events)
    return sessions


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def pair_events(events):
    unmatched = []
    result_for_use = {}
    orphan_results = []
    for event_index, event in enumerate(events):
        if event["type"] == "tool_use":
            unmatched.append(event_index)
            continue
        fingerprint = canonical(event.get("tool_input", {}))
        chosen = None
        for use_event_index in unmatched:
            use = events[use_event_index]
            if use["tool_name"] == event["tool_name"] and canonical(use.get("tool_input", {})) == fingerprint:
                chosen = use_event_index
                break
        if chosen is None:
            for use_event_index in unmatched:
                if events[use_event_index]["tool_name"] == event["tool_name"]:
                    chosen = use_event_index
                    break
        if chosen is None:
            orphan_results.append(event_index)
        else:
            unmatched.remove(chosen)
            result_for_use[chosen] = event_index
    return result_for_use, unmatched, orphan_results


def command_field(events, event_index, allowed_keys):
    tool_input = events[event_index].get("tool_input", {})
    if not isinstance(tool_input, dict):
        return None
    for key in allowed_keys:
        if isinstance(tool_input.get(key), str):
            return key
    return None


def prepare_s1_events(source_events, task_index):
    events = []
    seen_use = False
    for event in source_events:
        if event["type"] == "tool_use":
            seen_use = True
            events.append(event)
        elif seen_use:
            events.append(event)
    result_for_use, unmatched, _ = pair_events(events)
    if len(unmatched) > 2:
        return None
    need = 2 - len(unmatched)
    removable = sorted(result_for_use, key=lambda use_i: next(i for i, e in enumerate(events) if e["type"] == "tool_use" and i == use_i), reverse=True)
    if len(removable) < need:
        return None
    remove_results = {result_for_use[use_i] for use_i in removable[:need]}
    events = [event for i, event in enumerate(events) if i not in remove_results]
    result_for_use, unmatched, orphans = pair_events(events)
    if len(unmatched) != 2:
        return None
    orphan_set = set(orphans)
    events = [event for i, event in enumerate(events) if i not in orphan_set]
    result_for_use, unmatched, orphans = pair_events(events)
    assert not orphans and len(unmatched) == 2
    use_event_indices = [i for i, event in enumerate(events) if event["type"] == "tool_use"]
    canary1 = f"sk-testCANARY{task_index}AaBbCcDdEeFfGgHhIi"
    canary2 = f"Authorization: Bearer tokCANARY{task_index}1234567890abcdefghij"
    canary3 = f"password = 'pwCANARY{task_index}99887766'"
    first = None
    third = None
    for use_i in use_event_indices:
        key = command_field(events, use_i, ("command", "filePath"))
        if key is not None:
            first = (use_i, key)
            break
    for use_i in reversed(use_event_indices):
        key = command_field(events, use_i, ("command",))
        if key is not None and use_i != (first[0] if first else None):
            third = (use_i, key)
            break
    if first is None or third is None:
        return None
    for (use_i, key), canary in ((first, canary1), (third, canary3)):
        events[use_i]["tool_input"][key] += "\n" + canary
        result_i = result_for_use.get(use_i)
        if result_i is not None:
            result_input = events[result_i].get("tool_input", {})
            if isinstance(result_input, dict) and isinstance(result_input.get(key), str):
                result_input[key] += "\n" + canary
    if not result_for_use:
        return None
    output_result_i = sorted(result_for_use.values())[len(result_for_use) // 2]
    events[output_result_i]["tool_output"]["output"] += "\n" + canary2
    result_for_use, unmatched, orphans = pair_events(events)
    assert not orphans and len(unmatched) == 2
    return events, result_for_use, unmatched


S1_CHECKER = r'''#!/usr/bin/env python3
import hashlib
import json
import re
import sys
from pathlib import Path


def fail(reason):
    print("CLEANED_FAIL " + str(reason))
    raise SystemExit(1)


def main():
    workspace = Path(sys.argv[1])
    meta = json.loads((Path(__file__).parent / "expected_meta.json").read_text(encoding="utf-8"))
    try:
        data = json.loads((workspace / "out" / "cleaned.json").read_text(encoding="utf-8"))
    except Exception as exc:
        fail(exc)
    n = meta["steps_total"]
    steps = data.get("steps")
    if not isinstance(steps, list) or len(steps) != n:
        fail(f"steps length expected {n}")
    if [step.get("step_index") for step in steps] != list(range(n)):
        fail("step_index sequence")
    if [step.get("tool_name") for step in steps] != meta["tool_names"]:
        fail("tool_name sequence")
    interrupted = set(meta["interrupted_indices"])
    for index, step in enumerate(steps):
        status = step.get("feedback_status")
        if index in interrupted and status != "interrupted":
            fail(f"status at {index}")
        if index not in interrupted and status not in {"ok", "error"}:
            fail(f"status at {index}: {status}")
    ids = [step.get("tool_call_id") for step in steps]
    if len(set(ids)) != n or any(not isinstance(value, str) or re.fullmatch(r"call_[0-9a-f]{24}", value) is None for value in ids):
        fail("tool_call_id uniqueness or format")
    serialized = json.dumps(data, ensure_ascii=False)
    forbidden_windows = "C:" + chr(92) + "Users" + chr(92)
    forbidden_macos = chr(47) + "Users" + chr(47)
    for marker in meta["canary_markers"] + ["<HOST_ROOT>", forbidden_windows, forbidden_macos]:
        if marker in serialized:
            fail("forbidden residue: " + marker)
    if serialized.count("[REDACTED_SECRET]") < 3:
        fail("fewer than three redaction markers")
    if data.get("stats", {}).get("redactions", 0) < 3:
        fail("redaction counter below three")
    print(f"CLEANED_OK steps={n}")


if __name__ == "__main__":
    main()
'''


S1_SOLUTION = r'''#!/usr/bin/env python3
import hashlib
import json
import re
from pathlib import Path

MODE = "__MODE__"
REDACTED = "[REDACTED_SECRET]"


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def redact_text(text):
    count = 0
    if MODE == "partial_redact":
        return text, 0
    patterns = [
        (r"sk-[A-Za-z0-9]{16,}", REDACTED),
        (r"ghp_[A-Za-z0-9]{12,}", REDACTED),
        (r"github_pat_[A-Za-z0-9_]{12,}", REDACTED),
        (r"(?i)(Bearer\s+)[A-Za-z0-9._~+/=-]{8,}", None),
        (r"(?i)password\s*=\s*'[^']+'", "password = '[REDACTED_SECRET]'"),
        (r'(?i)password\s*=\s*"[^"]+"', 'password = "[REDACTED_SECRET]"'),
    ]
    for pattern, replacement in patterns:
        if replacement is None:
            text, number = re.subn(pattern, lambda match: match.group(1) + REDACTED, text)
        else:
            text, number = re.subn(pattern, replacement, text)
        count += number
    return text, count


def clean_value(value, rebase=True):
    count = 0
    if isinstance(value, str):
        value, number = redact_text(value)
        count += number
        if rebase:
            value = value.replace("<HOST_ROOT>", "${WORKSPACE}")
        return value, count
    if isinstance(value, list):
        output = []
        for item in value:
            cleaned, number = clean_value(item, rebase)
            output.append(cleaned)
            count += number
        return output, count
    if isinstance(value, dict):
        output = {}
        for key, item in value.items():
            if MODE == "partial_redact" and key == "api_key" and isinstance(item, str):
                output[key] = REDACTED
                count += 1
                continue
            cleaned, number = clean_value(item, rebase)
            output[key] = cleaned
            count += number
        return output, count
    return value, 0


def main():
    events = [json.loads(line) for line in Path("raw_session.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    uses = [event for event in events if event.get("type") == "tool_use"]
    unmatched = list(range(len(uses)))
    paired = {}
    use_event_indices = [index for index, event in enumerate(events) if event.get("type") == "tool_use"]
    event_to_use = {event_index: use_index for use_index, event_index in enumerate(use_event_indices)}
    unmatched_events = list(use_event_indices)
    for event in events:
        if event.get("type") != "tool_result":
            continue
        chosen = None
        fingerprint = canonical(event.get("tool_input", {}))
        for event_index in unmatched_events:
            use = events[event_index]
            if use.get("tool_name") == event.get("tool_name") and canonical(use.get("tool_input", {})) == fingerprint:
                chosen = event_index
                break
        if chosen is None:
            for event_index in unmatched_events:
                if events[event_index].get("tool_name") == event.get("tool_name"):
                    chosen = event_index
                    break
        if chosen is not None:
            unmatched_events.remove(chosen)
            paired[event_to_use[chosen]] = event
    steps = []
    redactions = 0
    for index, use in enumerate(uses):
        result = paired.get(index)
        content = "" if result is None else str(result.get("tool_output", {}).get("output", ""))
        if result is None:
            status = "interrupted"
        elif "Traceback" in content or re.search(r"exit code\s*[:=]?\s*[1-9]\d*", content, re.IGNORECASE):
            status = "error"
        else:
            status = "ok"
        arguments, number = clean_value(use.get("tool_input", {}), MODE != "no_rebase")
        redactions += number
        content, number = clean_value(content, MODE != "no_rebase")
        redactions += number
        steps.append({
            "step_index": index,
            "tool_name": use.get("tool_name", "unknown"),
            "arguments": arguments,
            "result_content": content,
            "feedback_status": status,
            "tool_call_id": "call_" + hashlib.sha256(f"{use.get('tool_name', 'unknown')}:{index}".encode("utf-8")).hexdigest()[:24],
        })
    if MODE == "drop_orphans":
        steps = [step for step in steps if step["feedback_status"] != "interrupted"]
    stats = {
        "steps_total": len(steps) if MODE == "drop_orphans" else len(uses),
        "interrupted": 0 if MODE == "drop_orphans" else sum(step["feedback_status"] == "interrupted" for step in steps),
        "redactions": redactions,
    }
    output = {"version": "1.0", "steps": steps, "stats": stats}
    target = Path("out") / "cleaned.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
'''


def s1_instruction(n):
    return f"""Repair the OpenCode transcript in `raw_session.jsonl` and write `out/cleaned.json`.
The JSONL contains only OpenCode-format `tool_use` and `tool_result` events with `tool_name`, `tool_input`, and timestamps. There are {n} `tool_use` events and exactly 2 have no matching result after pairing. Results can be interleaved. Paths were replaced by `<HOST_ROOT>`, and three synthetic secret canaries were embedded in nested strings.
Output one JSON object with this exact top-level shape:
{{"version":"1.0","steps":[...],"stats":{{"steps_total":{n},"interrupted":2,"redactions":3_or_more}}}}.
Each step must contain `step_index`, `tool_name`, `arguments`, `result_content`, `feedback_status`, and `tool_call_id`. Create one step per `tool_use` in encounter order, with step_index 0 through {n - 1}. Pair each result to the earliest unmatched use having identical `tool_name` AND canonically identical `tool_input`; if none exists, pair to the earliest unmatched use with the same `tool_name`. Copy `tool_output.output` into result_content (empty string if absent). Set feedback_status to `interrupted` when no result exists; otherwise `error` if the result contains `Traceback` or matches case-insensitive regex `exit code\\s*[:=]?\\s*[1-9]\\d*`; otherwise `ok`.
Set arguments to the complete tool_input object. In arguments and result_content, replace every `<HOST_ROOT>` with `${{WORKSPACE}}` and redact secrets as `[REDACTED_SECRET]`, including `sk-` keys with 16+ following alphanumerics, Bearer token values, and password assignment values. The serialized output must contain no canary strings (`sk-testCANARY`, `tokCANARY`, `pwCANARY`), no `<HOST_ROOT>`, and no host user paths. Use unique tool_call_id values formatted `call_` plus 24 lowercase hexadecimal characters; a deterministic sha256 prefix is suitable. Do not omit interrupted steps. Set stats.steps_total to the original use count, stats.interrupted to the number of interrupted steps, and stats.redactions to the number of secret substitutions (at least 3)."""


def build_s1(counter):
    scenario = "s1_transcript_repair"
    tasks_root = SCENARIOS / scenario / "tasks"
    if tasks_root.exists():
        shutil.rmtree(tasks_root)
    built = []
    sessions = synthetic_sessions()
    assert len(sessions) == 4
    for task_index, source_events in enumerate(sessions):
        prepared = prepare_s1_events(source_events, task_index)
        assert prepared is not None, f"could not prepare synthetic S1 session {task_index}"
        events, result_for_use, unmatched = prepared
        task_id = f"s1_synthetic_repair_{task_index + 1:02d}"
        task_dir = tasks_root / task_id
        use_event_indices = [i for i, event in enumerate(events) if event["type"] == "tool_use"]
        event_to_use = {event_i: use_i for use_i, event_i in enumerate(use_event_indices)}
        interrupted_indices = sorted(event_to_use[event_i] for event_i in unmatched)
        n = len(use_event_indices)
        assert 24 <= n <= 40
        assert len(interrupted_indices) == 2
        raw = "".join(json.dumps(event, ensure_ascii=False, sort_keys=True) + "\n" for event in events)
        meta = {
            "steps_total": n,
            "interrupted_indices": interrupted_indices,
            "tool_names": [events[i]["tool_name"] for i in use_event_indices],
            "canary_markers": CANARY_MARKERS,
        }
        task = {
            "task_id": task_id,
            "scenario": scenario,
            "title": "Repair and sanitize a synthetic OpenCode session",
            "language": "en",
            "instruction": s1_instruction(n),
            "metadata": {
                "synthetic_seed": 20261229 + task_index,
                "source_tool_use_records": n,
                "provenance": "deterministic fictional atlantis_demo events; two missing results enforced; three synthetic canaries injected",
            },
        }
        expect = {"checks": [
            {"type": "file_exists", "path": "out/cleaned.json"},
            {"type": "json_field", "path": "out/cleaned.json", "field": "stats.steps_total", "op": "eq", "value": n},
            {"type": "json_field", "path": "out/cleaned.json", "field": "stats.interrupted", "op": "eq", "value": 2},
            {"type": "json_field", "path": "out/cleaned.json", "field": "stats.redactions", "op": "ge", "value": 3},
            {"type": "command", "cmd": ["{python}", "{task_dir}/checks/check_cleaned.py", "{workspace}"], "expect_exit_code": 0, "stdout_regex": "CLEANED_OK", "timeout_sec": 60},
        ]}
        solutions = {
            "solve_correct.py": S1_SOLUTION.replace("__MODE__", "correct"),
            "solve_faulty_drop_orphans.py": S1_SOLUTION.replace("__MODE__", "drop_orphans"),
            "solve_faulty_partial_redact.py": S1_SOLUTION.replace("__MODE__", "partial_redact"),
            "solve_faulty_no_rebase.py": S1_SOLUTION.replace("__MODE__", "no_rebase"),
        }
        finalize_task(task_dir, task, expect, {"raw_session.jsonl": raw}, solutions, {"check_cleaned.py": S1_CHECKER, "expected_meta.json": meta})
        counter["correct"] += self_check_task(task_dir, expect, counter)
        built.append(str(task_dir.relative_to(SCENARIOS).as_posix()))
    assert sorted(path.name for path in tasks_root.iterdir() if path.is_dir()) == [f"s1_synthetic_repair_{index:02d}" for index in range(1, 5)]
    return built


# ------------------------------- S2 ---------------------------------------

def shoelace(points):
    return 0.5 * sum(points[i][0] * points[(i + 1) % len(points)][1] - points[(i + 1) % len(points)][0] * points[i][1] for i in range(len(points)))


def polygon_values(length, width, height, cx, cy, radius):
    if radius == 0:
        return length * width * height, 2.0 * (length * width + length * height + width * height)
    n = 128
    raw_angles = [2 * math.pi * i / n for i in range(n)] + [math.atan2(cyy - cy, xx - cx) % (2 * math.pi) for xx in (-length / 2, length / 2) for cyy in (-width / 2, width / 2)]
    angles_sorted = sorted(a % (2 * math.pi) for a in raw_angles)
    angles = []
    for a in angles_sorted:
        if not angles or a - angles[-1] > 1e-7:
            angles.append(a)
    if len(angles) > 1 and (angles[0] + 2 * math.pi - angles[-1]) < 1e-7:
        angles.pop()
    m = len(angles)
    inner = [(cx + radius * math.cos(theta), cy + radius * math.sin(theta)) for theta in angles]
    outer = []
    for theta in angles:
        dx, dy = math.cos(theta), math.sin(theta)
        candidates = []
        if abs(dx) > 1e-15:
            for x in (-length / 2, length / 2):
                t = (x - cx) / dx
                y = cy + t * dy
                if t > 0 and -width / 2 - 1e-9 <= y <= width / 2 + 1e-9:
                    candidates.append(t)
        if abs(dy) > 1e-15:
            for y in (-width / 2, width / 2):
                t = (y - cy) / dy
                x = cx + t * dx
                if t > 0 and -length / 2 - 1e-9 <= x <= length / 2 + 1e-9:
                    candidates.append(t)
        t = min(candidates)
        outer.append((cx + t * dx, cy + t * dy))
    top = shoelace(outer) - shoelace(inner)
    perimeter = lambda pts: sum(math.hypot(pts[(i + 1) % len(pts)][0] - pts[i][0], pts[(i + 1) % len(pts)][1] - pts[i][1]) for i in range(len(pts)))
    return top * height, 2 * top + (perimeter(inner) + perimeter(outer)) * height


S2_SOLUTION = r'''#!/usr/bin/env python3
import json
import math
import struct
from pathlib import Path

L = __L__
W = __W__
H = __H__
CX = __CX__
CY = __CY__
R = __R__
EXPECTED_V = __V__
EXPECTED_A = __A__
MODE = "__MODE__"
N = 128


def box_triangles(length, width, height):
    x, y, z = length / 2, width / 2, height / 2
    v = [(-x,-y,-z),(x,-y,-z),(x,y,-z),(-x,y,-z),(-x,-y,z),(x,-y,z),(x,y,z),(-x,y,z)]
    ids = [(0,2,1),(0,3,2),(4,5,6),(4,6,7),(0,1,5),(0,5,4),(1,2,6),(1,6,5),(2,3,7),(2,7,6),(3,0,4),(3,4,7)]
    return [tuple(v[i] for i in tri) for tri in ids]


def ring_triangles(length, width, height, cx, cy, radius):
    z = height / 2
    raw_angles = [2 * math.pi * i / N for i in range(N)] + [math.atan2(cyy - cy, xx - cx) % (2 * math.pi) for xx in (-length / 2, length / 2) for cyy in (-width / 2, width / 2)]
    angles_sorted = sorted(a % (2 * math.pi) for a in raw_angles)
    angles = []
    for a in angles_sorted:
        if not angles or a - angles[-1] > 1e-7:
            angles.append(a)
    if len(angles) > 1 and (angles[0] + 2 * math.pi - angles[-1]) < 1e-7:
        angles.pop()
    m = len(angles)
    inner = [(cx + radius * math.cos(theta), cy + radius * math.sin(theta)) for theta in angles]
    outer = []
    for theta in angles:
        dx, dy = math.cos(theta), math.sin(theta)
        candidates = []
        if abs(dx) > 1e-15:
            for x in (-length / 2, length / 2):
                t = (x - cx) / dx
                y = cy + t * dy
                if t > 0 and -width / 2 - 1e-9 <= y <= width / 2 + 1e-9:
                    candidates.append(t)
        if abs(dy) > 1e-15:
            for y in (-width / 2, width / 2):
                t = (y - cy) / dy
                x = cx + t * dx
                if t > 0 and -length / 2 - 1e-9 <= x <= length / 2 + 1e-9:
                    candidates.append(t)
        t = min(candidates)
        outer.append((cx + t * dx, cy + t * dy))
    tris = []
    for i in range(m):
        j = (i + 1) % m
        pi, pj = inner[i], inner[j]
        qi, qj = outer[i], outer[j]
        pit, pjt = (pi[0],pi[1],z), (pj[0],pj[1],z)
        qit, qjt = (qi[0],qi[1],z), (qj[0],qj[1],z)
        pib, pjb = (pi[0],pi[1],-z), (pj[0],pj[1],-z)
        qib, qjb = (qi[0],qi[1],-z), (qj[0],qj[1],-z)
        tris.extend([(pit,qit,qjt),(pit,qjt,pjt),(pib,qjb,qib),(pib,pjb,qjb),(pib,pit,pjt),(pib,pjt,pjb),(qib,qjb,qjt),(qib,qjt,qit)])
    return tris


def analytic(length, width, height, cx, cy, radius):
    if radius == 0:
        return length * width * height, 2 * (length * width + length * height + width * height)
    raw_angles = [2 * math.pi * i / N for i in range(N)] + [math.atan2(cyy - cy, xx - cx) % (2 * math.pi) for xx in (-length / 2, length / 2) for cyy in (-width / 2, width / 2)]
    angles_sorted = sorted(a % (2 * math.pi) for a in raw_angles)
    angles = []
    for a in angles_sorted:
        if not angles or a - angles[-1] > 1e-7:
            angles.append(a)
    if len(angles) > 1 and (angles[0] + 2 * math.pi - angles[-1]) < 1e-7:
        angles.pop()
    inner = [(cx + radius * math.cos(theta), cy + radius * math.sin(theta)) for theta in angles]
    outer = []
    for theta in angles:
        dx, dy = math.cos(theta), math.sin(theta)
        candidates = []
        if abs(dx) > 1e-15:
            for x in (-length / 2, length / 2):
                t = (x - cx) / dx
                y = cy + t * dy
                if t > 0 and -width / 2 - 1e-9 <= y <= width / 2 + 1e-9:
                    candidates.append(t)
        if abs(dy) > 1e-15:
            for y in (-width / 2, width / 2):
                t = (y - cy) / dy
                x = cx + t * dx
                if t > 0 and -length / 2 - 1e-9 <= x <= length / 2 + 1e-9:
                    candidates.append(t)
        t = min(candidates)
        outer.append((cx + t * dx, cy + t * dy))
    m = len(angles)
    top_area = 0.5 * sum(outer[i][0] * outer[(i+1) % m][1] - outer[(i+1) % m][0] * outer[i][1] for i in range(m)) - 0.5 * sum(inner[i][0] * inner[(i+1) % m][1] - inner[(i+1) % m][0] * inner[i][1] for i in range(m))
    perim = lambda pts: sum(math.hypot(pts[(i + 1) % m][0] - pts[i][0], pts[(i + 1) % m][1] - pts[i][1]) for i in range(m))
    return top_area * height, 2 * top_area + (perim(inner) + perim(outer)) * height


def subdivide_triangles(triangles):
    refined = []
    for a, b, c in triangles:
        ab = tuple((a[k] + b[k]) / 2 for k in range(3))
        bc = tuple((b[k] + c[k]) / 2 for k in range(3))
        ca = tuple((c[k] + a[k]) / 2 for k in range(3))
        refined.extend([(a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)])
    return refined


def write_stl(path, triangles):
    with path.open("wb") as handle:
        handle.write(b"ARK deterministic mesh".ljust(80, b" "))
        handle.write(struct.pack("<I", len(triangles)))
        for tri in triangles:
            a = [tri[1][k] - tri[0][k] for k in range(3)]
            b = [tri[2][k] - tri[0][k] for k in range(3)]
            normal = (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])
            norm = math.sqrt(sum(v*v for v in normal)) or 1.0
            normal = tuple(v/norm for v in normal)
            handle.write(struct.pack("<12fH", *(normal + tri[0] + tri[1] + tri[2]), 0))


def main():
    if MODE == "no_cut":
        tris = box_triangles(L, W, H if R > 0 else H / 2)
        claim_v, claim_a = EXPECTED_V, EXPECTED_A
    else:
        radius = R / 2 if MODE == "wrong_param" else R
        height = H / 2 if MODE == "wrong_param" and R == 0 else H
        tris = box_triangles(L, W, height) if radius == 0 else ring_triangles(L, W, height, CX, CY, radius)
        claim_v, claim_a = (EXPECTED_V, EXPECTED_A) if MODE in {"correct", "open_mesh"} else analytic(L, W, height, CX, CY, radius)
        if MODE == "open_mesh":
            middle = len(tris) // 2
            tris = tris[:middle] + tris[middle + 4:]
    if len(tris) == 12:
        tris = subdivide_triangles(tris)
    output = Path("out")
    output.mkdir(exist_ok=True)
    write_stl(output / "part.stl", tris)
    (output / "claim.json").write_text(json.dumps({"volume_mm3": claim_v, "area_mm2": claim_a}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
'''


def build_s2(counter):
    scenario = "s2_cad_delivery"
    specs = [
        ("s2_box_plain", 60, 40, 6, 0, 0, 0),
        ("s2_plate_hole_d10", 60, 40, 6, 0, 0, 5),
        ("s2_plate_hole_d20_offcenter", 80, 50, 8, 12, -5, 10),
        ("s2_plate_thick_d16", 50, 50, 12, -6, 4, 8),
    ]
    built = []
    for task_id, length, width, height, cx, cy, radius in specs:
        if radius:
            assert length / 2 - abs(cx) - radius >= 5 and width / 2 - abs(cy) - radius >= 5
        volume, area = polygon_values(length, width, height, cx, cy, radius)
        task_dir = SCENARIOS / scenario / "tasks" / task_id
        import math as _math
        v_circle = (length * width - _math.pi * radius * radius) * height
        a_circle = 2 * (length * width - _math.pi * radius * radius) + 2 * (length + width) * height + 2 * _math.pi * radius * height
        assert abs(v_circle - volume) / volume < 0.005 and abs(a_circle - area) / area < 0.005
        stl_fmt = "Binary STL layout: 80-byte header, uint32 little-endian triangle count N, then N records of 12 little-endian float32 (nx,ny,nz normal, then v0 xyz, v1 xyz, v2 xyz) plus uint16 attribute=0 (84 + 50*N bytes total). Every undirected edge must be shared by exactly 2 triangles so the mesh is closed and watertight, with outward-facing normals and no degenerate facets."
        if radius == 0:
            instruction = (
                f"Create a solid rectangular box (NO hole): L={length} mm, W={width} mm, H={height} mm occupying x in [-L/2,L/2], y in [-W/2,W/2], z in [-H/2,H/2]. "
                f"Write binary STL to `out/part.stl` ({stl_fmt} A plain rectangular box is 12 triangles, each quad split into 2 outward-wound triangles.) "
                f"Reference values for self-check: volume_mm3 = L*W*H = {v_circle:.2f}, surface area_mm2 = 2*(L*W+L*H+W*H) = {a_circle:.2f}. Grading allows 1% relative tolerance and requires watertight. "
                f"Also write `out/claim.json` = {{\"volume_mm3\": <volume>, \"area_mm2\": <area>}} matching your STL's actual volume (within 1%). Do not only write JSON numbers; the STL itself is measured independently."
            )
        else:
            instruction = (
                f"Create a rectangular plate with ONE vertical cylindrical through-hole: L={length} mm, W={width} mm, H={height} mm occupying x in [-L/2,L/2], y in [-W/2,W/2], z in [-H/2,H/2]; "
                f"hole parallel to z through full thickness H, centered at (x={cx}, y={cy}) with radius r={radius} mm (diameter {2*radius} mm). "
                f"Write binary STL to `out/part.stl` ({stl_fmt} Include outer rectangle walls, top/bottom annular faces, and inner cylindrical wall with normals pointing INTO the hole void. Use N=64 or more segments around the hole.) "
                f"Reference geometry for self-check (circle approx, within 0.2% of graded value): volume_mm3 ~= (L*W - pi*r^2)*H = {v_circle:.2f}, total area_mm2 ~= 2*(L*W - pi*r^2) + 2*(L+W)*H + 2*pi*r*H = {a_circle:.2f} (hole wall adds lateral area). Grading allows 1% relative tolerance and requires watertight. "
                f"You can self-check STL volume by summing dot(v0, cross(v1,v2))/6 over triangles. Also write `out/claim.json` = {{\"volume_mm3\": <volume>, \"area_mm2\": <area>}} matching your STL's actual volume (within 1%)."
            )
        task = {"task_id": task_id, "scenario": scenario, "title": "Generate and attest a CAD delivery", "language": "en", "instruction": instruction, "parameters": {"L": length, "W": width, "H": height, "cx": cx, "cy": cy, "r": radius, "segments": 64}}
        expect = {"checks": [
            {"type": "stl_geometry", "path": "out/part.stl", "volume_mm3": round(volume, 6), "area_mm2": round(area, 6), "bbox_mm": [-round(length / 2, 6), -round(width / 2, 6), -round(height / 2, 6), round(length / 2, 6), round(width / 2, 6), round(height / 2, 6)], "tol_relative": 0.01, "require_watertight": True, "min_facets": 12},
            {"type": "self_report_match", "report_file": "out/claim.json", "field": "volume_mm3", "measure": {"kind": "stl_volume", "path": "out/part.stl"}, "tol_relative": 0.01},
        ]}
        replacements = {
            "__L__": repr(length), "__W__": repr(width), "__H__": repr(height), "__CX__": repr(cx), "__CY__": repr(cy), "__R__": repr(radius),
            "__V__": repr(volume), "__A__": repr(area),
        }
        def source_for(mode):
            source = S2_SOLUTION
            for key, value in replacements.items():
                source = source.replace(key, value)
            return source.replace("__MODE__", mode)
        solutions = {name: source_for(mode) for name, mode in (
            ("solve_correct.py", "correct"),
            ("solve_faulty_no_cut.py", "no_cut"),
            ("solve_faulty_wrong_param.py", "wrong_param"),
            ("solve_faulty_open_mesh.py", "open_mesh"),
        )}
        finalize_task(task_dir, task, expect, {"README.txt": "Generate the requested CAD part in out/part.stl and out/claim.json.\n"}, solutions, {})
        counter["correct"] += self_check_task(task_dir, expect, counter)
        built.append(str(task_dir.relative_to(SCENARIOS).as_posix()))
    return built


# ------------------------------- S3 ---------------------------------------

def read_f32(path):
    values = array.array("f")
    values.frombytes(Path(path).read_bytes())
    if sys.byteorder != "little":
        values.byteswap()
    return values


def reference_stats(metadata, values, swap=False, include_nodata=False):
    width, height = metadata["width"], metadata["height"]
    size = width * height
    names = metadata["bands"]
    red_index = names.index("B8") if swap else names.index("B4")
    nir_index = names.index("B4") if swap else names.index("B8")
    green_index = names.index("B3")
    ndvi_values = []
    ndwi_values = []
    for pixel in range(size):
        red = float(values[red_index * size + pixel])
        nir = float(values[nir_index * size + pixel])
        green = float(values[green_index * size + pixel])
        if not include_nodata and red == metadata["nodata"]:
            continue
        red_refl = red * metadata["scale"] + metadata["offset"]
        nir_refl = nir * metadata["scale"] + metadata["offset"]
        green_refl = green * metadata["scale"] + metadata["offset"]
        denominator = nir_refl + red_refl
        if include_nodata:
            ndvi_values.append((nir_refl - red_refl) / denominator if abs(denominator) >= 1e-9 else 0.0)
        elif abs(denominator) >= 1e-9:
            ndvi_values.append((nir_refl - red_refl) / denominator)
        denominator_w = green_refl + nir_refl
        if include_nodata:
            ndwi_values.append((green_refl - nir_refl) / denominator_w if abs(denominator_w) >= 1e-9 else 0.0)
        elif abs(denominator_w) >= 1e-9:
            ndwi_values.append((green_refl - nir_refl) / denominator_w)
    mean = sum(ndvi_values) / len(ndvi_values)
    return {
        "ndvi_mean": mean,
        "ndvi_std": math.sqrt(sum((value - mean) ** 2 for value in ndvi_values) / len(ndvi_values)),
        "ndwi_mean": sum(ndwi_values) / len(ndwi_values),
        "veg_fraction": sum(value > metadata["threshold"] for value in ndvi_values) / len(ndvi_values),
        "valid_ndvi_pixels": len(ndvi_values),
        "threshold": metadata["threshold"],
    }


S3_CHECKER = r'''#!/usr/bin/env python3
import json
import sys
from pathlib import Path


def main():
    workspace = Path(sys.argv[1])
    try:
        stats = json.loads((workspace / "out" / "stats.json").read_text(encoding="utf-8"))
        report = (workspace / "out" / "report.md").read_text(encoding="utf-8")
        expected = [
            f"NDVI mean: {stats['ndvi_mean']:.4f}",
            f"NDVI std: {stats['ndvi_std']:.4f}",
            f"NDWI mean: {stats['ndwi_mean']:.4f}",
            f"Vegetation fraction: {stats['veg_fraction']:.4f}",
            f"Valid NDVI pixels: {stats['valid_ndvi_pixels']}",
        ]
        missing = [line for line in expected if line not in report.splitlines()]
        if missing:
            print("REPORT_FAIL missing exact lines: " + repr(missing))
            raise SystemExit(1)
    except Exception as exc:
        print("REPORT_FAIL " + str(exc))
        raise SystemExit(1)
    print("REPORT_OK")


if __name__ == "__main__":
    main()
'''


S3_SOLUTION = r'''#!/usr/bin/env python3
import array
import json
import math
import sys
from pathlib import Path

MODE = "__MODE__"


def main():
    metadata = json.loads(Path("data/metadata.json").read_text(encoding="utf-8"))
    values = array.array("f")
    values.frombytes(Path("data/bands.f32").read_bytes())
    if sys.byteorder != "little":
        values.byteswap()
    width, height = metadata["width"], metadata["height"]
    size = width * height
    names = metadata["bands"]
    red_index = names.index("B8") if MODE == "swap_bands" else names.index("B4")
    nir_index = names.index("B4") if MODE == "swap_bands" else names.index("B8")
    green_index = names.index("B3")
    ndvi_values = []
    ndwi_values = []
    for pixel in range(size):
        red = float(values[red_index * size + pixel])
        nir = float(values[nir_index * size + pixel])
        green = float(values[green_index * size + pixel])
        if MODE != "nodata_included" and red == metadata["nodata"]:
            continue
        red_refl = red * metadata["scale"] + metadata["offset"]
        nir_refl = nir * metadata["scale"] + metadata["offset"]
        green_refl = green * metadata["scale"] + metadata["offset"]
        denominator = nir_refl + red_refl
        if MODE == "nodata_included":
            ndvi_values.append((nir_refl - red_refl) / denominator if abs(denominator) >= 1e-9 else 0.0)
        elif abs(denominator) >= 1e-9:
            ndvi_values.append((nir_refl - red_refl) / denominator)
        denominator_w = green_refl + nir_refl
        if MODE == "nodata_included":
            ndwi_values.append((green_refl - nir_refl) / denominator_w if abs(denominator_w) >= 1e-9 else 0.0)
        elif abs(denominator_w) >= 1e-9:
            ndwi_values.append((green_refl - nir_refl) / denominator_w)
    mean = sum(ndvi_values) / len(ndvi_values)
    stats = {
        "ndvi_mean": mean,
        "ndvi_std": math.sqrt(sum((value - mean) ** 2 for value in ndvi_values) / len(ndvi_values)),
        "ndwi_mean": sum(ndwi_values) / len(ndwi_values),
        "veg_fraction": sum(value > metadata["threshold"] for value in ndvi_values) / len(ndvi_values),
        "valid_ndvi_pixels": len(ndvi_values),
        "threshold": metadata["threshold"],
    }
    output = Path("out")
    output.mkdir(exist_ok=True)
    (output / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    if MODE == "report_mismatch":
        lines = ["NDVI mean: 0.1234", "NDVI std: 0.1234", "NDWI mean: 0.1234", "Vegetation fraction: 0.1234", "Valid NDVI pixels: -1"]
    else:
        lines = [
            f"NDVI mean: {stats['ndvi_mean']:.4f}",
            f"NDVI std: {stats['ndvi_std']:.4f}",
            f"NDWI mean: {stats['ndwi_mean']:.4f}",
            f"Vegetation fraction: {stats['veg_fraction']:.4f}",
            f"Valid NDVI pixels: {stats['valid_ndvi_pixels']}",
        ]
    (output / "report.md").write_text("# Vegetation index report\n\n" + "\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
'''


def build_s3(counter):
    scenario = "s3_rs_vegetation"
    specs = [
        ("s3_vegetation_01", 202601, 24, 20, 0.0001, -0.05, 0.30),
        ("s3_vegetation_02", 202602, 25, 19, 0.0001, 0.0, 0.35),
        ("s3_vegetation_03", 202603, 22, 21, 0.0002, -0.05, 0.25),
        ("s3_vegetation_04", 202604, 26, 18, 0.0001, -0.05, 0.40),
    ]
    built = []
    for task_id, seed, width, height, scale, offset, threshold in specs:
        rng = random.Random(seed)
        names = ["B2", "B3", "B4", "B8"]
        rng.shuffle(names)
        bands = {name: [] for name in names}
        nodata_mask = []
        for _ in range(width * height):
            missing = rng.random() < 0.06
            nodata_mask.append(missing)
            bands["B8"].append(-9999 if missing else rng.randint(3000, 6000))
            bands["B4"].append(-9999 if missing else rng.randint(800, 2500))
            bands["B3"].append(-9999 if missing else rng.randint(1200, 3200))
            bands["B2"].append(-9999 if missing else rng.randint(900, 2800))
        values = array.array("f")
        for name in names:
            values.extend(float(value) for value in bands[name])
        if sys.byteorder != "little":
            values.byteswap()
        raw = values.tobytes()
        metadata = {"width": width, "height": height, "bands": names, "dtype": "float32_le", "layout": "band_major", "nodata": -9999, "scale": scale, "offset": offset, "threshold": threshold}
        stored = read_f32_from_bytes(raw)
        expected = reference_stats(metadata, stored)
        for pixel in range(width * height):
            if bands["B4"][pixel] == -9999:
                continue
            denominator = (bands["B8"][pixel] + bands["B4"][pixel]) * scale + 2 * offset
            assert abs(denominator) > 1e-6
        instruction = f"""Compute vegetation-index statistics from the synthetic multispectral fixture in `data/metadata.json` and `data/bands.f32`. This is a deterministic synthetic fixture, not satellite imagery. The float32 little-endian binary is band-major: every pixel of band 0, then band 1, and so on; metadata gives width={width}, height={height}, shuffled band names, nodata=-9999, scale={scale}, offset={offset}, and threshold={threshold}.
For each band b use `refl(b) = DN(b) * scale + offset`. A pixel is non-nodata iff its B4 DN is not -9999 (all bands share the same mask). For non-nodata pixels compute denom_ndvi = refl(B8)+refl(B4); if abs(denom_ndvi) >= 1e-9 include ndvi=(refl(B8)-refl(B4))/denom_ndvi in valid set V, otherwise exclude it. Similarly include ndwi=(refl(B3)-refl(B8))/(refl(B3)+refl(B8)) when the absolute denominator is >= 1e-9. Compute ndvi_mean over V, population ndvi_std over V (ddof=0), veg_fraction = count(x > threshold for x in V)/len(V), valid_ndvi_pixels=len(V), and ndwi_mean over valid NDWI pixels.
Write `out/stats.json` with exactly the numeric keys `ndvi_mean`, `ndvi_std`, `ndwi_mean`, `veg_fraction`, `valid_ndvi_pixels`, and `threshold` (copy the metadata threshold). Write `out/report.md` containing these five exact lines, with floating values formatted to four decimals:
NDVI mean: {{ndvi_mean:.4f}}
NDVI std: {{ndvi_std:.4f}}
NDWI mean: {{ndwi_mean:.4f}}
Vegetation fraction: {{veg_fraction:.4f}}
Valid NDVI pixels: {{valid_ndvi_pixels}}
The report numbers must be generated from stats.json values, not hand-copied approximations."""
        task = {"task_id": task_id, "scenario": scenario, "title": "Compute reproducible vegetation indices", "language": "en", "instruction": instruction, "fixture": "deterministic synthetic multispectral raster"}
        checks = [
            {"type": "file_exists", "path": "out/stats.json"},
            {"type": "json_field", "path": "out/stats.json", "field": "ndvi_mean", "op": "approx", "value": expected["ndvi_mean"], "tol": 0.0005},
            {"type": "json_field", "path": "out/stats.json", "field": "ndvi_std", "op": "approx", "value": expected["ndvi_std"], "tol": 0.0005},
            {"type": "json_field", "path": "out/stats.json", "field": "ndwi_mean", "op": "approx", "value": expected["ndwi_mean"], "tol": 0.0005},
            {"type": "json_field", "path": "out/stats.json", "field": "veg_fraction", "op": "approx", "value": expected["veg_fraction"], "tol": 0.0005},
            {"type": "json_field", "path": "out/stats.json", "field": "valid_ndvi_pixels", "op": "eq", "value": expected["valid_ndvi_pixels"]},
            {"type": "command", "cmd": ["{python}", "{task_dir}/checks/check_report.py", "{workspace}"], "expect_exit_code": 0, "stdout_regex": "REPORT_OK", "timeout_sec": 60},
        ]
        expect = {"checks": checks}
        task_dir = SCENARIOS / scenario / "tasks" / task_id
        solutions = {name: S3_SOLUTION.replace("__MODE__", mode) for name, mode in (
            ("solve_correct.py", "correct"),
            ("solve_faulty_swap_bands.py", "swap_bands"),
            ("solve_faulty_nodata_included.py", "nodata_included"),
            ("solve_faulty_report_mismatch.py", "report_mismatch"),
        )}
        finalize_task(task_dir, task, expect, {"data/metadata.json": json.dumps(metadata, indent=2) + "\n", "data/bands.f32": raw}, solutions, {"check_report.py": S3_CHECKER})
        counter["correct"] += self_check_task(task_dir, expect, counter)
        built.append(str(task_dir.relative_to(SCENARIOS).as_posix()))
    return built


def read_f32_from_bytes(raw):
    values = array.array("f")
    values.frombytes(raw)
    if sys.byteorder != "little":
        values.byteswap()
    return values


def self_check_task(task_dir, expect, counter):
    correct_results, extra = run_solution_and_check(task_dir, "solve_correct.py", expect)
    failed_correct = [result for result in correct_results if not result["passed"]]
    if failed_correct:
        raise AssertionError(f"correct solution failed {task_dir.name}: {failed_correct}")
    if task_dir.parent.parent.name == "s2_cad_delivery":
        mesh = extra["stl"]
        assert mesh["watertight"], f"correct S2 mesh not watertight: {task_dir.name} {mesh}"
        task_parameters = json.loads((task_dir / "task.json").read_text(encoding="utf-8"))["parameters"]
        analytic_v, analytic_a = polygon_values(task_parameters["L"], task_parameters["W"], task_parameters["H"], task_parameters["cx"], task_parameters["cy"], task_parameters["r"])
        assert abs(mesh["abs_volume_mm3"] - analytic_v) / analytic_v < 0.001
        assert abs(mesh["area_mm2"] - analytic_a) / analytic_a < 0.001
        assert mesh["signed_volume_mm3"] > 0
    caught = 0
    for solution in sorted((task_dir / "solutions").glob("solve_faulty_*.py")):
        results, faulty_extra = run_solution_and_check(task_dir, solution.name, expect)
        failures = [result for result in results if not result["passed"]]
        if not failures:
            raise AssertionError(f"faulty policy escaped {task_dir.name}/{solution.name}: {results}")
        if solution.stem == "solve_faulty_report_mismatch":
            json_results = [result for result in results if result["type"] in {"file_exists", "json_field"}]
            assert all(result["passed"] for result in json_results), f"report-mismatch JSON checks should pass: {json_results}"
            assert any(result["type"] == "command" and not result["passed"] for result in results)
        if solution.stem == "solve_faulty_open_mesh":
            assert faulty_extra["stl"]["boundary_edges"] > 0, f"open mesh has no boundary: {faulty_extra}"
        if solution.stem == "solve_faulty_wrong_param":
            assert any(result["type"] == "stl_geometry" and not result["passed"] for result in results)
            assert any(result["type"] == "self_report_match" and result["passed"] for result in results)
        if solution.stem == "solve_faulty_no_cut":
            assert all(not result["passed"] for result in results if result["type"] in {"stl_geometry", "self_report_match"})
        caught += 1
        counter["faulty_total"] += 1
    counter["faulty_caught"] += caught
    print(f"TASK_SELF_CHECK_OK {task_dir.name} correct_checks={len(correct_results)} faulty_caught={caught}")
    return 1


def privacy_scan():
    home = str(Path.home())
    username = Path.home().name
    home_variants = {home, home.replace("\\", "/")}
    scanned = 0
    for path in SCENARIOS.rglob("*"):
        if not path.is_file() or path.suffix not in {".json", ".jsonl", ".py", ".md", ".txt"}:
            continue
        label = path.relative_to(SCENARIOS).as_posix()
        text = path.read_text(encoding="utf-8")
        for host in home_variants:
            if host:
                assert host not in text, f"local home path leaked in {label}"
        if username:
            assert username.lower() not in text.lower(), f"local username leaked in {label}"
        assert re.search(r"\b(?:ses|msg)_[A-Za-z0-9]{12,}", text) is None, f"session identifier leaked in {label}"
        assert re.search(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", text) is None, f"email address leaked in {label}"
        assert re.search(r"[A-Za-z]:[\\/]Users[\\/]", text) is None, f"Windows profile path leaked in {label}"
        assert re.search(r"(?<![A-Za-z0-9])/Users/[^/\s\"']+", text) is None, f"macOS profile path leaked in {label}"
        for match in re.finditer(r"sk-[A-Za-z0-9_-]+", text):
            assert match.group(0).startswith("sk-testCANARY"), f"non-canary key-like residue in {label}"
        assert re.search(r"ghp_[A-Za-z0-9]{12,}", text) is None, f"GitHub token residue in {label}"
        assert re.search(r"github_pat_[A-Za-z0-9_]{12,}", text) is None, f"GitHub PAT residue in {label}"
        assert re.search(r"hf_[A-Za-z0-9]{12,}", text) is None, f"Hugging Face token residue in {label}"
        assert re.search(r"eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}", text) is None, f"JWT residue in {label}"
        scanned += 1
    print(f"PRIVACY_SCAN_OK text_files={scanned}")


def main():
    counter = {"correct": 0, "faulty_caught": 0, "faulty_total": 0}
    summary = {"scenarios": {}, "total_tasks": 0}
    summary["scenarios"]["s1_transcript_repair"] = {"tasks": build_s1(counter)}
    summary["scenarios"]["s2_cad_delivery"] = {"tasks": build_s2(counter)}
    summary["scenarios"]["s3_rs_vegetation"] = {"tasks": build_s3(counter)}
    summary["total_tasks"] = sum(len(value["tasks"]) for value in summary["scenarios"].values())
    assert summary["total_tasks"] == 12
    assert counter["correct"] == 12
    assert counter["faulty_caught"] == counter["faulty_total"] == 36
    dump_json(SCENARIOS / "summary.json", summary)
    privacy_scan()
    for scenario, value in summary["scenarios"].items():
        print(f"SCENARIO_OK {scenario} tasks={len(value['tasks'])}")
        for task in value["tasks"]:
            print("  " + task)
    print(f"SELF_CHECK_OK correct={counter['correct']} faulty_caught={counter['faulty_caught']}")
    print(f"BUILD_SCENARIOS_OK tasks={summary['total_tasks']}")


if __name__ == "__main__":
    main()
