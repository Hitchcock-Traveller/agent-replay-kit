#!/usr/bin/env python3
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
