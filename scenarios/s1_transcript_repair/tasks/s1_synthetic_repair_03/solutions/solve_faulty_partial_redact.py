#!/usr/bin/env python3
import hashlib
import json
import re
from pathlib import Path

MODE = "partial_redact"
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
