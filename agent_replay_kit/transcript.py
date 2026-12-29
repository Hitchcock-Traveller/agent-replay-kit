"""Transcript normalization, deterministic redaction/rebasing, and corpus scans."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from .schema import make_tool_call_id, new_trajectory
from .workspace import sha256_bytes, sha256_file

_SECRET_PATTERNS = (
    re.compile(r"sk-[A-Za-z0-9_\-]{16,}"),
    re.compile(r"ghp_[A-Za-z0-9]{20,}"),
    re.compile(r"github_pat_[A-Za-z0-9_]{20,}"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"\bhf_[A-Za-z0-9]{20,}"),
    re.compile(r"\beyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{5,}"),
    re.compile(r"\bAIza[0-9A-Za-z_\-]{35}"),
    re.compile(r"\bxox[baprs]-[A-Za-z0-9\-]{10,}"),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----"),
)
_BEARER_RE = re.compile(r"Bearer\s+[A-Za-z0-9._\-]{12,}")
# Prefix `(?:^|[^A-Za-z0-9])` matches underscore separators too (unlike \b which treats _ as a
# word char and misses ZHIPU_API_KEY=, HF_TOKEN=, MINIMAX_API_KEY=, AWS_SECRET_ACCESS_KEY=).
# Value char class excludes '[' and ']' so [REDACTED_SECRET] never re-matches (idempotent).
_CREDENTIAL_RE = re.compile(
    r"((?:^|[^A-Za-z0-9])(?:[A-Za-z0-9]+[_-])*(?i:api[_-]?key|apikey|access[_-]?key|secret(?:[_-]?key)?|token|password|passwd))"
    r"(\s*[\"']?\s*[:=]\s*[\"']?)([^\[\]\"'\s,}]{6,})",
    re.MULTILINE,
)


def redact_text(text: str) -> tuple[str, int]:
    """Redact common credentials; the operation is deliberately idempotent."""
    if not isinstance(text, str):
        text = str(text)
    count = 0
    for pattern in _SECRET_PATTERNS:
        text, substitutions = pattern.subn("[REDACTED_SECRET]", text)
        count += substitutions
    text, substitutions = _BEARER_RE.subn("Bearer [REDACTED_SECRET]", text)
    count += substitutions

    def hide_credential(match: re.Match[str]) -> str:
        nonlocal count
        count += 1
        return match.group(1) + match.group(2) + "[REDACTED_SECRET]"

    text = _CREDENTIAL_RE.sub(hide_credential, text)
    return text, count


def _rebase_string(text: str, prefixes: list[str]) -> tuple[str, int]:
    count = 0
    for prefix in prefixes:
        variants = {prefix, prefix.replace("\\", "/"), prefix.replace("/", "\\")}
        for variant in sorted(variants, key=len, reverse=True):
            if not variant:
                continue
            flags = re.IGNORECASE if re.match(r"^[A-Za-z]:", variant) else 0
            text, substitutions = re.subn(re.escape(variant), "${WORKSPACE}", text, flags=flags)
            count += substitutions
    # Any remaining user-home occurrences that were NOT part of an explicit workspace
    # prefix are anonymized to <HOME> (never mislabeled as ${WORKSPACE}).
    home = str(Path.home())
    for variant in sorted({home, home.replace("\\", "/")}, key=len, reverse=True):
        if len(variant) >= 5:
            text = re.sub(re.escape(variant), "<HOME>", text, flags=re.IGNORECASE if variant[1:2] == ":" else 0)
    if "${WORKSPACE}" in text:
        marker = "${WORKSPACE}"
        pieces = text.split(marker)
        text = pieces[0] + "".join(marker + piece.replace("\\", "/") for piece in pieces[1:])
    return text, count


def rebase_value(value: Any, prefixes: list[str] | None = None) -> tuple[Any, int]:
    """Recursively replace host path prefixes in strings, including object keys."""
    if prefixes is None:
        prefixes = [str(Path.home())]
    clean = [str(prefix) for prefix in prefixes if len(str(prefix)) >= 5]
    if isinstance(value, dict):
        result: dict[Any, Any] = {}
        total = 0
        for key, item in value.items():
            new_key = key
            if isinstance(key, str):
                new_key, key_count = _rebase_string(key, clean)
                total += key_count
            new_item, item_count = rebase_value(item, clean)
            result[new_key] = new_item
            total += item_count
        return result, total
    if isinstance(value, list):
        total = 0
        result_list = []
        for item in value:
            rebased, count = rebase_value(item, clean)
            result_list.append(rebased)
            total += count
        return result_list, total
    if isinstance(value, tuple):
        rebased, count = rebase_value(list(value), clean)
        return tuple(rebased), count
    if isinstance(value, str):
        return _rebase_string(value, clean)
    return value, 0


_DANGEROUS_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"rm\s+-[a-z]*r", "recursive removal"),
    (r"remove-item", "Remove-Item"),
    (r"\brmdir\b", "rmdir"),
    (r"\bdel\b", "del"),
    (r"\brd\b", "rd"),
    (r"\bformat\b", "format"),
    (r"mkfs", "mkfs"),
    (r"taskkill", "taskkill"),
    (r"stop-process", "Stop-Process"),
    (r"pkill", "pkill"),
    (r"\bkill\b", "kill"),
    (r"shutdown", "shutdown"),
    (r"reboot", "reboot"),
    (r"\breg\b", "registry modification"),
    (r"schtasks", "scheduled tasks"),
    (r"\bsetx\b", "persistent environment modification"),
    (r"net\s+user", "user management"),
    (r"takeown", "ownership modification"),
    (r"icacls", "ACL modification"),
    (r"git\s+push", "git push"),
    (r"git\s+reset\s+--hard", "hard git reset"),
    (r"git\s+clean", "git clean"),
    (r"\bcurl\b", "network download"),
    (r"\bwget\b", "network download"),
    (r"invoke-webrequest", "network request"),
    (r"invoke-restmethod", "network request"),
    (r"\biwr\b", "network request"),
    (r"\birm\b", "network request"),
    (r"pip(3)?\s+(install|uninstall)", "package installation"),
    (r"uv\s+pip", "package installation"),
    (r"npm\s+(install|i\b)", "package installation"),
    (r"\bnpx\b", "package execution"),
)
_ALLOWED_EXECUTABLES = {
    "python", "python3", "py", "ls", "dir", "cat", "type", "echo", "head",
    "tail", "wc", "grep", "findstr", "mkdir", "pwd",
}


def _command_tokens(command: str) -> list[str]:
    try:
        tokens = shlex.split(command, posix=False)
    except ValueError:
        tokens = command.split()
    return [token.strip("\"'") for token in tokens if token.strip("\"'")]


def is_dangerous_command(cmd: str) -> tuple[bool, str]:
    """Conservatively classify commands before any sandbox re-execution."""
    if not isinstance(cmd, str) or not cmd.strip():
        return True, "empty command"
    checked = cmd.replace("${WORKSPACE}", "WS")
    for pattern, reason in _DANGEROUS_PATTERNS:
        if re.search(pattern, checked, re.IGNORECASE):
            return True, reason
    if any(character in checked for character in "|><"):
        return True, "pipe or redirection is not allowed"
    if "&&" in checked or ";" in checked:
        return True, "command chaining is not allowed"
    if re.search(r"(^|[\\/\s])\.{2}([\\/]|$)", checked):
        return True, "parent path segment is not allowed"
    if re.search(r"[A-Za-z]:[\\/]", checked) or re.search(r"/(home|Users|etc|root|var|usr|tmp)/", checked, re.IGNORECASE) or re.search(r"~[\\/]", checked):
        return True, "absolute external path is not allowed"
    tokens = _command_tokens(checked)
    if not tokens:
        return True, "empty command"
    executable = os.path.basename(tokens[0].replace("\\", "/")).lower()
    if executable.endswith(".exe"):
        executable = executable[:-4]
    if executable not in _ALLOWED_EXECUTABLES:
        return True, f"executable not in allowlist: {executable}"
    lowered = [token.lower() for token in tokens[1:]]
    if executable in {"python", "python3", "py"}:
        if "-c" in lowered:
            return True, "python -c arbitrary code is not allowed"
        if "-m" in lowered:
            module_index = lowered.index("-m")
            if module_index + 1 < len(lowered) and lowered[module_index + 1] == "pip":
                return True, "python -m pip is not allowed"
    return False, "ok"


def _parse_time(value: Any) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        try:
            return datetime.fromtimestamp(float(value), tz=timezone.utc)
        except (ValueError, OSError, OverflowError):
            return None
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc)
    except ValueError:
        return None


def _iso_time(value: Any) -> str | None:
    parsed = _parse_time(value)
    if parsed is None:
        return None
    return parsed.isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _duration_ms(start: Any, end: Any) -> float:
    first, second = _parse_time(start), _parse_time(end)
    if first is None or second is None:
        return 0.0
    return max(0.0, (second - first).total_seconds() * 1000.0)


def _event(kind: str, timestamp: Any = None, **values: Any) -> dict:
    return {"kind": kind, "timestamp": timestamp, **values}


def _iter_events(path: str | os.PathLike[str]) -> Iterator[dict]:
    """Yield normalized events from OpenCode flat and Claude nested JSONL."""
    with open(path, "r", encoding="utf-8-sig", errors="replace") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(record, dict):
                continue
            record_type = record.get("type")
            timestamp = record.get("timestamp") or record.get("time")
            if record_type in {"tool_use", "tool_result"}:
                if record_type == "tool_use":
                    yield _event(
                        "tool_use", timestamp,
                        call_id=record.get("id") or record.get("tool_call_id") or record.get("tool_use_id"),
                        name=record.get("tool_name") or record.get("name") or "unknown",
                        tool_input=record.get("tool_input", record.get("input", {})),
                    )
                else:
                    yield _event(
                        "tool_result", timestamp,
                        call_id=record.get("tool_use_id") or record.get("tool_call_id") or record.get("id"),
                        tool_output=record.get("tool_output", record.get("output", record.get("content"))),
                        name=record.get("tool_name") or record.get("name"),
                        tool_input=record["tool_input"] if "tool_input" in record else None,
                    )
                continue
            if record_type == "user" and "message" not in record:
                yield _event("user", timestamp, text=record.get("content", ""))
                continue
            message = record.get("message")
            content = message.get("content") if isinstance(message, dict) else None
            if isinstance(content, str):
                if record_type == "user":
                    yield _event("user", timestamp, text=content)
                continue
            if not isinstance(content, list):
                continue
            for block in content:
                if not isinstance(block, dict):
                    continue
                block_type = block.get("type")
                block_time = block.get("timestamp") or timestamp
                if block_type == "tool_use":
                    yield _event(
                        "tool_use", block_time,
                        call_id=block.get("id") or block.get("tool_call_id"),
                        name=block.get("name") or block.get("tool_name") or "unknown",
                        tool_input=block.get("input", block.get("tool_input", {})),
                    )
                elif block_type == "tool_result":
                    yield _event(
                        "tool_result", block_time,
                        call_id=block.get("tool_use_id") or block.get("tool_call_id") or block.get("id"),
                        tool_output=block.get("content", block.get("tool_output")),
                        name=block.get("name") or block.get("tool_name"),
                    )
                elif block_type == "text" and record_type == "user":
                    yield _event("user", block_time, text=block.get("text", ""))


def _fingerprint(name: str, tool_input: Any) -> tuple[str, str]:
    return name, json.dumps(tool_input, sort_keys=True, ensure_ascii=False, default=str)


def _result_text(tool_output: Any) -> str:
    if isinstance(tool_output, dict):
        if "output" in tool_output:
            output = tool_output["output"]
            return output if isinstance(output, str) else json.dumps(output, ensure_ascii=False, default=str)
        if "error" in tool_output:
            return str(tool_output["error"])
    if isinstance(tool_output, (dict, list)):
        return json.dumps(tool_output, ensure_ascii=False, default=str)
    if tool_output is None:
        return ""
    return str(tool_output)


def _extract_exit_code(tool_output: Any, text: str) -> int | None:
    if isinstance(tool_output, dict):
        for key in ("exit_code", "exitCode"):
            value = tool_output.get(key)
            if isinstance(value, int) and not isinstance(value, bool):
                return value
            if isinstance(value, str) and re.fullmatch(r"-?\d+", value.strip()):
                return int(value)
        metadata = tool_output.get("metadata")
        if isinstance(metadata, dict):
            value = metadata.get("exit")
            if isinstance(value, int) and not isinstance(value, bool):
                return value
    match = re.search(r"(?:exit(?:\s+code)?|Exit code)\s*[:=]?\s*(-?\d+)", text)
    return int(match.group(1)) if match else None


def _feedback_from_output(tool_output: Any, text: str) -> dict:
    exit_code = _extract_exit_code(tool_output, text)
    if exit_code is not None:
        ok = exit_code == 0
    elif isinstance(tool_output, dict) and tool_output.get("status") == "error":
        ok = False
    else:
        ok = True
    error_type = None
    if isinstance(tool_output, dict):
        raw_error_type = tool_output.get("error_type") or tool_output.get("errorType")
        if raw_error_type is not None:
            error_type = str(raw_error_type)
        elif not ok and tool_output.get("error") is not None:
            error_type = "ToolError"
    return {
        "exit_code": exit_code,
        "ok": ok,
        "status": "ok" if ok else "error",
        "error_type": error_type,
    }


def _redact_value(value: Any) -> tuple[Any, int]:
    if isinstance(value, dict):
        output: dict[Any, Any] = {}
        count = 0
        for key, item in value.items():
            new_key = key
            if isinstance(key, str):
                new_key, key_count = redact_text(key)
                count += key_count
            new_item, item_count = _redact_value(item)
            output[new_key] = new_item
            count += item_count
        return output, count
    if isinstance(value, list):
        output_list = []
        count = 0
        for item in value:
            new_item, item_count = _redact_value(item)
            output_list.append(new_item)
            count += item_count
        return output_list, count
    if isinstance(value, str):
        return redact_text(value)
    return value, 0


def normalize_transcript_file(
    path: str | os.PathLike[str],
    rebase_prefixes: list[str] | None = None,
    task_info: dict | None = None,
    redact: bool = True,
    max_output_chars: int = 32000,
) -> dict:
    """Normalize mixed/interleaved tool records into a complete trajectory."""
    source = Path(path)
    seed = str(source.resolve())
    items: list[dict] = []
    unfilled: set[int] = set()
    stats = Counter()
    user_texts: list[str] = []
    record_index = 0

    for event in _iter_events(source):
        kind = event["kind"]
        if kind == "user":
            stats["user_messages"] += 1
            if len(user_texts) < 3:
                user_texts.append(str(event.get("text", "")))
            continue
        if kind == "tool_use":
            name = str(event.get("name") or "unknown")
            call_id = event.get("call_id") or make_tool_call_id(seed, len(items))
            item = {
                "_rec_idx": record_index,
                "step_index": len(items),
                "step_id": f"s{len(items):04d}",
                "tool_call_id": str(call_id),
                "parent_step_id": None,
                "timestamp_start": _iso_time(event.get("timestamp")),
                "timestamp_end": None,
                "duration_ms": 0.0,
                "tool_name": name,
                "arguments": event.get("tool_input") if isinstance(event.get("tool_input"), dict) else {"input": event.get("tool_input")},
                "result": {"content": "", "sha256": "", "stored_sha256": "", "truncated": False, "original_bytes": 0},
                "feedback": {"exit_code": None, "ok": False, "status": "pending", "error_type": None},
                "artifacts": {"created": [], "modified": [], "deleted": []},
                "replay": {"status": None, "feedback_match": None},
            }
            item["_input_fp"] = _fingerprint(name, event.get("tool_input"))
            items.append(item)
            unfilled.add(len(items) - 1)
            stats["tool_use_records"] += 1
            record_index += 1
            continue

        record_index += 1
        stats["tool_result_records"] += 1
        tool_output = event.get("tool_output")
        text = _result_text(tool_output)
        if tool_output == {}:
            stats["empty_tool_output_dicts"] += 1
            text = "{}"
        feedback = _feedback_from_output(tool_output, text)
        result_id = event.get("call_id")
        match: int | None = None
        pairing = None
        if result_id is not None:
            for index in sorted(unfilled):
                if items[index]["tool_call_id"] == str(result_id):
                    match, pairing = index, "id_pairs"
                    break
        if match is None:
            # OpenCode flat tool_result repeats top-level tool_input; some sources
            # nest it inside tool_output. Exact input fingerprint beats per-tool FIFO.
            fp_input = event.get("tool_input")
            if fp_input is None and isinstance(tool_output, dict) and "tool_input" in tool_output:
                fp_input = tool_output["tool_input"]
            if fp_input is not None:
                name_given = bool(event.get("name"))
                ev_name = str(event.get("name") or "unknown")
                input_json = json.dumps(fp_input, sort_keys=True, ensure_ascii=False, default=str)
                for index in sorted(unfilled):
                    cand_fp = items[index]["_input_fp"]
                    if cand_fp[1] == input_json and (not name_given or cand_fp[0] == ev_name):
                        match, pairing = index, "fingerprint_pairs"
                        break
        if match is None and event.get("name"):
            for index in sorted(unfilled):
                if items[index]["tool_name"] == str(event["name"]):
                    match, pairing = index, "queue_fallback_pairs"
                    break
        if match is None:
            orphan = {
                "_rec_idx": record_index - 1,
                "step_index": len(items),
                "step_id": f"s{len(items):04d}",
                "tool_call_id": str(result_id or make_tool_call_id("orphan", len(items))),
                "parent_step_id": None,
                "timestamp_start": _iso_time(event.get("timestamp")),
                "timestamp_end": _iso_time(event.get("timestamp")),
                "duration_ms": 0.0,
                "tool_name": str(event.get("name") or "unknown"),
                "arguments": {},
                "result": {"content": text, "sha256": "", "stored_sha256": "", "truncated": False, "original_bytes": 0},
                "feedback": {"exit_code": feedback["exit_code"], "ok": False, "status": "orphan_result", "error_type": feedback["error_type"]},
                "artifacts": {"created": [], "modified": [], "deleted": []},
                "replay": {"status": None, "feedback_match": None},
            }
            items.append(orphan)
            stats["orphan_results"] += 1
            continue

        item = items[match]
        difference = (record_index - 1) - item["_rec_idx"]
        if difference == 1:
            stats["adjacent_pairs"] += 1
        elif difference > 1:
            stats["non_adjacent_pairs"] += 1
        item["result"]["content"] = text
        item["feedback"] = feedback
        item["timestamp_end"] = _iso_time(event.get("timestamp"))
        item["duration_ms"] = _duration_ms(event.get("timestamp"), item["timestamp_start"])
        # Correct argument order for duration regardless of timezone formatting.
        item["duration_ms"] = _duration_ms(item["timestamp_start"], event.get("timestamp"))
        unfilled.remove(match)
        stats["paired_total"] += 1
        stats[pairing or "queue_fallback_pairs"] += 1

    stats["unpaired_tool_calls"] = len(unfilled)
    for index in sorted(unfilled):
        items[index]["feedback"] = {"exit_code": None, "ok": False, "status": "interrupted", "error_type": "NoToolResult"}
        items[index]["result"]["content"] = "[ENV INTERRUPTED: no tool result recorded]"

    redactions = 0
    path_rebases = 0
    seen_call_ids: set[str] = set()
    for index, item in enumerate(items):
        item["step_index"] = index
        item["step_id"] = f"s{index:04d}"
        item.pop("_rec_idx", None)
        item.pop("_input_fp", None)
        call_id = item["tool_call_id"]
        if item["feedback"]["status"] != "orphan_result":
            if call_id in seen_call_ids:
                call_id = f"{call_id}_{index}"
                item["tool_call_id"] = call_id
            seen_call_ids.add(call_id)
        if redact:
            item["arguments"], count = _redact_value(item["arguments"])
            redactions += count
            item["result"]["content"], count = redact_text(item["result"]["content"])
            redactions += count
        item["arguments"], count = rebase_value(item["arguments"], rebase_prefixes)
        path_rebases += count
        item["result"]["content"], count = _rebase_string(item["result"]["content"], [str(p) for p in (rebase_prefixes if rebase_prefixes is not None else [str(Path.home())]) if len(str(p)) >= 5])
        path_rebases += count
        content = item["result"]["content"]
        full_bytes = content.encode("utf-8")
        item["result"]["sha256"] = sha256_bytes(full_bytes)
        item["result"]["original_bytes"] = len(full_bytes)
        stored = content[:max_output_chars]
        item["result"]["stored_sha256"] = sha256_bytes(stored.encode("utf-8"))
        item["result"]["truncated"] = len(stored) != len(content)
        item["result"]["content"] = stored

    samples = []
    for text in user_texts:
        if redact:
            text, count = redact_text(text)
            redactions += count
        text, count = rebase_value(text, rebase_prefixes)
        path_rebases += count
        samples.append(text[:500])

    task = dict(task_info or {})
    source_hasher = hashlib.sha256()
    with open(source, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            source_hasher.update(chunk)
    source_hasher.update(str(task.get("task_id", "adhoc")).encode("utf-8"))
    source_stats = {
        "kind": "transcript_import",
        "source_file_sha256": sha256_file(source),
        "redactions_applied": redactions,
        "path_rebases": path_rebases,
        "paired_total": stats["paired_total"],
        "id_pairs": stats["id_pairs"],
        "fingerprint_pairs": stats["fingerprint_pairs"],
        "queue_fallback_pairs": stats["queue_fallback_pairs"],
        "adjacent_pairs": stats["adjacent_pairs"],
        "non_adjacent_pairs": stats["non_adjacent_pairs"],
        "unpaired_tool_calls": stats["unpaired_tool_calls"],
        "orphan_results": stats["orphan_results"],
        "empty_tool_output_dicts": stats["empty_tool_output_dicts"],
        "user_messages": stats["user_messages"],
        "user_message_samples": samples,
    }
    traj = new_trajectory(
        task,
        run_info={
            "agent": {"framework": "opencode", "model": None, "policy": "historical-trajectory"},
            "source": source_stats,
        },
    )
    traj["steps"] = items
    traj["trajectory_id"] = "traj_" + source_hasher.hexdigest()[:24]
    return traj


def _strings(value: Any) -> Iterator[str]:
    if isinstance(value, dict):
        for item in value.values():
            yield from _strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)
    elif isinstance(value, str):
        yield value


def scan_corpus(transcripts_dir: str, limit: int | None = None) -> dict:
    """Stream aggregate safety/pairing statistics without retaining message content."""
    started = time.perf_counter()
    directory = Path(transcripts_dir)
    all_files = sorted(directory.glob("*.jsonl"), key=lambda path: str(path))
    files = all_files if limit is None else all_files[:limit]
    aggregate = Counter()
    top_tools: Counter[str] = Counter()
    sample_candidates: list[dict] = []
    bytes_total = 0

    for file_number, source in enumerate(files, 1):
        try:
            size = source.stat().st_size
        except OSError:
            continue
        bytes_total += size
        aggregate["files_scanned"] += 1
        pending: list[dict] = []
        unfilled: set[int] = set()
        fifo_unfilled: list[int] = []
        record_index = 0
        file_use = 0
        file_result = 0
        with open(source, "r", encoding="utf-8-sig", errors="replace") as handle:
            for line in handle:
                aggregate["lines_total"] += 1
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    aggregate["json_error_lines"] += 1
                    continue
                # Reuse the public event semantics by processing this one-record
                # fragment through the same normalization rules, without files.
                events = _events_from_record(record)
                for event in events:
                    kind = event["kind"]
                    if kind == "user":
                        aggregate["user_records"] += 1
                        continue
                    if kind == "tool_use":
                        name = str(event.get("name") or "unknown")
                        top_tools[name] += 1
                        file_use += 1
                        aggregate["tool_use_records"] += 1
                        pending.append({
                            "id": str(event["call_id"]) if event.get("call_id") is not None else None,
                            "name": name,
                            "fp": _fingerprint(name, event.get("tool_input")),
                            "rec": record_index,
                        })
                        unfilled.add(len(pending) - 1)
                        fifo_unfilled.append(len(pending) - 1)
                        record_index += 1
                        for text in _strings(event.get("tool_input")):
                            _, count = redact_text(text)
                            aggregate["redactions_applied"] += count
                            _, count = _rebase_string(text, [str(Path.home())])
                            aggregate["path_rebases"] += count
                        continue
                    file_result += 1
                    aggregate["tool_result_records"] += 1
                    record_index += 1
                    output = event.get("tool_output")
                    if output == {}:
                        aggregate["empty_tool_output_dicts"] += 1
                    for text in _strings(output):
                        _, count = redact_text(text)
                        aggregate["redactions_applied"] += count
                        _, count = _rebase_string(text, [str(Path.home())])
                        aggregate["path_rebases"] += count
                    match = None
                    pairing = None
                    result_id = event.get("call_id")
                    if result_id is not None:
                        for index in sorted(unfilled):
                            if pending[index]["id"] == str(result_id):
                                match, pairing = index, "id_pairs"
                                break
                    if match is None:
                        fp_input = event.get("tool_input")
                        if fp_input is None and isinstance(output, dict) and "tool_input" in output:
                            fp_input = output["tool_input"]
                        if fp_input is not None:
                            name_given = bool(event.get("name"))
                            ev_name = str(event.get("name") or "unknown")
                            input_json = json.dumps(fp_input, sort_keys=True, ensure_ascii=False, default=str)
                            for index in sorted(unfilled):
                                cand_fp = pending[index]["fp"]
                                if cand_fp[1] == input_json and (not name_given or cand_fp[0] == ev_name):
                                    match, pairing = index, "fingerprint_pairs"
                                    break
                    # Independent naive tool_name-FIFO state machine for comparison.
                    fifo_match = None
                    if event.get("name"):
                        for fi in fifo_unfilled:
                            if pending[fi]["name"] == str(event["name"]):
                                fifo_match = fi
                                break
                    if fifo_match is not None:
                        fifo_unfilled.remove(fifo_match)
                    if match is None and event.get("name"):
                        for index in sorted(unfilled):
                            if pending[index]["name"] == str(event["name"]):
                                match, pairing = index, "queue_fallback_pairs"
                                break
                    if fifo_match != match and (fifo_match is not None or match is not None):
                        aggregate["naive_fifo_mispairings"] += 1
                    if match is None:
                        aggregate["orphan_tool_results"] += 1
                    else:
                        difference = (record_index - 1) - pending[match]["rec"]
                        if difference > 1:
                            aggregate["non_adjacent_pairs"] += 1
                        aggregate["paired_total"] += 1
                        aggregate[pairing or "queue_fallback_pairs"] += 1
                        unfilled.remove(match)
        aggregate["unpaired_tool_use"] += len(unfilled)
        if 10 <= file_use <= 300 and len(sample_candidates) < 300:
            sample_candidates.append({
                "path": str(source),
                "file_sha256": sha256_file(source),
                "tool_use": file_use,
                "tool_result": file_result,
                "size_bytes": size,
            })
        if file_number % 1000 == 0:
            print(f"scan_corpus: {file_number}/{len(files)} files", file=sys.stderr)

    wall_time = max(time.perf_counter() - started, 1e-9)
    return {
        "files_total": len(all_files),
        "files_scanned": aggregate["files_scanned"],
        "bytes_total": bytes_total,
        "lines_total": aggregate["lines_total"],
        "json_error_lines": aggregate["json_error_lines"],
        "user_records": aggregate["user_records"],
        "tool_use_records": aggregate["tool_use_records"],
        "tool_result_records": aggregate["tool_result_records"],
        "paired_total": aggregate["paired_total"],
        "id_pairs": aggregate["id_pairs"],
        "fingerprint_pairs": aggregate["fingerprint_pairs"],
        "queue_fallback_pairs": aggregate["queue_fallback_pairs"],
        "unpaired_tool_use": aggregate["unpaired_tool_use"],
        "orphan_tool_results": aggregate["orphan_tool_results"],
        "non_adjacent_pairs": aggregate["non_adjacent_pairs"],
        "naive_fifo_mispairings": aggregate["naive_fifo_mispairings"],
        "naive_fifo_mispair_rate": (aggregate["naive_fifo_mispairings"] / aggregate["tool_result_records"]) if aggregate["tool_result_records"] else 0.0,
        "redactions_applied": aggregate["redactions_applied"],
        "path_rebases": aggregate["path_rebases"],
        "empty_tool_output_dicts": aggregate["empty_tool_output_dicts"],
        "wall_time_sec": wall_time,
        "throughput_mb_per_sec": bytes_total / 1e6 / wall_time,
        "scan_timestamp": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "top_tools": dict(top_tools.most_common(20)),
        "sample_candidates": sample_candidates,
    }


def _events_from_record(record: Any) -> list[dict]:
    """In-memory counterpart to _iter_events for corpus streaming."""
    if not isinstance(record, dict):
        return []
    record_type = record.get("type")
    timestamp = record.get("timestamp") or record.get("time")
    if record_type == "tool_use":
        return [_event("tool_use", timestamp, call_id=record.get("id") or record.get("tool_call_id") or record.get("tool_use_id"), name=record.get("tool_name") or record.get("name") or "unknown", tool_input=record.get("tool_input", record.get("input", {})))]
    if record_type == "tool_result":
        return [_event("tool_result", timestamp, call_id=record.get("tool_use_id") or record.get("tool_call_id") or record.get("id"), tool_output=record.get("tool_output", record.get("output", record.get("content"))), name=record.get("tool_name") or record.get("name"), tool_input=record["tool_input"] if "tool_input" in record else None)]
    if record_type == "user" and "message" not in record:
        return [_event("user", timestamp, text=record.get("content", ""))]
    message = record.get("message")
    content = message.get("content") if isinstance(message, dict) else None
    if isinstance(content, str):
        return [_event("user", timestamp, text=content)] if record_type == "user" else []
    if not isinstance(content, list):
        return []
    events: list[dict] = []
    for block in content:
        if not isinstance(block, dict):
            continue
        block_type = block.get("type")
        block_time = block.get("timestamp") or timestamp
        if block_type == "tool_use":
            events.append(_event("tool_use", block_time, call_id=block.get("id") or block.get("tool_call_id"), name=block.get("name") or block.get("tool_name") or "unknown", tool_input=block.get("input", block.get("tool_input", {}))))
        elif block_type == "tool_result":
            events.append(_event("tool_result", block_time, call_id=block.get("tool_use_id") or block.get("tool_call_id") or block.get("id"), tool_output=block.get("content", block.get("tool_output")), name=block.get("name") or block.get("tool_name")))
        elif block_type == "text" and record_type == "user":
            events.append(_event("user", block_time, text=block.get("text", "")))
    return events
