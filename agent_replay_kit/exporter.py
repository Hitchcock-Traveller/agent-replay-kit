"""Verdict-aware SFT, DPO, and benchmark export for ARK trajectories."""

from __future__ import annotations

import glob
import hashlib
import json
import os
from pathlib import Path


SYSTEM_PROMPT_CONST = "You are a careful engineering and scientific computing agent. Use tools to complete the task, and verify artifacts before reporting completion."
_LICENSE = "CC-BY-4.0"


def validate_sft_messages(messages: list[dict]) -> list[str]:
    """Validate tool-call pairing, ordering, and OpenAI-style function records."""
    errors = []
    pending_ids = set()
    seen_ids = set()
    allowed_roles = {"system", "user", "assistant", "tool"}
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            errors.append(f"messages[{index}] must be an object")
            continue
        role = message.get("role")
        if role not in allowed_roles:
            errors.append(f"messages[{index}] has invalid role: {role}")
            continue
        if role == "assistant":
            tool_calls = message.get("tool_calls")
            if tool_calls and pending_ids:
                errors.append(
                    f"messages[{index}]: unanswered tool_calls before next assistant message"
                )
            if not tool_calls and pending_ids:
                errors.append(
                    f"messages[{index}]: assistant message arrived with unanswered tool_calls"
                )
            if tool_calls:
                if not isinstance(tool_calls, list):
                    errors.append(f"messages[{index}].tool_calls must be an array")
                    continue
                for call_index, tool_call in enumerate(tool_calls):
                    prefix = f"messages[{index}].tool_calls[{call_index}]"
                    if not isinstance(tool_call, dict):
                        errors.append(f"{prefix} must be an object")
                        continue
                    call_id = tool_call.get("id")
                    if not isinstance(call_id, str) or not call_id:
                        errors.append(f"{prefix} requires a non-empty id")
                        call_id = None
                    elif call_id in seen_ids:
                        errors.append(f"{prefix} has duplicate id: {call_id}")
                        call_id = None
                    if tool_call.get("type") != "function":
                        errors.append(f"{prefix}.type must be function")
                    function = tool_call.get("function")
                    if not isinstance(function, dict):
                        errors.append(f"{prefix}.function must be an object")
                    else:
                        if not isinstance(function.get("name"), str):
                            errors.append(f"{prefix}.function.name must be a string")
                        arguments = function.get("arguments")
                        if not isinstance(arguments, str):
                            errors.append(f"{prefix}.function.arguments must be a string")
                        else:
                            try:
                                json.loads(arguments)
                            except (TypeError, ValueError) as exc:
                                errors.append(f"{prefix}.function.arguments is invalid JSON: {exc}")
                    if call_id is not None:
                        seen_ids.add(call_id)
                        pending_ids.add(call_id)
        elif role == "tool":
            call_id = message.get("tool_call_id")
            if call_id not in pending_ids:
                errors.append(f"messages[{index}]: orphan tool message for {call_id}")
            else:
                pending_ids.remove(call_id)
    if pending_ids:
        errors.append(
            "unanswered tool_calls at end: " + ", ".join(sorted(pending_ids))
        )
    return errors


def trajectory_to_sft_messages(
    traj: dict, max_tool_chars: int = 32000
) -> tuple[list[dict], dict]:
    """Convert tool steps without inventing assistant reasoning or observations.

    Uses the recorded rollout prompt when present on `run.prompt_messages` (so SFT
    conditions on the exact system+user context that produced the trajectory);
    falls back to an explicit canonical template tagged in meta.prompt_source.
    """
    prompt_source = "canonical_template"
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT_CONST},
        {
            "role": "user",
            "content": str(traj.get("task", {}).get("instruction", "")),
        },
    ]
    prompt_msgs = (traj.get("run") or {}).get("prompt_messages")
    if isinstance(prompt_msgs, list) and len(prompt_msgs) >= 2:
        head = [m for m in prompt_msgs[:2] if isinstance(m, dict) and m.get("role") in ("system", "user")]
        if len(head) == 2 and head[0]["role"] == "system" and head[1]["role"] == "user":
            messages = [
                {"role": "system", "content": head[0].get("content") or ""},
                {"role": "user", "content": head[1].get("content") or ""},
            ]
            prompt_source = "recorded_rollout_prompt"
    used_ids = set()
    repaired = 0
    dropped_orphan = 0
    for step in traj.get("steps", []):
        status = step.get("feedback", {}).get("status")
        if status == "orphan_result":
            dropped_orphan += 1
            continue
        original_id = str(step.get("tool_call_id") or f"call_{len(messages)}")
        call_id = original_id
        if call_id in used_ids:
            call_id = f"{call_id}_{step.get('step_index', len(used_ids))}"
            suffix = 1
            while call_id in used_ids:
                call_id = f"{original_id}_{step.get('step_index', len(used_ids))}_{suffix}"
                suffix += 1
        used_ids.add(call_id)
        tool_name = str(step.get("tool_name", "tool"))
        argument_string = json.dumps(step.get("arguments") or {}, ensure_ascii=False)
        messages.append(
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {
                            "name": tool_name,
                            "arguments": argument_string,
                        },
                    }
                ],
            }
        )
        content = step.get("result", {}).get("content") or ""
        if not isinstance(content, str):
            content = json.dumps(content, ensure_ascii=False)
        if status == "interrupted":
            content = "[ENV INTERRUPTED: no tool result recorded]"
            repaired += 1
        messages.append(
            {
                "role": "tool",
                "tool_call_id": call_id,
                "name": tool_name,
                "content": content[:max_tool_chars],
            }
        )
    validation_errors = validate_sft_messages(messages)
    if validation_errors:
        raise ValueError(
            "internal SFT conversion produced invalid messages: "
            + "; ".join(validation_errors)
        )
    return messages, {
        "repaired_interrupted_steps": repaired,
        "dropped_orphan_results": dropped_orphan,
        "prompt_source": prompt_source,
    }


def _discover(inputs: list[str]) -> list[Path]:
    discovered = {}

    def add(value):
        if isinstance(value, Path):
            candidate = value
        else:
            text = str(value)
            if "*" in text or "?" in text:
                for match in glob.glob(text, recursive=True):
                    add(Path(match))
                return
            candidate = Path(text)
        if candidate.is_dir():
            for match in candidate.rglob("trajectory.json"):
                add(match)
            return
        if not candidate.is_file() or candidate.suffix.lower() != ".json":
            return
        lowered = candidate.name.lower()
        if lowered == "steps.jsonl" or lowered == "task.json":
            return
        if "manifest" in lowered or "report" in lowered:
            return
        resolved = candidate.resolve()
        discovered[str(resolved)] = resolved

    for source in inputs:
        add(source)
    return [discovered[key] for key in sorted(discovered)]


def _validator():
    try:
        from .schema import validate_trajectory

        return validate_trajectory
    except Exception:
        return lambda trajectory: []


def _duration_key(trajectory):
    try:
        return float(trajectory.get("run", {}).get("duration_ms") or 0)
    except (TypeError, ValueError):
        return float("inf")


def _preference_key(entry):
    trajectory = entry["trajectory"]
    return (
        len(trajectory.get("steps", [])),
        _duration_key(trajectory),
        str(trajectory.get("trajectory_id", "")),
    )


def _write_jsonl(path: Path, records):
    text = ""
    if records:
        text = "\n".join(
            json.dumps(record, ensure_ascii=False, separators=(",", ":"))
            for record in records
        ) + "\n"
    payload = text.encode("utf-8")
    path.write_bytes(payload)
    return {"sha256": hashlib.sha256(payload).hexdigest(), "bytes": len(payload)}


def _task_card(task_dir: Path, reference_stats):
    try:
        task = json.loads((task_dir / "task.json").read_text(encoding="utf-8-sig"))
    except Exception:
        return None
    if not isinstance(task, dict):
        return None
    expect = None
    expect_file = task_dir / "expect.json"
    if expect_file.is_file():
        try:
            loaded_expect = json.loads(expect_file.read_text(encoding="utf-8-sig"))
            if isinstance(loaded_expect, dict):
                expect = loaded_expect
        except Exception:
            expect = None
    snapshot_sha256 = None
    try:
        snapshot = json.loads(
            (task_dir / "snapshot.manifest.json").read_text(encoding="utf-8-sig")
        )
        snapshot_sha256 = snapshot.get("snapshot_sha256")
    except Exception:
        pass
    try:
        task_path = os.path.relpath(str(task_dir), str(Path.cwd()))
    except ValueError:
        task_path = str(task_dir)
    task_path = task_path.replace(os.sep, "/")
    task_id = str(task.get("task_id") or task_dir.name)
    return {
        "task_id": task_id,
        "title": task.get("title"),
        "scenario": task.get("scenario"),
        "instruction": task.get("instruction"),
        "language": task.get("language"),
        "tags": task.get("tags"),
        "task_path": task_path,
        "snapshot_sha256": snapshot_sha256,
        "expect": expect,
        "reference_stats": reference_stats.get(
            task_id, {"num_pass": 0, "num_fail": 0, "num_unverified": 0}
        ),
    }


def _dataset_card(counts, formats, include_unverified):
    selected = ", ".join(formats)
    warning = (
        "UNVERIFIED trajectories were explicitly included; review every record before training."
        if include_unverified
        else "UNVERIFIED and FAIL trajectories are excluded from default SFT output."
    )
    return f"""# Agent Replay Kit Dataset Card

## Scope and schema

This export contains real `ark.schema/v1` tool-use trajectories. Verification reports use
`ark.verdict/v1`. Selected outputs: **{selected}**. Exported trajectory data is licensed
under **CC-BY-4.0**; the Agent Replay Kit source code is licensed under **MIT**.

## Record formats

### `sft.jsonl`

Each line is `{{"messages": [...], "meta": {{...}}}}`. When the trajectory recorded its real
rollout prompt on `run.prompt_messages` (e.g. live LLM rollouts), `messages` starts with that
exact recorded system+user prompt (`meta.prompt_source = "recorded_rollout_prompt"`).
Otherwise a canonical template prompt is used and explicitly tagged
(`meta.prompt_source = "canonical_template"`). Every assistant message with `tool_calls`
is followed immediately by its matching `role: tool` response. A null assistant content
field is intentional: ARK does not invent chain-of-thought. `meta` also records
`source_group` (`llm_rollout` or `reference`) and, for `reference` records, a
`usage_notice` stating they are harness self-test fixtures rather than training positives.
Note: parallel tool calls emitted in one assistant turn are flattened into sequential
assistant/tool turns so OpenAI tool-pairing invariants hold; any concurrent grouping is not
reconstructed from logs without IDs.

### `dpo.jsonl`

Each line has `prompt`, `chosen`, `rejected`, and `meta`. `prompt` is the two-message
system-plus-user prefix. `chosen` and `rejected` are **continuations**, not complete
message lists: each is the ordered assistant/tool message list after that prefix. Chosen
comes from a PASS trajectory and rejected comes only from a FAIL trajectory for the same
non-empty task id **and the same `source_group`** (`llm_rollout` for live LLM rollouts,
`reference` for deterministic reference/faulty policies). Source-aware pairing prevents
one-step scripted policies from crowding out multi-turn LLM chosen/rejected pairs.
UNVERIFIED never supplies a rejected example because unverified is not evidence of wrong
behavior. Ties use fewer steps, shorter duration, then trajectory id.
`meta.preference_signal` is `independent_expectation_verification`; `meta.source_group`,
`meta.chosen_source`, `meta.rejected_source`, and `meta.prompt_source` record provenance.
Pairs whose system+user prefixes differ (`chosen_messages[:2] != rejected_messages[:2]`)
are skipped and counted in `meta.dpo_skipped_instruction_mismatch` (manifest `counts`).

**Trainer loss-masking warning**: `chosen` and `rejected` are multi-turn `assistant` +
`role: tool` continuations. Standard DPO/SFT trainers that compute loss over all tokens in
the completion will also train on tool response text unless you mask `role="tool"` tokens
(e.g. turn-masked loss or completion-only masking in your trainer configuration). Configure
your trainer accordingly before using multi-turn trajectories.

### `benchmark.jsonl`

Each line describes a task rather than a conversation: task id, title, scenario,
instruction, language, tags, portable task path, snapshot hash, the complete inline
expectation sidecar (`expect`, or null), and PASS/FAIL/UNVERIFIED reference counts.
**`expect` contains ground-truth answers: never expose `benchmark.jsonl` or task `expect.json`
to the agent being evaluated.** Only `snapshot/` and `task.json` instruction belong in agent workspace.

## Filtering and repair policy

Default SFT selection requires an independent PASS verdict, valid trajectory schema, and
valid SFT tool pairing. {warning} The explicit `include_unverified` option broadens the
verdict filter but never bypasses schema or message validation. DPO uses PASS/FAIL pairs
only. Benchmark tasks can be emitted without trajectories.

Interrupted steps receive the explicit synthetic tool response
`[ENV INTERRUPTED: no tool result recorded]`. This states an environment interruption;
it does not claim a real tool observation. Orphan results are dropped because they have
no valid initiating assistant call. Both counts are disclosed per SFT record and in the
manifest totals. Tool outputs are truncated by the configured character limit.

## Real export counts

| Count | Value |
|---|---:|
| Trajectories scanned | {counts['trajectories_scanned']} |
| PASS trajectories | {counts['pass']} |
| FAIL trajectories | {counts['fail']} |
| UNVERIFIED trajectories | {counts['unverified']} |
| SFT records | {counts['sft_records']} |
| DPO pairs | {counts['dpo_pairs']} |
| Benchmark tasks | {counts['benchmark_tasks']} |
| Verdict-eligible SFT records skipped as invalid | {counts['sft_skipped_invalid']} |
| Schema-invalid trajectories skipped | {counts['schema_invalid_skipped']} |
| Interrupted steps repaired | {counts['repaired_interrupted_steps_total']} |
| Orphan results dropped | {counts['dropped_orphan_results_total']} |
| Redactions applied | {counts['redactions_applied_total']} |

## Redaction and portability

Source redaction counts are preserved, and replay/ingest tooling is expected to rebase
host paths before export. Consumers should still inspect data for residual sensitive
material. `task_path` is relative to the export process working directory where the OS
permits it, with forward slashes. JSONL files are compact UTF-8.

## Known limitations

A PASS verdict establishes agreement with its sidecar, not universal correctness or
safety. Sidecars can be incomplete. DPO preference quality depends on independent checks
and comparable task snapshots. Synthetic interruption responses are labeled but are not
real observations. Duplicate/orphan repair cannot recover missing tool results. No
assistant reasoning is fabricated, so these records train tool use rather than hidden
reasoning traces.
"""


def _entry_source_group(entry: dict) -> str:
    run_meta = entry["trajectory"].get("run", {}) or {}
    agent_meta = run_meta.get("agent", {}) or {}
    policy_str = str(agent_meta.get("policy") or "")
    framework_str = str(agent_meta.get("framework") or "")
    if policy_str.startswith("llm_rollout") or framework_str == "ollama-local":
        return "llm_rollout"
    return "reference"


def _policy_dedupe_key(entry: dict) -> str:
    policy = str(entry["trajectory"].get("run", {}).get("agent", {}).get("policy") or "")
    # Normalize repeat labels like correct_k1 / correct_k2 so K-repeat runs collapse to one fixture.
    if "_k" in policy:
        head, _, tail = policy.rpartition("_k")
        if head and tail.isdigit():
            return head
    return policy


def export_runs(
    inputs: list[str],
    out_dir: str,
    formats=("sft", "dpo", "benchmark"),
    include_unverified: bool = False,
    tasks_roots: list[str] | None = None,
    source_group: str | None = None,
    dedupe_policies: bool = False,
) -> dict:
    """Discover, validate, filter, and export trajectories with a hashed manifest."""
    if isinstance(formats, str):
        formats = (formats,)
    formats = tuple(formats)
    selected = set(formats)
    if "all" in selected:
        selected.update({"sft", "dpo", "benchmark"})
    output = Path(out_dir)
    output.mkdir(parents=True, exist_ok=True)

    paths = _discover(inputs)
    trajectories = []
    for path in paths:
        try:
            value = json.loads(path.read_text(encoding="utf-8-sig"))
        except Exception:
            continue
        if isinstance(value, dict):
            trajectories.append(value)

    validate = _validator()
    entries = []
    for index, trajectory in enumerate(trajectories):
        schema_errors = list(validate(trajectory))
        try:
            messages, repair_meta = trajectory_to_sft_messages(trajectory)
            message_errors = validate_sft_messages(messages)
        except Exception as exc:
            messages, repair_meta = [], {
                "repaired_interrupted_steps": 0,
                "dropped_orphan_results": 0,
            }
            message_errors = [str(exc)]
        entries.append(
            {
                "index": index,
                "trajectory": trajectory,
                "schema_errors": schema_errors,
                "schema_ok": not schema_errors,
                "messages": messages,
                "message_errors": message_errors,
                "repair_meta": repair_meta,
            }
        )

    counts = {
        "trajectories_scanned": len(trajectories),
        "pass": 0,
        "fail": 0,
        "unverified": 0,
        "sft_records": 0,
        "dpo_pairs": 0,
        "benchmark_tasks": 0,
        "sft_skipped_invalid": 0,
        "dpo_skipped_instruction_mismatch": 0,
        "schema_invalid_skipped": sum(1 for entry in entries if not entry["schema_ok"]),
        "repaired_interrupted_steps_total": sum(
            entry["repair_meta"]["repaired_interrupted_steps"] for entry in entries
        ),
        "dropped_orphan_results_total": sum(
            entry["repair_meta"]["dropped_orphan_results"] for entry in entries
        ),
        "redactions_applied_total": sum(
            int(entry["trajectory"].get("run", {}).get("source", {}).get("redactions_applied", 0) or 0)
            for entry in entries
        ),
    }
    verdict_counts = {"PASS": "pass", "FAIL": "fail", "UNVERIFIED": "unverified"}
    for trajectory in trajectories:
        verdict = trajectory.get("outcome", {}).get("verdict", "UNVERIFIED")
        counts[verdict_counts.get(verdict, "unverified")] += 1

    files = {}
    if "sft" in selected:
        eligible = []
        for entry in entries:
            trajectory = entry["trajectory"]
            if source_group is not None and _entry_source_group(entry) != source_group:
                continue
            verdict = trajectory.get("outcome", {}).get("verdict")
            verdict_ok = verdict == "PASS" or include_unverified
            if not verdict_ok:
                continue
            if not entry["schema_ok"] or entry["message_errors"]:
                counts["sft_skipped_invalid"] += 1
                continue
            eligible.append(entry)
        eligible.sort(
            key=lambda entry: (
                str(entry["trajectory"].get("task", {}).get("task_id", "")),
                str(entry["trajectory"].get("trajectory_id", "")),
            )
        )
        if dedupe_policies:
            seen_policies = set()
            deduped = []
            ordered = sorted(
                eligible,
                key=lambda e: (
                    str(e["trajectory"].get("task", {}).get("task_id", "")),
                    _policy_dedupe_key(e),
                    str(e["trajectory"].get("trajectory_id", "")),
                ),
            )
            for entry in ordered:
                key = (
                    str(entry["trajectory"].get("task", {}).get("task_id", "")),
                    _policy_dedupe_key(entry),
                )
                if key in seen_policies:
                    continue
                seen_policies.add(key)
                deduped.append(entry)
            eligible = sorted(
                deduped,
                key=lambda e: (
                    str(e["trajectory"].get("task", {}).get("task_id", "")),
                    str(e["trajectory"].get("trajectory_id", "")),
                ),
            )
        sft_records = []
        for entry in eligible:
            trajectory = entry["trajectory"]
            task = trajectory.get("task", {})
            run = trajectory.get("run", {})
            agent = run.get("agent", {})
            source = run.get("source", {})
            outcome = trajectory.get("outcome", {})
            sft_records.append(
                {
                    "messages": entry["messages"],
                    "meta": {
                        "trajectory_id": trajectory.get("trajectory_id"),
                        "task_id": task.get("task_id"),
                        "scenario": task.get("scenario"),
                        "verdict": outcome.get("verdict"),
                        "policy": agent.get("policy"),
                        "framework": agent.get("framework"),
                        "model": agent.get("model"),
                        "steps": len(trajectory.get("steps", [])),
                        "duration_ms": run.get("duration_ms"),
                        "repaired_interrupted_steps": entry["repair_meta"]["repaired_interrupted_steps"],
                        "dropped_orphan_results": entry["repair_meta"]["dropped_orphan_results"],
                        "redactions_applied": source.get("redactions_applied", 0),
                        "source_group": _entry_source_group(entry),
                        "prompt_source": entry["repair_meta"].get("prompt_source", "canonical_template"),
                        "usage_notice": (
                            "Harness self-test reference policy fixture (calls reference script); not a general LLM training positive"
                            if _entry_source_group(entry) == "reference" else None
                        ),
                        "license": _LICENSE,
                    },
                }
            )
        counts["sft_records"] = len(sft_records)
        files["sft.jsonl"] = _write_jsonl(output / "sft.jsonl", sft_records)

    if "dpo" in selected:
        groups = {}
        for entry in entries:
            trajectory = entry["trajectory"]
            task_id = str(trajectory.get("task", {}).get("task_id") or "")
            group_label = _entry_source_group(entry)
            if source_group is not None and group_label != source_group:
                continue
            if task_id and entry["schema_ok"] and not entry["message_errors"]:
                groups.setdefault((task_id, group_label), []).append(entry)
        dpo_records = []
        for (task_id, group_label) in sorted(groups):
            chosen_pool = [
                entry
                for entry in groups[(task_id, group_label)]
                if entry["trajectory"].get("outcome", {}).get("verdict") == "PASS"
            ]
            rejected_pool = [
                entry
                for entry in groups[(task_id, group_label)]
                if entry["trajectory"].get("outcome", {}).get("verdict") == "FAIL"
            ]
            if not chosen_pool or not rejected_pool:
                continue
            chosen_entry = min(chosen_pool, key=_preference_key)
            rejected_entry = min(rejected_pool, key=_preference_key)
            chosen_messages, _ = trajectory_to_sft_messages(chosen_entry["trajectory"])
            rejected_messages, _ = trajectory_to_sft_messages(rejected_entry["trajectory"])
            if chosen_messages[:2] != rejected_messages[:2]:
                counts["dpo_skipped_instruction_mismatch"] += 1
                continue
            chosen = chosen_entry["trajectory"]
            rejected = rejected_entry["trajectory"]
            rejected_run = rejected.get("run", {})
            dpo_records.append(
                {
                    "prompt": chosen_messages[:2],
                    "chosen": chosen_messages[2:],
                    "rejected": rejected_messages[2:],
                    "meta": {
                        "task_id": task_id,
                        "source_group": group_label,
                        "prompt_source": chosen_entry["repair_meta"].get("prompt_source", "canonical_template"),
                        "scenario": chosen.get("task", {}).get("scenario"),
                        "chosen_trajectory_id": chosen.get("trajectory_id"),
                        "rejected_trajectory_id": rejected.get("trajectory_id"),
                        "chosen_verdict": "PASS",
                        "rejected_verdict": "FAIL",
                        "chosen_source": chosen.get("run", {}).get("agent", {}).get("policy")
                        or chosen.get("run", {}).get("source", {}).get("kind"),
                        "rejected_source": rejected_run.get("agent", {}).get("policy")
                        or rejected_run.get("source", {}).get("kind"),
                        "preference_signal": "independent_expectation_verification",
                        "license": _LICENSE,
                    },
                }
            )
        counts["dpo_pairs"] = len(dpo_records)
        files["dpo.jsonl"] = _write_jsonl(output / "dpo.jsonl", dpo_records)

    reference_stats = {}
    for trajectory in trajectories:
        task_id = str(trajectory.get("task", {}).get("task_id") or "")
        if not task_id:
            continue
        stats = reference_stats.setdefault(
            task_id, {"num_pass": 0, "num_fail": 0, "num_unverified": 0}
        )
        verdict = trajectory.get("outcome", {}).get("verdict", "UNVERIFIED")
        key = {"PASS": "num_pass", "FAIL": "num_fail"}.get(verdict, "num_unverified")
        stats[key] += 1

    if "benchmark" in selected:
        task_dirs = {}
        for root in tasks_roots or []:
            root_path = Path(root)
            if root_path.is_dir():
                for task_json in root_path.rglob("task.json"):
                    task_dirs[str(task_json.parent.resolve())] = task_json.parent.resolve()
        benchmark_records = []
        for key in sorted(task_dirs):
            record = _task_card(task_dirs[key], reference_stats)
            if record is not None:
                benchmark_records.append(record)
        benchmark_records.sort(key=lambda record: str(record["task_id"]))
        counts["benchmark_tasks"] = len(benchmark_records)
        files["benchmark.jsonl"] = _write_jsonl(
            output / "benchmark.jsonl", benchmark_records
        )

    manifest = {
        "out_dir": str(out_dir),
        "formats": list(formats),
        "include_unverified": bool(include_unverified),
        "counts": counts,
        "files": files,
        "include_unverified_warning": (
            "UNVERIFIED trajectories included by explicit flag; review before training"
            if include_unverified
            else None
        ),
        "license": _LICENSE,
    }
    (output / "dataset_card.md").write_text(
        _dataset_card(counts, list(formats), bool(include_unverified)), encoding="utf-8"
    )
    (output / "export_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return manifest
