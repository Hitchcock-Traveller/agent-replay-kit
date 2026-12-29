# Agent Replay Kit Dataset Card

## Scope and schema

This export contains real `ark.schema/v1` tool-use trajectories. Verification reports use
`ark.verdict/v1`. Selected outputs: **sft, dpo**. Exported trajectory data is licensed
under **CC-BY-4.0**; the Agent Replay Kit source code is licensed under **MIT**.

## Record formats

### `sft.jsonl`

Each line is `{"messages": [...], "meta": {...}}`. When the trajectory recorded its real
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
valid SFT tool pairing. UNVERIFIED and FAIL trajectories are excluded from default SFT output. The explicit `include_unverified` option broadens the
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
| Trajectories scanned | 84 |
| PASS trajectories | 36 |
| FAIL trajectories | 36 |
| UNVERIFIED trajectories | 12 |
| SFT records | 12 |
| DPO pairs | 12 |
| Benchmark tasks | 0 |
| Verdict-eligible SFT records skipped as invalid | 0 |
| Schema-invalid trajectories skipped | 0 |
| Interrupted steps repaired | 0 |
| Orphan results dropped | 0 |
| Redactions applied | 0 |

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


> **PURPOSE WARNING — harness self-test fixtures, NOT training data**: records in this folder were produced by deterministic reference scripts (`solutions/solve_correct.py` and `solutions/solve_faulty_*.py`), deduplicated per `(task_id, policy)`. Assistant tool calls invoke reference script paths, so training a general model on these would teach script-name shortcuts. Use them to test `agent-replay-kit` reset/verify/export plumbing only.
