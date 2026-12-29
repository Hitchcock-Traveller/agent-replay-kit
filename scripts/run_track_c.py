#!/usr/bin/env python3
"""Track C: real local Ollama tool-calling rollouts, independently verified."""
from __future__ import annotations

import argparse
import json
import re
import os
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOOLS_SPEC = [
    {"type": "function", "function": {"name": "read_file", "description": "Read a UTF-8 file inside the workspace.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
    {"type": "function", "function": {"name": "write_file", "description": "Write a UTF-8 file inside the workspace.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]}}},
    {"type": "function", "function": {"name": "run_python", "description": "Run Python code in the workspace and return stdout/stderr.", "parameters": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]}}},
    {"type": "function", "function": {"name": "finish", "description": "Finish only after all required output files exist.", "parameters": {"type": "object", "properties": {"summary": {"type": "string"}}, "required": ["summary"]}}},
]


def environment():
    env = dict(os.environ)
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(ROOT) + (os.pathsep + existing if existing else "")
    env.update({"GIT_TERMINAL_PROMPT": "0", "GCM_INTERACTIVE": "never", "PYTHONIOENCODING": "utf-8", "PYTHONDONTWRITEBYTECODE": "1"})
    return env


def ark(args, timeout=180):
    return subprocess.run([sys.executable, "-m", "agent_replay_kit", *map(str, args)], cwd=ROOT, env=environment(), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)


def dump_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


class OllamaHTTPError(Exception):
    def __init__(self, status_code, body):
        super().__init__(f"HTTP {status_code}: {body[:200]}")
        self.status_code = status_code
        self.body = body


def http_json(url, body=None, timeout=30):
    data = None if body is None else json.dumps(body).encode("utf-8")
    request = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body_text = exc.read().decode("utf-8", "replace")
        raise OllamaHTTPError(exc.code, body_text) from exc


def safe_path(workspace, value):
    root = workspace.resolve()
    candidate = (root / str(value)).resolve()
    if os.path.commonpath([str(root), str(candidate)]) != str(root):
        raise ValueError("path escapes workspace")
    return candidate


FORBIDDEN_GROUND_TRUTH_RE = re.compile(
    r"expected_meta|expect\.json|[/\\]checks[/\\]|^checks[/\\]|[/\\]solutions[/\\]|^solutions[/\\]|solve_correct|scenarios[/\\]|\.\.[/\\]|parents\s*\[",
    re.IGNORECASE,
)


def execute_python(workspace, code, serial):
    if FORBIDDEN_GROUND_TRUTH_RE.search(str(code)):
        return {"content": "BLOCKED_BY_TASK_POLICY: ground-truth files (checks/solutions/expect sidecars) and parent-directory traversal are forbidden inside the task workspace. Use only files inside the current workspace.", "exit_code": 126}
    script_dir = workspace / "agent_work"
    script_dir.mkdir(parents=True, exist_ok=True)
    script = script_dir / f"step_{serial}.py"
    script.write_text(str(code), encoding="utf-8")
    relative = script.relative_to(workspace)
    # Scrub credential-like environment variables from child scripts (defense in depth).
    clean_env = {k: v for k, v in environment().items() if not re.search(r"(KEY|TOKEN|SECRET|PASSWORD|CREDENTIAL)", k, re.IGNORECASE)}
    process = subprocess.Popen([sys.executable, str(relative)], cwd=workspace, env=clean_env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
    try:
        stdout, stderr = process.communicate(timeout=20)
        returncode = process.returncode
    except subprocess.TimeoutExpired:
        if os.name == "nt":
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(process.pid)], capture_output=True, text=True, timeout=10)
        else:
            process.kill()
        stdout, stderr = process.communicate(timeout=10)
        returncode = 124
        stderr += "\nTIMEOUT after 20 seconds"
    combined = (stdout + "\n" + stderr).strip()
    return {"content": f"exit_code={returncode}\n{combined[-2500:]}", "exit_code": returncode}


def aggregate(runs):
    pass_count = sum(run.get("verdict") == "PASS" for run in runs)
    fail_count = sum(run.get("verdict") == "FAIL" for run in runs)
    unverified = sum(run.get("verdict") == "UNVERIFIED" for run in runs)
    errors = sum(run.get("verdict") == "ERROR" for run in runs)
    denominator = pass_count + fail_count + unverified
    return {
        "rollouts_completed": len(runs),
        "pass": pass_count,
        "fail": fail_count,
        "unverified": unverified,
        "error": errors,
        "pass_rate": pass_count / denominator if denominator else None,
        "mean_tool_steps": statistics.fmean([run.get("tool_steps", 0) for run in runs]) if runs else None,
        "mean_llm_turns": statistics.fmean([run.get("llm_turns", 0) for run in runs]) if runs else None,
        "total_prompt_eval_tokens": sum(run.get("prompt_eval_count", 0) for run in runs),
        "total_eval_tokens": sum(run.get("eval_count", 0) for run in runs),
        "total_tokens": sum(run.get("prompt_eval_count", 0) + run.get("eval_count", 0) for run in runs),
        "mean_wall_sec_per_rollout": statistics.fmean([run.get("wall_sec", 0.0) for run in runs]) if runs else None,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="runs/track_c_summary.json")
    parser.add_argument("--model", default="qwen3.5:9b")
    parser.add_argument("--ollama-url", default="http://localhost:11434")
    parser.add_argument("--tasks-per-scenario", type=int, default=2)
    parser.add_argument("--scenarios", default="", help="comma-separated scenario dir names filter (default: all)")
    parser.add_argument("--temperatures", default="0.2,0.8")
    parser.add_argument("--max-steps", type=int, default=12)
    parser.add_argument("--max-turns", type=int, default=16)
    parser.add_argument("--max-minutes", type=float, default=20)
    parser.add_argument("--num-predict", type=int, default=2048)
    parser.add_argument("--num-ctx", type=int, default=16384)
    parser.add_argument("--think", action="store_true", help="enable model thinking tokens (default: off for compact tool calls)")
    args = parser.parse_args()
    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = ROOT / out_path
    try:
        http_json(args.ollama_url.rstrip("/") + "/api/tags", timeout=5)
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        summary = {"status": "OLLAMA_UNAVAILABLE", "detail": str(exc), "model": args.model, "api_cost_cny": 0.0}
        dump_json(out_path, summary)
        print("TRACK_C_SUMMARY " + json.dumps(summary, ensure_ascii=False))
        return 0
    sys.path.insert(0, str(ROOT))
    from agent_replay_kit.recorder import Recorder

    index = json.loads((ROOT / "scenarios" / "summary.json").read_text(encoding="utf-8"))
    scenario_filter = {s.strip() for s in args.scenarios.split(",") if s.strip()}
    selected = []
    for scenario, entry in index["scenarios"].items():
        if scenario_filter and scenario not in scenario_filter:
            continue
        for relative in entry["tasks"][:max(0, args.tasks_per_scenario)]:
            task_dir = ROOT / "scenarios" / relative
            selected.append((scenario, task_dir))
    temperatures = [float(value.strip()) for value in args.temperatures.split(",") if value.strip()]
    model_safe = args.model.replace(":", "_").replace("/", "_")
    runs = []
    started_all = time.perf_counter()
    stopped = False
    for task_number, (scenario, task_dir) in enumerate(selected):
        task = json.loads((task_dir / "task.json").read_text(encoding="utf-8"))
        for temperature in temperatures:
            if time.perf_counter() - started_all > args.max_minutes * 60:
                stopped = True
                break
            seed = 9100 + task_number * 101 + int(round(temperature * 100))
            label = f"ollama_{model_safe}_temp{temperature}_s{seed}"
            workspace = ROOT / "runs" / "_work" / "track_c_ws" / f"{task_dir.name}_t{temperature}_{seed}"
            run_dir = ROOT / "runs" / "track_c" / task_dir.name / label
            rollout_started = time.perf_counter()
            run_record = {"task_id": task_dir.name, "scenario": scenario, "model": args.model, "temperature": temperature, "seed": seed, "verdict": "ERROR", "tool_steps": 0, "llm_turns": 0, "prompt_eval_count": 0, "eval_count": 0}
            reset = ark(["reset", "--task", task_dir, "--workspace", workspace])
            if reset.returncode != 0:
                run_record["error"] = "reset: " + (reset.stdout + reset.stderr)[-800:]
                run_record["wall_sec"] = time.perf_counter() - rollout_started
                runs.append(run_record)
                continue
            finished = False
            nudges = 0
            turns = 0
            total_tool_calls = 0
            llm_wall_ms = 0.0
            total_duration_ns = 0
            prompt_tokens = 0
            eval_tokens = 0
            parse_failures = 0
            consecutive_parse_failures = 0
            backend_retries = 0
            policy_blocks = 0
            infra_error = None
            messages = [
                {"role": "system", "content": "You are a careful engineering agent. Work only through the supplied tools. Inspect inputs, compute required artifacts, verify them, then call finish."},
                {"role": "user", "content": task["instruction"] + "\n\nTips: The full specification is also saved as TASK_SPEC.md in the workspace. Use write_file to save a complete Python script (e.g. solve.py) and run_python to run it — do not read large data files into chat when a script can process them on disk. Keep each run_python snippet short; write helper scripts with write_file instead. Always emit complete valid JSON arguments. Call finish when done."},
            ]
            initial_prompt_messages = [dict(messages[0]), dict(messages[1])]
            rollout_error = None
            try:
                recorder_task = dict(task)
                with Recorder(str(workspace), str(run_dir), task=recorder_task, agent={"framework": "ollama-local", "model": args.model, "policy": f"llm_rollout_temp{temperature}"}, source_kind="live") as recorder:
                    while turns < args.max_turns and total_tool_calls < args.max_steps * 2 and not finished:
                        body = {"model": args.model, "think": bool(args.think), "messages": messages, "tools": TOOLS_SPEC, "stream": False, "options": {"temperature": temperature, "seed": seed, "num_predict": args.num_predict, "num_ctx": args.num_ctx, "presence_penalty": 0.0, "repeat_penalty": 1.05, "top_p": 0.9, "top_k": 20}}
                        llm_started = time.perf_counter()
                        try:
                            response = http_json(args.ollama_url.rstrip("/") + "/api/chat", body=body, timeout=240)
                        except OllamaHTTPError as exc:
                            llm_wall_ms += (time.perf_counter() - llm_started) * 1000.0
                            lower_body = exc.body.lower()
                            if exc.status_code == 500 and ("invalid tool call arguments" in lower_body or "unexpected end of json" in lower_body or "error parsing tool call" in lower_body):
                                parse_failures += 1
                                consecutive_parse_failures += 1
                                if consecutive_parse_failures <= 3:
                                    feedback = ("Your previous tool call failed JSON validation by the backend: " + exc.body[:240] +
                                                " Emit ONE small complete JSON tool call (prefer writing a short .py file with write_file then running it with run_python). Do not truncate strings.")
                                    if messages[-1]["role"] == "user":
                                        messages[-1]["content"] += "\n\n" + feedback
                                    else:
                                        messages.append({"role": "user", "content": feedback})
                                    continue
                                # Model repeatedly failed to emit parseable tool calls: genuine model failure, grade workspace as-is.
                                break
                            if exc.status_code == 500 and ("running the model" in lower_body or "wsarecv" in lower_body or "forcibly closed" in lower_body or "loading model" in lower_body):
                                backend_retries += 1
                                if backend_retries <= 4:
                                    time.sleep(8.0)
                                    continue
                            infra_error = f"OllamaHTTPError {exc.status_code}: {exc.body[:300]}"
                            break
                        except (urllib.error.URLError, TimeoutError, OSError) as exc:
                            llm_wall_ms += (time.perf_counter() - llm_started) * 1000.0
                            infra_error = f"{type(exc).__name__}: {exc}"
                            break
                        consecutive_parse_failures = 0
                        llm_wall_ms += (time.perf_counter() - llm_started) * 1000.0
                        turns += 1
                        prompt_tokens += int(response.get("prompt_eval_count", 0) or 0)
                        eval_tokens += int(response.get("eval_count", 0) or 0)
                        total_duration_ns += int(response.get("total_duration", 0) or 0)
                        message = response.get("message") or {}
                        assistant = dict(message)
                        assistant["role"] = "assistant"
                        assistant["content"] = message.get("content") or ""
                        messages.append(assistant)
                        tool_calls = message.get("tool_calls") or []
                        if not tool_calls:
                            nudges += 1
                            if nudges > 2:
                                break
                            messages.append({"role": "user", "content": "Use read_file, write_file, or run_python to produce the required output files, or call finish if already done."})
                            continue
                        for call in tool_calls:
                            function = call.get("function") or {}
                            name = function.get("name", "")
                            arguments = function.get("arguments") or {}
                            if isinstance(arguments, str):
                                try:
                                    arguments = json.loads(arguments)
                                except json.JSONDecodeError:
                                    arguments = {}
                            if not isinstance(arguments, dict):
                                arguments = {}
                            def invoke(tool_name=name, tool_args=arguments):
                                nonlocal finished
                                try:
                                    if tool_name == "read_file":
                                        path = safe_path(workspace, tool_args.get("path", ""))
                                        text = path.read_text(encoding="utf-8")
                                        head = text[:4000]
                                        note = f"\n...[truncated: total {len(text)} chars — process the rest with a Python script on disk]" if len(text) > 4000 else ""
                                        return {"content": head + note, "exit_code": 0}
                                    if tool_name == "write_file":
                                        path = safe_path(workspace, tool_args.get("path", ""))
                                        path.parent.mkdir(parents=True, exist_ok=True)
                                        path.write_text(str(tool_args.get("content", "")), encoding="utf-8")
                                        return {"content": f"wrote {path.relative_to(workspace).as_posix()}", "exit_code": 0}
                                    if tool_name == "run_python":
                                        return execute_python(workspace, tool_args.get("code", ""), total_tool_calls + 1)
                                    if tool_name == "finish":
                                        finished = True
                                        return {"content": str(tool_args.get("summary", "finished")), "exit_code": 0}
                                    return {"content": f"unknown tool: {tool_name}", "exit_code": 2}
                                except Exception as exc:
                                    return {"content": f"{type(exc).__name__}: {exc}", "exit_code": 1}
                            cached = {}
                            def invoke_once(tool_name=name, tool_args=arguments):
                                if "result" not in cached:
                                    cached["result"] = invoke(tool_name, tool_args)
                                return cached["result"]
                            recorder.tool_call(name, arguments, func=invoke_once)
                            result = invoke_once()
                            total_tool_calls += 1
                            if int(result.get("exit_code", 0) or 0) == 126:
                                policy_blocks += 1
                            messages.append({"role": "tool", "content": str(result.get("content", ""))[:2500], "name": name})
                            if total_tool_calls >= args.max_steps * 2:
                                break
            except Exception as exc:
                rollout_error = f"{type(exc).__name__}: {exc}"
                infra_error = infra_error or rollout_error
            trajectory_path = run_dir / "trajectory.json"
            steps_count = 0
            if trajectory_path.exists():
                trajectory = json.loads(trajectory_path.read_text(encoding="utf-8"))
                steps_count = len(trajectory.get("steps", []))
                trajectory["run"]["prompt_messages"] = initial_prompt_messages
                trajectory.setdefault("run", {})["llm_usage"] = {
                    "prompt_eval_count": prompt_tokens,
                    "eval_count": eval_tokens,
                    "llm_calls": turns,
                    "llm_wall_ms": llm_wall_ms,
                    "ollama_total_duration_ns": total_duration_ns,
                    "finished_tool_called": finished,
                    "nudges": nudges,
                    "parse_failures": parse_failures,
                    "backend_retries": backend_retries,
                    "policy_blocks": policy_blocks,
                    "generation_config": {"think": bool(args.think), "num_predict": args.num_predict, "num_ctx": args.num_ctx, "max_turns": args.max_turns, "max_steps": args.max_steps, "presence_penalty": 0.0, "repeat_penalty": 1.05, "top_p": 0.9, "top_k": 20},
                    "temperature": temperature,
                    "seed": seed,
                    "infrastructure_failure": bool(infra_error),
                }
                if infra_error:
                    # Backend/network failure is NOT an agent task failure: keep outcome UNVERIFIED
                    # so export never puts infra crashes into SFT or DPO rejected.
                    trajectory["outcome"] = {"verdict": "UNVERIFIED", "exit_code": 2, "checks_passed": 0, "checks_total": 0, "self_report_consistent": None, "verified_at": None}
                dump_json(trajectory_path, trajectory)
                if infra_error:
                    run_record["verdict"] = "ERROR"
                    run_record["infrastructure_failure"] = True
                    run_record["error"] = infra_error
                else:
                    verify = ark(["verify", "--task", task_dir, "--workspace", workspace, "--trajectory", trajectory_path, "--out", run_dir / "verification_report.json"])
                    report_path = run_dir / "verification_report.json"
                    if verify.returncode == 3 or not report_path.exists():
                        run_record["verdict"] = "ERROR"
                        run_record["error"] = "verify: " + (verify.stdout + verify.stderr)[-800:]
                    else:
                        run_record["verdict"] = json.loads(report_path.read_text(encoding="utf-8")).get("verdict", "ERROR")
            elif rollout_error:
                run_record["error"] = rollout_error
            else:
                run_record["error"] = "trajectory missing"
            if rollout_error and "error" not in run_record:
                run_record["error"] = rollout_error
            run_record.update({
                "tool_steps": steps_count,
                "llm_turns": turns,
                "prompt_eval_count": prompt_tokens,
                "eval_count": eval_tokens,
                "llm_wall_ms": llm_wall_ms,
                "ollama_total_duration_ns": total_duration_ns,
                "finished_tool_called": finished,
                "nudges": nudges,
                "parse_failures": parse_failures,
                "backend_retries": backend_retries,
                "policy_blocks": policy_blocks,
                "wall_sec": time.perf_counter() - rollout_started,
                "run_dir": str(run_dir.relative_to(ROOT).as_posix()),
            })
            runs.append(run_record)
            print("TRACK_C_ROLLOUT " + json.dumps({"task_id": task_dir.name, "temperature": temperature, "verdict": run_record["verdict"], "steps": steps_count, "turns": turns}, ensure_ascii=False), flush=True)
        if stopped:
            break
    overall = aggregate(runs)
    per_scenario = {scenario: aggregate([run for run in runs if run["scenario"] == scenario]) for scenario in sorted({run["scenario"] for run in runs})}
    export_dir = ROOT / "runs" / "track_c_exports"
    export = ark(["export", "--input", ROOT / "runs" / "track_c", "--out", export_dir, "--format", "all"])
    export_counts = {}
    if (export_dir / "export_manifest.json").exists():
        export_counts = json.loads((export_dir / "export_manifest.json").read_text(encoding="utf-8")).get("counts", {})
    summary = {
        "status": "OK",
        "model": args.model,
        "generation_config": {"think": bool(args.think), "num_predict": args.num_predict, "num_ctx": args.num_ctx, "max_turns": args.max_turns, "max_steps": args.max_steps, "tools": [t["function"]["name"] for t in TOOLS_SPEC]},
        "prompt_boundary": "local 9B model with a minimal tool-use prompt (think disabled by default); results do not rank frontier models",
        "stopped_due_to_time_budget": stopped,
        "overall": overall,
        "per_scenario": per_scenario,
        "runs": runs,
        "api_cost_cny": 0.0,
        "cost_note": "local Ollama inference on own GPU; zero paid API calls; electricity not monetized to avoid unverified tariff assumptions",
        "export_counts": export_counts,
        "export_exit_code": export.returncode,
    }
    dump_json(out_path, summary)
    print("TRACK_C_SUMMARY " + json.dumps({"rollouts": len(runs), "pass": overall["pass"], "fail": overall["fail"], "unverified": overall["unverified"], "error": overall["error"], "pass_rate": overall["pass_rate"], "stopped_due_to_time_budget": stopped}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
