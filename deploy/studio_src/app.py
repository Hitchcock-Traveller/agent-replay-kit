"""ModelScope Studio (魔搭创空间) demo for agent-replay-kit.

Runs the real 4-verb closed loop (reset -> record -> verify -> export) inside an isolated
temporary directory on every click. Uses only Python stdlib + the bundled
``agent_replay_kit`` package. ``gradio`` is imported lazily inside ``build_app()`` so
``run_demo()`` can be unit-tested on machines without Gradio installed.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

BUNDLE_ROOT = Path(__file__).resolve().parent
GITHUB_URL = "https://github.com/Hitchcock-Traveller/agent-replay-kit"
MS_REPO_URL = "https://modelscope.cn/models/HitchcockYYT/agent-replay-kit"

SCENARIOS = [
    ("S1 · OpenCode 会话格式修复 (Transcript format repair)", "s1_transcript_repair"),
    ("S2 · CAD 构件几何交付闸门 (CAD delivery gate)", "s2_cad_delivery"),
    ("S3 · 遥感植被指数与报告复现 (Vegetation index workflow)", "s3_rs_vegetation"),
]


def list_tasks(scenario_dir: str) -> list[str]:
    tdir = BUNDLE_ROOT / "tasks" / scenario_dir
    if not tdir.is_dir():
        return []
    return sorted(p.name for p in tdir.iterdir() if p.is_dir() and (p / "task.json").is_file())


def list_policies(scenario_dir: str, task_id: str) -> list[tuple[str, str]]:
    """Return (label, policy_key) pairs. policy_key is 'correct', 'no_sidecar', or solution filename."""
    task_dir = BUNDLE_ROOT / "tasks" / scenario_dir / task_id
    sol_dir = task_dir / "solutions"
    opts: list[tuple[str, str]] = [("参考正确策略 (expected PASS)", "correct")]
    if sol_dir.is_dir():
        for f in sorted(sol_dir.glob("solve_faulty_*.py")):
            opts.append((f"典型错误策略: {f.stem} (expected FAIL)", f.name))
    opts.append(("无期望值 sidecar 对照 (expected UNVERIFIED, exit 2)", "no_sidecar"))
    return opts


def _run_cli(args: list[str], env: dict[str, str], timeout: float = 90.0) -> tuple[int, str, str, float]:
    t0 = time.perf_counter()
    p = subprocess.Popen(
        [sys.executable, "-m", "agent_replay_kit", *args],
        cwd=str(BUNDLE_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=(subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0),
    )
    try:
        out, err = p.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        if os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(p.pid), "/T", "/F"], capture_output=True, timeout=10)
        else:
            p.kill()
        out, err = p.communicate(timeout=10)
        return -9, out or "", "TIMEOUT\n" + (err or ""), (time.perf_counter() - t0) * 1000
    return p.returncode, out or "", err or "", (time.perf_counter() - t0) * 1000


def run_demo(scenario_dir: str, task_id: str, policy_key: str) -> tuple[str, list[list], str, str, dict]:
    """Run one isolated closed-loop demo and return Gradio-friendly outputs.

    Returns (verdict_md, checks_table_rows, timing_md, export_md, trajectory_preview_dict)
    matching the 5 outputs wired in build_app().
    """
    src_task = BUNDLE_ROOT / "tasks" / scenario_dir / task_id
    if not src_task.is_dir():
        raise FileNotFoundError(f"Task not found in bundle: {scenario_dir}/{task_id}")

    base_env = dict(os.environ)
    base_env["PYTHONPATH"] = str(BUNDLE_ROOT) + (os.pathsep + base_env["PYTHONPATH"] if base_env.get("PYTHONPATH") else "")
    base_env["PYTHONIOENCODING"] = "utf-8"
    base_env["PYTHONDONTWRITEBYTECODE"] = "1"
    base_env["GIT_TERMINAL_PROMPT"] = "0"
    base_env["GCM_INTERACTIVE"] = "never"

    with tempfile.TemporaryDirectory(prefix="ark_studio_") as tmp:
        tmp_path = Path(tmp)
        work_ws = tmp_path / "workspace"
        run_dir = tmp_path / "run"
        exp_dir = tmp_path / "export"
        expect_override = None

        rc_reset, out_reset, err_reset, ms_reset = _run_cli(
            ["reset", "--task", str(src_task), "--workspace", str(work_ws)], base_env
        )
        if rc_reset != 0:
            raise RuntimeError(f"reset failed (rc={rc_reset}): {err_reset[-600:]}")

        sol_name = "solve_correct.py" if policy_key in ("correct", "no_sidecar") else policy_key
        sol_path = (src_task / "solutions" / sol_name).resolve()
        if not sol_path.is_file():
            raise FileNotFoundError(f"Solution script missing: {sol_name}")

        record_args = [
            "record", "--task", str(src_task), "--workspace", str(work_ws),
            "--out", str(run_dir), "--no-reset",
            "--agent-policy", f"studio_{policy_key}", "--timeout", "60",
            "--", sys.executable, str(sol_path),
        ]
        rc_rec, out_rec, err_rec, ms_rec = _run_cli(record_args, base_env)
        cmd_exit = None
        try:
            for line in out_rec.splitlines()[::-1]:
                if line.strip().startswith("{"):
                    cmd_exit = json.loads(line).get("command_exit_code")
                    break
        except Exception:
            pass

        verify_args = [
            "verify", "--task", str(src_task), "--workspace", str(work_ws),
            "--trajectory", str(run_dir / "trajectory.json"),
            "--out", str(run_dir / "verification_report.json"),
        ]
        if policy_key == "no_sidecar":
            verify_args.append("--no-sidecar")
        rc_ver, out_ver, err_ver, ms_ver_wall = _run_cli(verify_args, base_env)

        report = {}
        rep_path = run_dir / "verification_report.json"
        if rep_path.is_file():
            report = json.loads(rep_path.read_text(encoding="utf-8"))
        verdict = report.get("verdict", "ERROR" if rc_ver == 3 else f"UNKNOWN(rc={rc_ver})")
        code_map = {"PASS": 0, "FAIL": 1, "UNVERIFIED": 2}
        verdict_code = report.get("exit_code", rc_ver)

        # Export this single trajectory via the real `ark export` command.
        _run_cli(["export", "--input", str(run_dir), "--out", str(exp_dir), "--format", "all"], base_env)
        exp_manifest = {}
        if (exp_dir / "export_manifest.json").is_file():
            exp_manifest = json.loads((exp_dir / "export_manifest.json").read_text(encoding="utf-8"))
        counts = exp_manifest.get("counts", {})

        badge = {"PASS": "✅ PASS", "FAIL": "❌ FAIL", "UNVERIFIED": "⚠️ UNVERIFIED"}.get(verdict, f"❗ {verdict}")
        verdict_md = (
            f"## {badge} (exit code `{verdict_code}`)\n\n"
            f"- **任务**: `{scenario_dir}/{task_id}`\n"
            f"- **策略**: `{policy_key}`\n"
            f"- **通过检查项**: **{report.get('checks_passed', 0)} / {report.get('checks_total', 0)}**\n"
            f"- **自报一致性 (`self_report_consistent`)**: `{report.get('self_report_consistent')}`\n"
            f"- **内层命令退出码 (`command_exit_code`)**: `{cmd_exit}` "
            f"(注意：命令 exit 0 不等于任务 PASS，判分看独立 sidecar)"
        )

        checks_rows: list[list] = []
        for c in report.get("checks", []):
            measured = c.get("measured")
            m_str = json.dumps(measured, ensure_ascii=False)
            if len(m_str) > 180:
                m_str = m_str[:180] + "…"
            checks_rows.append([
                c.get("index"),
                c.get("type"),
                "✅" if c.get("passed") else "❌",
                str(c.get("detail", ""))[:160],
                m_str,
            ])

        ms_verify_report = report.get("duration_ms")
        total_ms = ms_reset + ms_rec + ms_ver_wall
        timing_md = (
            f"### 实测耗时与成本（本次浏览器点击实时运行）\n\n"
            f"| 阶段 | 耗时 |\n|---|---|\n"
            f"| `reset` 工作区快照恢复 | {ms_reset:.1f} ms |\n"
            f"| `record` 执行与轨迹记录 | {ms_rec:.1f} ms |\n"
            f"| `verify` 独立判分（report 内部计时 {ms_verify_report} ms） | {ms_ver_wall:.1f} ms |\n"
            f"| **闭环合计** | **{total_ms:.1f} ms** |\n\n"
            f"- API 调用次数：**0**；付费 API 成本：**¥0**（纯本地/容器内确定性执行）。"
        )

        traj_path = run_dir / "trajectory.json"
        traj_preview: dict = {"error": "trajectory.json not produced", "record_stderr": err_rec[-500:]}
        if traj_path.is_file():
            traj = json.loads(traj_path.read_text(encoding="utf-8"))
            steps_preview = []
            for s in traj.get("steps", [])[:15]:
                steps_preview.append({
                    "step_index": s.get("step_index"),
                    "tool_name": s.get("tool_name"),
                    "duration_ms": s.get("duration_ms"),
                    "feedback": s.get("feedback"),
                    "artifacts": s.get("artifacts"),
                    "result_sha256": (s.get("result") or {}).get("sha256", "")[:16],
                })
            traj_preview = {
                "schema_version": traj.get("schema_version"),
                "trajectory_id": traj.get("trajectory_id"),
                "outcome": traj.get("outcome"),
                "steps_total": len(traj.get("steps", [])),
                "steps_first_15": steps_preview,
            }

        sft_n = counts.get("sft_records", 0)
        dpo_n = counts.get("dpo_pairs", 0)
        bench_n = counts.get("benchmark_tasks", 0)
        if verdict == "PASS":
            gate_explain = "该轨迹判为 **PASS**，默认进入 **SFT 正样本**（OpenAI `messages` + `tool_calls`，工具调用与返回 100% 配对，不伪造思维链）。"
        elif verdict == "FAIL":
            gate_explain = "该轨迹判为 **FAIL**，默认**禁止进入 SFT**；但可作为同任务 DPO 偏好对的 **rejected（负样本）**（证据确凿的失败轨迹）。"
        else:
            gate_explain = "该轨迹判为 **UNVERIFIED**（缺少独立期望 sidecar），默认**既不进入 SFT，也不进入 DPO rejected**——「未验证 ≠ 做错」，防止标签噪声。"

        export_md = (
            f"### Verdict-Aware 导出闸门结果\n\n{gate_explain}\n\n"
            f"| 导出项 | 本次条数 | 规则 |\n|---|---|---|\n"
            f"| `sft.jsonl` | **{sft_n}** | 默认仅 `PASS` |\n"
            f"| `dpo.jsonl` | **{dpo_n}** | 需同一任务同时存在 PASS(chosen) 与 FAIL(rejected)，本次单条轨迹不配对 |\n"
            f"| `benchmark.jsonl` | **{bench_n}** | 任务定义与参考统计 |\n\n"
            f"> DPO 提示：`prompt` 为 system+user 消息，`chosen`/`rejected` 为提示词之后的 assistant/tool 消息序列（连续对话格式）。"
        )
        return verdict_md, checks_rows, timing_md, export_md, traj_preview


def _load_text(rel: str, fallback: str) -> str:
    p = BUNDLE_ROOT / rel
    return p.read_text(encoding="utf-8") if p.is_file() else fallback


def build_app():
    import gradio as gr

    with gr.Blocks(title="agent-replay-kit · 可重置可判分的 Agent 长程数据工具") as demo:
        gr.Markdown(
            f"# agent-replay-kit\n"
            f"**把真实工作空间变成可重置、可独立判分、可诚实导出 SFT / DPO / 评测基准的 Agent 任务**\n\n"
            f"魔搭 AI 公开赛 2027 · 课题 8.1（构建 Agent 长程推理数据的开源工具）\n\n"
            f"- GitHub 代码仓库：{GITHUB_URL}\n"
            f"- 魔搭项目/数据仓库：{MS_REPO_URL}\n"
            f"- 判分铁律：`PASS` (exit 0) / `FAIL` (exit 1) / `UNVERIFIED` (exit 2)，无独立期望值 sidecar 绝不给 PASS。"
        )
        with gr.Tab("在线跑通闭环 (Live Reset → Record → Verify → Export)"):
            with gr.Row():
                dd_sc = gr.Dropdown(
                    choices=[label for label, _ in SCENARIOS],
                    value=SCENARIOS[1][0],
                    label="场景 Scenario",
                    scale=2,
                )
                dd_task = gr.Dropdown(label="任务 Task", scale=2)
                dd_pol = gr.Dropdown(label="策略 Policy", scale=3)
            btn = gr.Button("运行闭环 Run Closed Loop", variant="primary")
            out_verdict = gr.Markdown()
            out_checks = gr.Dataframe(
                headers=["#", "检查类型", "通过", "详情", "实测值"],
                label="Sidecar 逐项独立检查",
            )
            out_timing = gr.Markdown()
            out_export = gr.Markdown()
            out_traj = gr.JSON(label="轨迹预览 (ark.schema/v1)")

            def _scenario_val(label: str) -> str:
                for lab, val in SCENARIOS:
                    if lab == label:
                        return val
                return label

            def _refresh_tasks(sc_label: str):
                sc_dir = _scenario_val(sc_label)
                ts = list_tasks(sc_dir)
                t0 = ts[0] if ts else ""
                pols = list_policies(sc_dir, t0) if t0 else []
                return (
                    gr.Dropdown(choices=ts, value=t0, label="任务 Task"),
                    gr.Dropdown(choices=[l for l, _ in pols], value=(pols[0][0] if pols else None), label="策略 Policy"),
                )

            def _refresh_pols(sc_label: str, t_id: str):
                sc_dir = _scenario_val(sc_label)
                pols = list_policies(sc_dir, t_id)
                return gr.Dropdown(choices=[l for l, _ in pols], value=(pols[0][0] if pols else None), label="策略 Policy")

            def _pol_key(sc_label: str, t_id: str, pol_label: str) -> str:
                for l, k in list_policies(_scenario_val(sc_label), t_id):
                    if l == pol_label:
                        return k
                return "correct"

            dd_sc.change(_refresh_tasks, [dd_sc], [dd_task, dd_pol])
            dd_task.change(_refresh_pols, [dd_sc, dd_task], [dd_pol])

            def _on_run(sc_label: str, t_id: str, pol_label: str):
                return run_demo(_scenario_val(sc_label), t_id, _pol_key(sc_label, t_id, pol_label))

            btn.click(_on_run, [dd_sc, dd_task, dd_pol], [out_verdict, out_checks, out_timing, out_export, out_traj])

            init_sc = SCENARIOS[1][1]
            init_ts = list_tasks(init_sc)
            init_t = init_ts[0] if init_ts else ""
            init_pols = list_policies(init_sc, init_t) if init_t else []
            demo.load(
                lambda: (
                    gr.Dropdown(choices=init_ts, value=init_t, label="任务 Task"),
                    gr.Dropdown(choices=[l for l, _ in init_pols], value=(init_pols[0][0] if init_pols else None), label="策略 Policy"),
                ),
                None,
                [dd_task, dd_pol],
            )

        with gr.Tab("实测结果 (Measured Results)"):
            gr.Markdown(_load_text("RESULTS.md", "未找到 RESULTS.md（打包 bundle 时会自动带上）。"))
            fig_dir = BUNDLE_ROOT / "figures"
            for fig_name in ("fig1_verdict_distribution.png", "fig2_data_export_pipeline.png", "fig3_timing_and_replay.png"):
                fp = fig_dir / fig_name
                if fp.is_file():
                    gr.Image(value=str(fp), label=fig_name, interactive=False)

        with gr.Tab("一键复现与链接 (Reproduce & Links)"):
            gr.Markdown(
                f"""
## 本地一键复现（零付费 API）

```bash
# Linux / macOS / Windows Git Bash
git clone {GITHUB_URL}.git
cd agent-replay-kit
bash scripts/reproduce.sh
```

Windows PowerShell（无需 Git Bash）：

```powershell
python scripts/reproduce.py
```

跑在线本地 LLM rollout（可选，需要本地 Ollama）：

```bash
bash scripts/reproduce.sh --with-llm
```

## 互链地址

- GitHub：{GITHUB_URL}
- 魔搭仓库：{MS_REPO_URL}
"""
            )
    return demo


if __name__ == "__main__":
    build_app().launch()
