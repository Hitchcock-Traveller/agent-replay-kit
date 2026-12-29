"""Fill README.md's RESULTS_TABLE markers from real measured summary JSON files.

Never hardcodes benchmark numbers: everything between
<!-- RESULTS_TABLE_START --> and <!-- RESULTS_TABLE_END --> is rebuilt from
runs/track_a_summary.json, runs/track_b_summary.json, runs/track_c_summary.json,
runs/external_crosscheck.json and results/dataset/export_manifest.json (when present).
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
START = "<!-- RESULTS_TABLE_START -->"
END = "<!-- RESULTS_TABLE_END -->"


def load_json(rel: str) -> dict | None:
    p = ROOT / rel
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def pct(x: float | None) -> str:
    return "—" if x is None else f"{100.0 * float(x):.1f}%"


def build_block() -> str:
    lines: list[str] = []
    lines.append("> 本表由 `tools/update_readme_results.py` 从 `runs/` 实测 JSON 自动生成，禁止手改数字。完整明细见 `docs/RESULTS.md`。\n")

    tb = load_json("runs/track_b_summary.json")
    if tb:
        lines.append("\n### Track B · 受控参考策略基准（K 次重复重置）\n")
        lines.append("| 场景 | 正确策略 PASS 率 | 错误策略拦截率(FAIL) | 无 sidecar UNVERIFIED 率 | K 次状态复现率 | 平均单轮耗时(ms) | API 成本 |")
        lines.append("|---|---|---|---|---|---|---|")
        ps = tb.get("per_scenario", {})
        all_per_task = tb.get("per_task", []) or []
        for sc in sorted(ps):
            r = ps[sc]
            sub_tasks = [t for t in all_per_task if t.get("scenario") == sc]
            if sub_tasks:
                rep_n = sum(1 for t in sub_tasks if t.get("correct_workspace_hash_identical")) / len(sub_tasks)
                pipe_mean = sum(float(t.get("mean_pipeline_ms") or 0) for t in sub_tasks) / len(sub_tasks)
            else:
                rep_n = r.get("reproducibility", {}).get("task_reproducibility_rate")
                pipe_mean = r.get("timing_ms", {}).get("pipeline_mean", 0)
            lines.append(
                f"| `{sc}` | {pct(r.get('correct_pass_rate'))} ({r.get('correct_pass',0)}/{r.get('correct_runs',0)}) "
                f"| {pct(r.get('faulty_interception_rate'))} | {pct(r.get('no_sidecar_unverified_rate'))} "
                f"| {pct(rep_n)} | {float(pipe_mean):.1f} | ¥0 |"
            )
        ov = tb.get("overall", {})
        if ov:
            rep = ov.get("reproducibility", {})
            t = ov.get("timing_ms", {})
            lines.append(
                f"| **合计/整体** | {pct(ov.get('correct_pass_rate'))} ({ov.get('correct_pass',0)}/{ov.get('correct_runs',0)}) "
                f"| {pct(ov.get('faulty_interception_rate'))} | {pct(ov.get('no_sidecar_unverified_rate'))} "
                f"| {pct(rep.get('task_reproducibility_rate'))} | {t.get('pipeline_mean', 0):.1f} | ¥0 |"
            )

    tc = load_json("runs/track_c_summary.json")
    if tc and tc.get("status") != "OLLAMA_UNAVAILABLE":
        lines.append("\n### Track C · 本地 LLM 在线工具调用 Rollout（Ollama 实测）\n")
        model = tc.get("model", "local")
        lines.append(f"模型：`{model}`（本地推理，不外推为前沿模型排名；token 与耗时为 Ollama 接口实测返回）\n")
        lines.append("| 场景 | Rollout 数 | PASS / FAIL / UNVERIFIED | 通过率 | 平均工具步数 | 总输入+输出 token | 平均耗时(s) | API 成本 |")
        lines.append("|---|---|---|---|---|---|---|---|")
        ps = tc.get("per_scenario", {})
        for sc in sorted(ps):
            r = ps[sc]
            toks = (r.get("total_prompt_eval_tokens") or 0) + (r.get("total_eval_tokens") or 0)
            lines.append(
                f"| `{sc}` | {r.get('rollouts_completed',0)} | {r.get('pass',0)} / {r.get('fail',0)} / {r.get('unverified',0)} "
                f"| {pct(r.get('pass_rate'))} | {(r.get('mean_tool_steps') or 0):.2f} | {toks} | {(r.get('mean_wall_sec_per_rollout') or 0):.1f} | ¥0 |"
            )
        ov = tc.get("overall")
        if ov:
            toks = (ov.get("total_prompt_eval_tokens") or 0) + (ov.get("total_eval_tokens") or 0)
            lines.append(
                f"| **合计** | {ov.get('rollouts_completed',0)} | {ov.get('pass',0)} / {ov.get('fail',0)} / {ov.get('unverified',0)} "
                f"| {pct(ov.get('pass_rate'))} | {(ov.get('mean_tool_steps') or 0):.2f} | {toks} | {(ov.get('mean_wall_sec_per_rollout') or 0):.1f} | ¥0 |"
            )

    ta = load_json("runs/track_a_summary.json")
    if ta:
        cs = ta.get("corpus_scan", {})
        rs = ta.get("replay_subset", {})
        lines.append("\n### Track A · 真实历史语料全量扫描与沙箱回放\n")
        lines.append(
            f"- 扫描文件 **{cs.get('files_scanned', 0)}** 个，共 **{cs.get('bytes_total', 0):,}** 字节、"
            f"**{cs.get('lines_total', 0):,}** 行；`tool_use` **{cs.get('tool_use_records', 0):,}** 次，"
            f"配对成功 **{cs.get('paired_total', 0):,}** 次，未配对孤儿 `tool_use` **{cs.get('unpaired_tool_use', 0):,}** 次，"
            f"孤儿 `tool_result` **{cs.get('orphan_tool_results', 0):,}** 次。\n"
            f"- 密钥脱敏命中 **{cs.get('redactions_applied', 0):,}** 处，宿主路径重定位 **{cs.get('path_rebases', 0):,}** 处；"
            f"扫描耗时 **{cs.get('wall_time_sec', 0):.2f} s**（吞吐 **{cs.get('throughput_mb_per_sec', 0):.1f} MB/s**）。\n"
            f"- 指纹配对 **{cs.get('fingerprint_pairs', 0):,}** 对，队列兜底 **{cs.get('queue_fallback_pairs', 0):,}** 对；**按工具名朴素 FIFO 的误配率 {pct(cs.get('naive_fifo_mispair_rate'))}**（{cs.get('naive_fifo_mispairings', 0):,} 次会配错）。\n"
            f"- 沙箱回放抽样 **{rs.get('samples_completed', 0)}** 条会话（无初始工作区文件的纯日志重放）：重执行步骤 **{rs.get('re_executed_steps', 0):,}**、"
            f"显式模拟回放 **{rs.get('simulated_steps', 0):,}**、安全过滤跳过 **{rs.get('skipped_unsafe_steps', 0):,}**；"
            f"重执行步骤环境反馈一致率 **{pct(rs.get('feedback_match_rate'))}**（仅统计可评估的重执行步骤，模拟回放不计入分子分母）。"
        )

    exp = load_json("results/dataset/export_manifest.json")
    if exp:
        c = exp.get("counts", {})
        lines.append("\n### 数据集导出（Verdict-Aware Export）\n")
        lines.append(
            f"LLM 训练导出（`results/dataset/`，仅含 `source_group=llm_rollout` 真实模型 rollout）："
            f"`sft.jsonl` **{c.get('sft_records', 0)}** 条（仅 PASS） · "
            f"`dpo.jsonl` **{c.get('dpo_pairs', 0)}** 对（chosen=PASS，rejected=FAIL） · "
            f"`benchmark.jsonl` **{c.get('benchmark_tasks', 0)}** 个任务。详见 `results/dataset/dataset_card.md`。"
        )
        ref = load_json("results/reference_fixtures/export_manifest.json")
        if ref:
            rc = ref.get("counts", {})
            lines.append(
                f"\n另有独立的参考策略自测夹具目录 `results/reference_fixtures/`（SFT {rc.get('sft_records', 0)} 条、DPO {rc.get('dpo_pairs', 0)} 对，"
                f"按 `(task_id, policy)` 去重）：其命令是调用参考脚本，仅供测试本工具 reset/verify/export 链路，**不作为通用模型训练正样本**。"
            )

    cc = load_json("runs/external_crosscheck.json")
    if cc and cc.get("stl_files_checked"):
        lines.append("\n### 外部几何判分交叉核对（对比本机 `cad-delivery-gate`）\n")
        lines.append(
            f"抽查 STL 产物 **{cc.get('stl_files_checked', 0)}** 个：与 `cad-delivery-gate` 二进制 PASS/FAIL 一致率 "
            f"**{pct(cc.get('binary_agreement_rate'))}**，最大体积相对偏差 **{cc.get('max_volume_rel_diff_pct', 0):.4f}%**，"
            f"最大面积相对偏差 **{cc.get('max_area_rel_diff_pct', 0):.4f}%**。"
        )

    return "\n".join(lines) + "\n"


def main() -> int:
    p = ROOT / "README.md"
    text = p.read_text(encoding="utf-8")
    if START not in text or END not in text:
        raise SystemExit("README markers missing")
    pre, rest = text.split(START, 1)
    _, post = rest.split(END, 1)
    block = "\n" + build_block() + "\n"
    p.write_text(pre + START + block + END + post, encoding="utf-8", newline="\n")
    print("README_RESULTS_UPDATED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
