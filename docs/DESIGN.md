# agent-replay-kit 设计文档 / Design Document

- 项目：`agent-replay-kit`（CLI：`ark` / `agent-replay-kit`，Python 包：`agent_replay_kit`）
- 赛事：魔搭 AI 公开赛 2027（AI Hackathon Tour 2027）· 课题 8.1「构建 Agent 长程推理数据的开源工具」
- 许可证：MIT（代码）/ CC BY 4.0（随附示例导出数据）
- 文档版本：v0.1（MVP 设计基线，所有性能与通过率数字以 `docs/RESULTS.md` 与 `runs/` 实测输出为准）
- 证据标记约定：✅ 已实测验证 / 🔶 推断或定性判断 / ⚠️ 未验证或待确认

---

# 第一篇 · 中文设计

## 1. 问题定义（Problem）

大模型 Agent 在长程任务（数十到数百次工具调用、跨文件状态演化、环境反馈噪声大）中的训练与评测，卡在四个互相咬合的工程断点上：

1. **真实工作空间不可重置**：开发机上的目录是持续演化的。没有内容寻址快照与受控恢复，第二次运行面对的初始状态已经和第一次不同，轨迹不可比、结果不可复现。
2. **工具调用与环境反馈记录割裂**：本机实测 OpenCode 导出的会话 JSONL（`~/.claude/transcripts/`）采用扁平事件流：`user` / `tool_use` / `tool_result` 三种记录。对最近 50 个会话的抽样解析（✅ 2026-12-29 实测）发现：
   - 记录中**没有 `tool_call_id`**，也没有独立的 `assistant` 文本记录；
   - `tool_use` 与 `tool_result` 不保证紧邻（50 个会话中 2,102 次 `tool_use`、2,066 次 `tool_result`，紧邻配对 1,823 对，净缺口 36 次——来自中断、并行交错或后台任务）；
   - 部分 `tool_output` 为空对象 `{}`（抽样 2,066 条结果中 107 条）；
   - 参数与返回里写死了宿主机绝对路径（如 `C:\Users\...`），换一台机器就无法回放；
   - 真实命令返回里可能夹带 API Key、token、个人路径，直接导出成公开训练集会泄露隐私。
3. **「工具 exit 0」被误当成「任务做对」**：Agent 很容易产出「脚本跑通了，但结果错了」的静默失败（silent success）。本机 `cad-delivery-gate` 的真实案例（✅ 已读其 SKILL.md 并跑通 13 项 selftest）记录过：工具报告 `ok`、exit 0，但布尔切割没切中；模型体积对不上解析几何期望值。只看退出码会把错误轨迹标成正样本喂进 SFT。
4. **导出格式不满足训练框架硬约束**：主流 SFT 框架要求每条 `assistant.tool_calls[i]` 都有对应的 `role="tool"` 消息；中断轨迹、未配对孤儿调用、伪造的「思维链补写」都会让训练崩溃或污染数据分布。同时「未验证（UNVERIFIED）」轨迹常被悄悄混入正样本。

**核心主张**：Agent 长程数据的质量上限不由「录了多少条」决定，而由 **可重置（Resettable）、可归因（Attributable）、可独立判分（Independently Verifiable）、诚实分级导出（Verdict-Aware Export）** 决定。`agent-replay-kit` 用「任务包（Task Package）+ 期望 sidecar（`.expect.json`）+ 三态判分（PASS / FAIL / UNVERIFIED）」把这三个机制焊死在一个零运行时依赖的工具里。

---

## 2. 场景选择（Scenarios）

围绕课题「选择一个科研或工业场景，把真实工作空间转化为可重置的 Agent 任务」，我们选择 **1 个主场景（Agent 自身科研工程工作空间）+ 2 个附加科研/工业场景**。三者全部可在普通 PC（含 Windows，无商业软件依赖）上一键复现，不需要 ENVI、CUDA 训练集群或付费 API。

| 编号 | 场景 | 来源与真实性 | 长程性来源 | 独立判分依据 | 典型失败陷阱（负样本来源） |
|---|---|---|---|---|---|
| **S1（主场景）** | **OpenCode 会话轨迹格式修复与沙箱重放** | 双层：① **任务基准夹具**用确定性合成的 OpenCode 格式会话（零私有对话、跨机器可复现）；② **Track A 语料实验**对本机真实 `~/.claude/transcripts/` 做全量流式聚合统计（只输出计数与吞吐指标，不导出任何原始对话内容；实时语料随会话增长，具体数字与扫描时间戳以 `runs/track_a_summary.json` 为准） | 单会话数十至数百次工具调用；跨文件编辑、命令执行、交错并行结果 | 配对完整性、路径重定位覆盖率、密钥脱敏计数、沙箱重放一致性、SFT 可配对校验（JSON Schema） | 孤儿 `tool_use`（无返回）、孤儿 `tool_result`、非紧邻乱序返回、路径泄漏、密钥泄漏、不安全命令混入沙箱 |
| **S2（附加·工业/CAD）** | **CAD 构件生成与几何交付闸门** | 工业零件交付：带孔板 / 箱体 / 凸台（STL 网格，纯 Python 标准库生成与重测） | 参数理解 → 建模脚本编写 → 运行 → 网格拓扑检查 → 交付报告生成 → 按判分反馈返修 | **纯标准库独立重测**：散度定理体积、叉积表面积、包围盒、质心、水密边配对（无向边多重集），不读建模脚本自报数字 | 「静默成功」陷阱：布尔切割未生效/孔径用错（exit 0 但体积错）、非水密网格、自报数字与实测矛盾；无 sidecar 时必须 UNVERIFIED |
| **S3（附加·遥感科研）** | **遥感植被指数计算与实验报告复现** | 确定性生成的多光谱波段栅格夹具（明确标注 synthetic fixture，不冒充真实卫星影像）+ 科研计算工作流 | 读取元数据（波段映射、scale/offset）→ 计算 NDVI/NDWI 等指标 → 异常值/NoData 掩膜 → 输出 `stats.json` 与 `report.md` | 独立参考实现重算统计量（均值/标准差/阈值面积占比，容差比较）+ 报告关键数值与 `stats.json` 一致性 | 波段顺序认错（B4/B8 颠倒）、忘记反射率 scale factor、把 NoData 计入均值、报告手抄数字与 JSON 不一致 |

**为什么不把「ENVI GUI 实习报告」放进核心实验**：ENVI 是商业 GUI 软件，评委与第三方无法在普通环境 headless 重跑；比赛规则明确「核心实验无法复现 = 违规」。因此我们把可复现性置于场景噱头之上（遥感场景用纯 NumPy/标准库波段数组代替 ENVI 专有流程，并如实披露）。

---

## 3. 总体架构（Architecture）

### 3.1 零依赖核心 + 可插拔执行器

核心库 `agent_replay_kit` 只依赖 Python ≥3.10 标准库（`json` `hashlib` `shutil` `subprocess` `struct` `math` `re` `argparse` `dataclasses` `pathlib` 等）。`pytest` 仅用于测试，`matplotlib` 仅用于画结果图，`numpy` 仅在本机交叉核对 `cad-delivery-gate` 时使用（非必需）。

```text
┌──────────────────────────────────────────────────────────────────┐
│                         CLI (`ark`)                              │
│  reset   record   replay   verify   export   snapshot   ingest-scan│
└───────┬────────┬─────────┬─────────┬─────────┬─────────┬──────────┘
        │        │         │         │         │         │
  ┌─────▼───┐ ┌──▼───────┐ │  ┌──────▼───────┐ │  ┌──────▼─────────┐
  │Workspace│ │ Recorder │ │  │  Verifier    │ │  │   Exporter     │
  │ Snapshot│ │ Live     │ │  │ expect.json  │ │  │ sft / dpo /    │
  │Manifest │ │ Wrapper  │ │  │ stdlib STL   │ │  │ benchmark.jsonl│
  │SafeWipe │ │ Import   │ │  │ JSON/text/   │ │  │ dataset_card.md│
  │Junction │ │ Transcript│ │ │ cmd checks   │ │  │ manifest+sha256│
  │Guard    │ │ Pairing  │ │  │ Self-report  │ │  │ SFT pairing    │
  └─────┬───┘ │ Redact  │ │  │ contradiction│ │  │ gate           │
        │     │ Rebase  │ │  └──────────────┘ │  └────────────────┘
        │     └────┬────┘ │
        │     ┌────▼──────▼────┐
        │     │ Replay Engine  │  白名单沙箱执行 / 模拟回放显式标注
        │     │ (sandbox jail) │
        └────►└────────────────┘
```

### 3.2 模块划分

- `agent_replay_kit/schema.py`：`ark.schema/v1` 数据类、序列化/反序列化、结构校验（`validate_trajectory`），内置 `SCHEMA_JSON`（并导出到 `schemas/ark.schema.v1.json`）。
- `agent_replay_kit/workspace.py`：
  - 文件哈希清单（`sha256`、字节数、相对 POSIX 路径）；
  - 快照打包/恢复；
  - **三重防误删保险**（吸收本机 2026-08-03 junction 删除事故与误清目录教训）：
    1. 永不跟随符号链接/junction/reparse point（`os.path.islink` + Windows `FILE_ATTRIBUTE_REPARSE_POINT` 检测）；快照遇到 junction 直接报错拒绝打包；
    2. `reset` 清理目标前校验目标路径不是盘符根目录、不是用户主目录、不含 `.agents` 等保护区；
    3. 非空目录必须含 `.ark_workspace.json` 管理标记（或用户显式传 `--force-non-ark-dir`）才允许清空。
- `agent_replay_kit/recorder.py`：
  - `Recorder` 上下文管理器与 `record --cmd` 子进程包装：每步记录参数、返回、耗时（`duration_ms`）、退出码、错误类型，以及**步级文件系统 diff**（新增/修改/删除文件的 sha256 前后值）；
  - 大输出保护：正文超过 `max_output_chars`（默认 32,000）截断存储，同时保留完整输出的 `sha256` 与 `original_bytes`，`truncated=true`，绝不无声截断。
- `agent_replay_kit/transcript.py`：
  - 解析两种真实日志格式：① OpenCode 扁平格式（`user`/`tool_use`/`tool_result`）；② Claude Code 嵌套格式（`message.content` 中的 `tool_use`/`tool_result` block）——同一套配对与清洗管线，扩大社区适用范围；
  - **配对算法**：有 `id`/`tool_use_id` 时按 ID 精确配对；无 ID 时（OpenCode 扁平日志）优先按 `(tool_name, canonical_json(tool_input))` FIFO 匹配（因为 `tool_result` 自带 `tool_input`），其次按 `tool_name` 队列 FIFO 兜底；仍未配对的记为 `interrupted`（孤儿 `tool_use`）或 `orphan_result`（孤儿返回）；
  - **路径重定位（Rebasing）**：把 `--rebase-prefix`（支持多个旧根）或自动识别的用户主目录前缀替换为 `${WORKSPACE}` 占位符，相对化文件路径，统计 `path_rebases`；
  - **密钥脱敏（Redaction）**：内置正则识别 `sk-...`、`ghp_...`、`github_pat_...`、`AKIA...`、`Bearer ...`、`-----BEGIN ... PRIVATE KEY-----`、常见 `api_key/token/password = "..."` 赋值模式，替换为 `[REDACTED_SECRET]` 并计数，默认开启且不可静默关闭（关闭需显式 `--no-redact` 并在 manifest 标红警告）。
- `agent_replay_kit/replay.py`：
  - 先把工作区 `reset` 到初始快照，再按 `step_index` 顺序回放；
  - `read`/`write`/`edit` 在 workspace 沙箱内用 jail 路径解析执行（`Path.resolve()` 必须落在 workspace 内，拒绝 `..` 逃逸与符号链接逃逸）；
  - `bash` 命令过**安全白名单**（允许 `python`/`python3` 运行工作区内脚本、`ls`/`dir`/`cat`/`type`/`echo`/`grep`/`findstr`/`wc`/`head`/`tail`/`mkdir` 等只读或局部写命令；拒绝任何联网、进程终止、递归删除、包安装、系统配置、`..` 越界、外部盘符绝对路径命令）后才在 `cwd=workspace`、带超时与隔离环境变量下重跑；
  - 其余工具（`task`、`look_at`、MCP、GUI 等）标记 `replay_status="simulated_from_log"`，回放结果来自日志而非重新执行——**报告中分开统计 `re_executed` 与 `simulated_from_log`，绝不把模拟回放冒充重新执行**。
- `agent_replay_kit/verifier.py`：
  - 读取 `expect.json`（期望值 sidecar），逐项执行独立检查；
  - **无 sidecar 或 `checks` 为空 → `UNVERIFIED`（exit 2）**，绝不默认 PASS；
  - 任一 check 失败或产物缺失/损坏 → `FAIL`（exit 1）；
  - 全部 check 通过且 sidecar 非空 → `PASS`（exit 0）；
  - 可选 `--check-schema` 同时校验轨迹 JSON Schema 与工具调用配对完整性（结果写入报告 `trajectory_health` 字段，不篡改几何/任务判定的语义）。
- `agent_replay_kit/exporter.py`：
  - **SFT**：仅导出 `verdict == PASS` 且配对完整的轨迹（除非显式 `--include-unverified` 并写入告警统计）。输出 OpenAI `messages` + `tool_calls` 格式：每个 `tool_call` 紧跟一条 `role: "tool"` 且 `tool_call_id` 对应的消息；assistant 的 `content` 在日志没有真实文本时设为 `null`，**绝不编造 CoT/推理文本**。导出前跑确定性断言（100% tool_call 有响应、无 `[REDACTED_SECRET]` 外疑似密钥模式）。
  - **DPO**：按 `(task_id, source_group)` 分组（`source_group` 区分 `llm_rollout` 真实模型 rollout 与 `reference` 参考策略，避免 1 步脚本策略在「步数最少」规则下挤掉多轮 LLM 偏好对），组内 `chosen` 取 `PASS` 轨迹（同组多条 PASS 时取步数更少/耗时更短者），`rejected` 只取 `FAIL`（**不取 `UNVERIFIED`**——没验证不等于做错；Ollama 后端崩溃导致的未完成任务也保持 `UNVERIFIED` 且标 `infrastructure_failure`，绝不当作模型 FAIL 进 DPO）；同组同时存在 PASS 与 FAIL 才产出一个 pair，并在 `meta` 中记录 `source_group`/`chosen_source`/`rejected_source`。
  - **Benchmark**：导出可执行任务描述（instruction、快照清单 sha256、reset/verify 参数、sidecar 内容、参考运行统计），配合 `task.json` 目录可直接 `ark reset` + `ark verify`。
  - 每个导出目录附带 `dataset_card.md`（数据来源、脱敏统计、三态占比、许可、已知偏差）与 `export_manifest.json`（每个导出文件的 sha256、记录数、参数）。

### 3.3 三态判分与退出码契约（与 `cad-delivery-gate` 对齐）

| Verdict | 退出码 | 语义 | 能否进 SFT（默认） | 能否当 DPO rejected |
|---|---|---|---|---|
| `PASS` | `0` | 存在非空独立期望 sidecar，且所有检查实测通过、无自相矛盾 | 是 | 否（作为 chosen） |
| `FAIL` | `1` | 产物缺失/为空/不可读、检查不通过、或工具自报与独立实测矛盾 | 否 | 是（确认做错，负样本可信） |
| `UNVERIFIED` | `2` | 没有提供独立期望 sidecar（或 checks 为空），或显式要求的拓扑检查被降级但核心意图未证实 | 否（显式 flag 才放行且单独计数） | 否（不确定，拒绝当负样本） |

命令行参数错误、轨迹文件损坏无法解析等工具自身错误退出码为 `3`（避免与三态语义混淆），在文档和代码中保持唯一口径。

---

## 4. 统一数据 Schema（`ark.schema/v1`）

### 4.1 顶层轨迹对象

| 字段 | 类型 | 说明 |
|---|---|---|
| `schema_version` | str | 固定 `"ark.schema/v1"` |
| `trajectory_id` | str | 稳定 ID（内容哈希或显式 run_id 生成） |
| `task` | object | `{task_id, title, scenario, instruction, language, tags, snapshot_sha256}` |
| `run` | object | `{run_id, started_at, ended_at, duration_ms, agent: {framework, model, policy}, environment: {os, python_version, machine}, source: {kind, source_file_sha256, redactions_applied, path_rebases, re_executed_steps, simulated_steps, skipped_unsafe_steps}}` |
| `steps` | array | 见 §4.2，按时间/逻辑顺序排列 |
| `outcome` | object | `{verdict, exit_code, checks_passed, checks_total, self_report_consistent, verified_at}` |
| `provenance` | object | `{license: "CC-BY-4.0", collector: "agent-replay-kit", deidentified: true, synthetic_cot: false}` |

### 4.2 单步 `Step` 对象

```json
{
  "step_index": 0,
  "step_id": "s0000",
  "tool_call_id": "call_9f86d081884c7d65",
  "parent_step_id": null,
  "timestamp_start": "2026-12-29T08:00:00.000Z",
  "timestamp_end": "2026-12-29T08:00:00.182Z",
  "duration_ms": 182.4,
  "tool_name": "write",
  "arguments": {"filePath": "${WORKSPACE}/src/solve.py", "content": "..."},
  "result": {"content": "File written", "sha256": "…", "truncated": false, "original_bytes": 11},
  "feedback": {"exit_code": 0, "ok": true, "status": "ok", "error_type": null},
  "artifacts": {
    "created": [{"path": "src/solve.py", "sha256": "…"}],
    "modified": [{"path": "out/stats.json", "before_sha256": "…", "after_sha256": "…"}],
    "deleted": []
  },
  "replay": {"status": null, "feedback_match": null}
}
```

字段语义硬约束：
- `feedback.status ∈ {"ok", "error", "interrupted", "orphan_result"}`；`interrupted` / `orphan_result` 的 `tool_call_id` 在 SFT 导出时**必须被修复配对或整条轨迹被拦截**，绝不原样输出残缺 OpenAI tool 消息序列。我们的选择是：默认导出策略对 `interrupted` 步骤合成显式环境超时/中断反馈 `role: "tool"` 消息（内容如 `[ENV INTERRUPTED: no tool result recorded]`，`ok=false`），使 OpenAI 配对约束 100% 满足且保留真实失败上下文；同时在 `meta.repaired_interrupted_steps` 中显式计数披露——不隐瞒修复动作。`orphan_result`（没有对应 assistant 调用）不映射为非法 `role: "tool"` 消息，而是合并进前一条上下文注释或丢弃并在 `meta.dropped_orphan_results` 计数。
- `artifacts` 只记录相对工作区路径，不记录宿主机绝对路径。

### 4.3 期望 Sidecar（`expect.json`）检查类型

1. `file_exists`：`{type, path}`
2. `file_nonempty`：`{type, path, min_bytes?}`
3. `sha256`：`{type, path, value}`
4. `json_field`：`{type, path, field: "a.b.0.c", op: "eq"|"approx"|"gt"|"lt"|"in", value, tol?}`
5. `text_contains`：`{type, path, pattern, case_sensitive?}`
6. `text_regex`：`{type, path, pattern}`
7. `stl_geometry`：`{type, path, volume_mm3?, area_mm2?, com_mm?, bbox_mm?, min_facets?, require_watertight?, tol_relative?, tol_absolute?}` —— 纯标准库从二进制/ASCII STL 重新解析三角形并积分，不读任何建模脚本输出。
8. `command`：`{type, cmd: [...], cwd?: ".", expect_exit_code?: 0, stdout_regex?: "...", timeout_sec?: 60}` —— 独立复现/检查脚本（例如用户要求的「复现脚本 + 期望值 sidecar」双重验证）。
9. `self_report_match`：`{type, claim_path: "out/claim.json", measured_check_index: 0}` 或通用 `{type: "self_report_match", json_path: "out/claim.json", field: "volume_mm3", actual_source: "stl_geometry.volume_mm3", target: "plate.stl", tol_relative: 0.01}` —— 把「Agent 自称交付的指标」与「从产物重测的指标」对比，不一致直接 `FAIL`。MVP 采用简化稳定形式：`{type: "self_report_match", report_file: "out/claim.json", field: "volume_mm3", measure: {"kind": "stl_volume", "path": "plate.stl"}, tol_relative: 0.01}`。

---

## 5. 评测方案（Evaluation Plan）

### 5.1 三条实验轨道（诚实区分「真实历史轨迹」「确定性基线策略」「真实本地 LLM 在线 rollout」）

为防止「拿脚本假扮 LLM 实验」，所有数字按轨道分开汇报：

- **Track A · 真实历史语料清洗与重放（全量 + 确定性抽样）**
  - 对 `~/.claude/transcripts/` **全量 `.jsonl`** 跑流式解析与配对/脱敏/路径统计（无抽样偏差），报告：文件总数、可解析记录数、JSON 解析失败行数、`tool_use`/`tool_result` 总数、精确指纹配对数、队列兜底配对数、孤儿调用数、脱敏命中次数、路径重定位次数、总耗时与吞吐（MB/s）。原始轨迹里模型为真实用户历史模型（Kimi/GLM/DeepSeek 等，以日志内容为准，⚠️ 日志本身不含模型字段时不猜测模型名）。
  - 从满足条件的会话中用固定 seed 抽取子集，重定位路径到临时沙箱工作区，执行 `replay`（白名单内重执行 + 白名单外显式模拟），报告 `re_executed` 比例与 `feedback_match` 复现一致率。
  - 派生「真实轨迹修复任务」benchmark 任务：给定一段含乱序/孤儿/绝对路径/模拟密钥的原始日志（模拟密钥由程序在副本中注入用于脱敏压力测试并明确标注 injected fixture，同时统计真实自然出现敏感模式的数量），让被测策略（确定性修复脚本 vs 本地 LLM）输出规范化轨迹 JSONL，由 `expect.json` 判分。

- **Track B · 三场景受控基准（确定性参考策略 × 重复重置 K=3）**
  - 为 S2、S3 设计多任务实例（例如 S2：无孔方板、带孔板、错孔位/带凸台参数变体等 ≥4 个任务；S3：不同波段顺序、含 NoData、不同 scale 的 ≥4 个栅格任务；S1：≥4 个真实会话派生的轨迹修复任务）。
  - 每个任务用确定性策略跑：① 正确策略（预期 `PASS`）；② 典型错误策略（模拟孔径未切/漏写孔壁、波段颠倒/未乘 scale/把 NoData 算入均值 → 预期 `FAIL`）；③ 无 sidecar 对照（把 `expect.json` 移走再 `verify` → 预期 `UNVERIFIED`）。
  - 每个任务重复 `reset → record → verify → export` **K=3 次**，测：
    - **判分一致率 / 通过率**（正确策略 PASS 率应=100%，错误策略被拦截率 FAIL=100%，无 sidecar 时 UNVERIFIED=100%——若出现正确策略不 PASS 或错误策略漏判 PASS，属于工具缺陷，如实报出并修 bug）；
    - **复现率**（K 次运行的最终工作区产物 manifest sha256 完全一致的比例，以及 `verdict` 一致比例）；
    - **耗时**（`reset`、单步 `record`、`verify`、`export` 各阶段毫秒级实测）；
    - **成本**：API 调用次数 = 0，API 费用 = ¥0；CPU 墙钟时间实测。

- **Track C · 真实本地 LLM 在线 Agent Rollout（Ollama `qwen3.5:9b`，本机已实测服务在线 ✅）**
  - 用 Ollama `/api/chat`（原生 `tools` function calling，JSON tool call）驱动一个最小 ReAct/工具调用循环，工具集为沙箱内 `read_file` / `write_file` / `edit_file` / `run_python`（或白名单 `bash`）/ `submit`，在 reset 后的隔离工作区里跑 S2、S3 与 S1 修复任务。
  - 每次 rollout 通过 `ark.recorder` 写入统一 schema → `ark verify` 独立判分 → `ark export` 自动汇聚多温度/多种子（如 temperature 0.2 / 0.8）的真实 PASS 轨迹进 SFT、同任务 PASS vs FAIL 配对进 DPO。
  - 汇报每个场景的 LLM 真实通过率（PASS / (PASS+FAIL+UNVERIFIED)）、平均轮数、平均工具调用数、Ollama 返回的 `prompt_eval_count` 与 `eval_count` 实测 token 数、单条轨迹墙钟耗时、API 成本（¥0 本地推理；电费不折算成精确金额，避免编造电价，仅报告 token 与时长）。
  - 本地模型结果**不外推**为 GPT/Claude 等前沿模型成绩，明确写「该通过率仅反映本地 9B 模型 + 极简提示词在固定任务集上的表现，用于验证数据生产闭环，不构成模型能力排行榜」。

### 5.2 交叉验证（External Cross-Check）

- S2 的所有 STL 产物除用 ARK 纯标准库 `stl_geometry` 检查外，额外调用本机真实 `cad-delivery-gate/scripts/delivery_gate.py`（内部走 `mesh_probe.py` + numpy）独立重测体积、面积、水密性与三态结论，报告 **ARK 判定与 cad-delivery-gate 判定的一致率**。若本机存在 `verify_task.py`（`~/.agents/bin/verify_task.py`），对项目关键交付文件与导出的 CAD 产物跑外部 `verify_task.py` Layer 1 / CAD gate 交叉验证并保存原始 stdout 日志。
- 单元测试使用 `pytest` 覆盖：快照与重置幂等、junction/symlink 不跟随、非 ARK 目录防误删、OpenCode/Claude Code 双格式解析、乱序/孤儿/空 `tool_output` 配对、路径 rebasing、密钥正则脱敏、截断+sha256 保留、重放沙箱路径逃逸拦截与危险命令拦截、三态判分与退出码（PASS=0/FAIL=1/UNVERIFIED=2）、SFT 100% 配对、DPO 不取 UNVERIFIED、导出 manifest 哈希稳定。

### 5.3 输出指标表与最小可视化

- `docs/RESULTS.md`：由脚本从实测 `runs/benchmark_summary.json` **自动生成**（禁止手抄数字进 README/RESULTS，防止转写漂移），包含：
  - Track A 全量语料统计表；
  - Track B 各场景通过率 / 拦截率 / 复现率 / 各阶段耗时 / 成本表；
  - Track C 本地 LLM 分场景通过率、平均步数、token 用量与耗时表；
  - SFT / DPO / benchmark 导出条数与 SFT 结构合法率；
  - 外部 `cad-delivery-gate` 交叉一致率。
- 图（`docs/figures/`）：① 三场景判分分布堆叠条形图（PASS/FAIL/UNVERIFIED，区分策略类型或 LLM）；② 数据漏斗图（原始记录 → 配对成功 → 路径脱敏 → 判分 → SFT/DPO/Benchmark 导出量）。图由 `scripts/make_figures.py` 读真实 JSON 生成。

---

## 6. 风险与局限（Risks & Limitations）

1. **重放等价性有边界**：有副作用或依赖外部状态的命令（网络请求、GUI 软件、后台守护进程、跨会话环境变量）无法在工作区沙箱里忠实重放。我们的处理是显式白名单 + `simulated_from_log` / `skipped_unsafe` 标记并在统计中分开汇报；沙箱是**进程级路径与命令过滤**，不是 VM/容器级强隔离——因此默认不在未审查的真实 `bash` 历史命令上做无限制执行。
2. **无 ID 日志的配对存在歧义上界**：同一毫秒内发出多个完全同名同参数的并行调用时，指纹 FIFO 仍无法区分具体哪一个对应哪条返回（若返回内容不同，顺序交换可能交换返回归属）。我们在报告中给出同指纹并发冲突的计数，并承认这是原始日志缺少 `tool_call_id` 导致的不可消除信息损失。
3. **脱敏正则非绝对完备**：自定义格式或分段拼装的密钥可能漏检；因此数据集公开发布前仍建议人工抽检，且我们默认导出不含原始大段命令 stderr 的完整环境信息。开源仓库**不直接打包用户私有原始会话日志**，只打包脱敏后的样例子集与可重跑的生成脚本（全量私有路径的脱敏在本地完成）。
4. **STL 检查只证明几何不等于意图**：与 `cad-delivery-gate` 一样，几何吻合不自动等于工程图纸正确；sidecar 期望值本身的正确性由任务作者对解析公式负责（如孔壁面积是加不是减）。
5. **三态判分依赖 sidecar 质量**：`UNVERIFIED` 是诚实兜底，但若任务作者写了过宽的容差或过弱的检查，`PASS` 的含金量会下降；所以评测方案要求同时跑错误策略验证「负样本拦截率」，证明 sidecar 有区分度（discriminative validity）。
6. **本地 9B LLM 结果的外推边界**：`qwen3.5:9b` 的小样本通过率与工具调用格式遵守能力受模型规模与提示词影响；DPO 的 chosen/rejected 对来自同任务不同 rollout/策略，其偏好只绑定「独立验证结果」这一信号，未做人工偏好标注。
7. **跨平台差异**：Windows 路径分隔符、编码（GBK/UTF-8）、换行符（CRLF/LF）会影响 `sha256` 文件哈希比对；因此哈希检查默认针对字节级 sha256（适合精确快照恢复），文本类检查用内容正则/JSON 字段，复现脚本统一使用 UTF-8 与 Python 跨平台 API。
8. **与现有工具的关系（定位 🔶 定性判断，非跑分对比）**：SWE-bench / OSWorld / AgentBench 等提供了优秀的评测环境或任务集，但大量个人与实验室的真实 Agent 工作发生在非 Docker 的科研/工程本地目录里，且已有日志格式不一、缺少 ground-truth sidecar。`agent-replay-kit` 的定位是**轻量、零依赖、能把已有本地工作目录与已有会话日志转化为可判分任务包的中间层工具**，也可把 S2/S3 式任务包迁移进容器运行。这是互补而非替代关系。

---

# Part II · English Design

## 1. Problem Statement

Long-horizon agent training and evaluation fail not because of a lack of raw logs, but because of four coupled engineering gaps:

1. **Non-resettable workspaces**: Real development and research directories drift over time. Without content-addressed snapshots and guarded restoration, two rollouts never start from the same state.
2. **Broken tool-call / feedback linkage**: Real OpenCode session exports on this machine (`~/.claude/transcripts/`) store flat `user` / `tool_use` / `tool_result` JSONL records **without `tool_call_id` and without assistant reasoning text**. Measured on the 50 most recent sessions (2026-12-29): 2,102 `tool_use` vs 2,066 `tool_result` records, only 1,823 immediately adjacent, 36 net unmatched `tool_use` records, and 107/2,066 `tool_output` payloads equal to `{}`. Arguments contain machine-specific absolute paths (`C:\Users\...`) and may embed API tokens or secrets.
3. **"Exit code 0" conflated with task success**: Agents routinely produce silent successes — a script exits 0, yet the boolean cut missed the part or the NDVI used swapped bands. Self-reported metrics cannot be the only evidence (the core lesson of local `cad-delivery-gate`: PASS / FAIL / UNVERIFIED must never collapse into two states).
4. **Training-hostile exports**: SFT frameworks reject conversations where an assistant `tool_call` lacks a matching `role="tool"` message. Naive pipelines either crash on interrupted traces, fabricate chain-of-thought to pad empty assistant turns, or silently mix unverified traces into positive SFT data.

**Thesis**: Long-horizon data quality is bounded by whether tasks are **resettable, steps are attributable, outcomes are independently verifiable against an expectation sidecar, and exports are verdict-aware**. `agent-replay-kit` (`ark`) implements this as a zero-runtime-dependency Python ≥3.10 package and CLI.

## 2. Target Scenarios

We pair one primary agent-engineering scenario with two scientific/industrial scenarios. All run headless on a commodity PC without commercial software (no ENVI license, no paid API keys required).

- **S1 (Primary) — OpenCode transcript format repair & sandbox replay**: Normalizes OpenCode flat JSONL (and Claude Code nested `message.content` JSONL) into `ark.schema/v1`. Fingerprint-queue pairing joins `tool_use` to `tool_result` even when interleaved or non-adjacent; orphans are explicitly classified (`interrupted` / `orphan_result`); host paths are rebased to `${WORKSPACE}`; secrets are redacted with counters. **Privacy by construction**: the shipped benchmark task fixtures are deterministic *synthetic* OpenCode-format sessions (fictional project paths `<HOST_ROOT>`, interleaved results, explicit canary secrets, zero real user conversations), while Track A evaluates pairing/redaction statistics on the author's real local transcript corpus without shipping any raw log content. Whitelisted workspace steps are re-executed in a reset sandbox (`re_executed`), while non-deterministic/external tools are explicitly labeled `simulated_from_log`.
- **S2 (Industrial / CAD) — CAD part generation with geometric delivery gate**: Agents write and run scripts that emit binary STL parts (plates with holes, pockets, bosses). Verification re-parses STL bytes in pure stdlib (divergence-theorem signed volume, cross-product surface area, bounding box, center of mass, undirected-edge watertightness) and optionally cross-checks against the machine's `cad-delivery-gate`. Traps include uncut holes, wrong radii (exit 0, wrong geometry), open/non-watertight meshes, and self-reported claims contradicting measured geometry.
- **S3 (Scientific / Remote Sensing) — Vegetation index computation & report reproduction**: Agents compute NDVI/NDWI and class area fractions from multi-band raster fixtures (explicitly labeled synthetic deterministic fixtures, not real satellite scenes) with band-order metadata, scale factors, and NoData masks. Independent reference recomputation grades `stats.json` and `report.md`. Traps include swapped B4/B8 bands, omitted scale factors, NoData leakage into means, and hand-copied report numbers that disagree with JSON output.

## 3. Architecture

Core package `agent_replay_kit` has **zero third-party runtime dependencies**:

- **`workspace.py`**: Content-addressed SHA-256 manifest (`relpath`, `size`, `sha256`) + directory snapshot/restore. Three safety guards:
  1. Never follows symlinks/junctions/reparse points (`os.path.islink` + Windows `FILE_ATTRIBUTE_REPARSE_POINT`); snapshots refuse reparse points outright.
  2. `reset` refuses to wipe drive roots, user home, or protected directories.
  3. Non-empty target directories must carry an `.ark_workspace.json` ownership marker (or explicit `--force-non-ark-dir`) before cleaning.
- **`recorder.py`**: `Recorder` context manager and `record --cmd` wrapper. Captures arguments, results (truncated display content + full-output `sha256` and `original_bytes`, never silently truncated), timestamps, `duration_ms`, exit codes, error types, and **per-step artifact diffs** (`created` / `modified` / `deleted` with before/after SHA-256). Writes `.ark/` scratch metadata outside workspace diffs (excluded from hashing).
- **`transcript.py`**: Dual-format parser (OpenCode flat + Claude Code nested). Pairing priority: explicit `tool_use_id`/`id` → FIFO on `(tool_name, canonical_json(tool_input))` (OpenCode repeats `tool_input` on results) → FIFO by `tool_name`. Unmatched uses become `interrupted`; unmatched results become `orphan_result`. Path rebasing rewrites host prefixes to `${WORKSPACE}`. Regex secret redaction (`sk-*`, `ghp_*`, `github_pat_*`, `AKIA*`, `Bearer *`, PEM private keys, credential assignments) is on by default and counted.
- **`replay.py`**: Resets workspace, then steps through the trajectory. `read`/`write`/`edit` execute via jailed path resolution inside workspace. Shell commands pass a strict safety filter (allowlisted executables, no network, no process killing, no recursive deletion, no package installs, no system config, no path escape outside workspace) and run with `cwd=workspace`, timeouts, and non-interactive env (`GIT_TERMINAL_PROMPT=0`, `GCM_INTERACTIVE=never`). Other tools are `simulated_from_log`. Per-step `replay.feedback_match` compares replayed outcomes with logged outcomes where deterministic.
- **`verifier.py`**: Evaluates `expect.json` checks independently and emits `ark.verdict/v1` JSON (`verification_report.json`). Exit codes: `0 = PASS`, `1 = FAIL`, `2 = UNVERIFIED` (missing/empty sidecar), `3 = CLI/usage error`. Optional schema/pairing health checks are reported in `trajectory_health` without conflating format validity with task success.
- **`exporter.py`**:
  - **SFT (`sft.jsonl`)**: Default filter `verdict == PASS` and schema/pairing safe. OpenAI `messages` format with `tool_calls` + `role="tool"`. Every assistant `tool_call` is guaranteed a matching tool response: interrupted calls receive an explicit synthetic environment-interruption tool response (`[ENV INTERRUPTED: no tool result recorded]`) with the count disclosed in `meta.repaired_interrupted_steps`; `orphan_result` records without an assistant call are dropped and counted in `meta.dropped_orphan_results`. Assistant `content` is `null` when no real text exists — **zero fabricated CoT**.
  - **DPO (`dpo.jsonl`)**: Per `task_id`, `chosen` = best PASS trajectory (fewest steps, then shortest duration); `rejected` = FAIL trajectory only (`UNVERIFIED` is never used as a negative label).
  - **Benchmark (`benchmark.jsonl`)**: Executable task descriptors (instruction, snapshot manifest hash, reset/verify spec, embedded expectation spec, reference run stats) pointing to task package directories.
  - Always writes `dataset_card.md` and `export_manifest.json` (file SHA-256s, counts, parameters, redaction totals).

## 4. Unified Schema Summary (`ark.schema/v1`)

Top-level object:
- `schema_version`: `"ark.schema/v1"`
- `trajectory_id`: string
- `task`: `{task_id, title, scenario, instruction, language, tags, snapshot_sha256}`
- `run`: `{run_id, started_at, ended_at, duration_ms, agent: {framework, model, policy}, environment: {os, python_version, machine}, source: {kind, source_file_sha256, redactions_applied, path_rebases, re_executed_steps, simulated_steps, skipped_unsafe_steps}}`
- `steps`: list of `Step`
- `outcome`: `{verdict: "PASS"|"FAIL"|"UNVERIFIED", exit_code: 0|1|2, checks_passed, checks_total, self_report_consistent, verified_at}`
- `provenance`: `{license: "CC-BY-4.0", collector: "agent-replay-kit", deidentified: true, synthetic_cot: false}`

`Step` object:
`{step_index, step_id, tool_call_id, parent_step_id, timestamp_start, timestamp_end, duration_ms, tool_name, arguments, result: {content, sha256, truncated, original_bytes}, feedback: {exit_code, ok, status: "ok"|"error"|"interrupted"|"orphan_result", error_type}, artifacts: {created: [...], modified: [...], deleted: [...]}, replay: {status, feedback_match}}`

Expectation sidecar (`expect.json`) check types: `file_exists`, `file_nonempty`, `sha256`, `json_field` (`eq`/`approx`/`gt`/`lt`/`in` with JSON-path `a.b.0`), `text_contains`, `text_regex`, `stl_geometry` (stdlib mesh measurement), `command` (independent reproduction/check script with expected exit code and stdout regex), and `self_report_match` (compares an agent-written JSON claim field against an independently measured value such as STL volume). Machine-readable JSON Schema is shipped at `schemas/ark.schema.v1.json`.

## 5. Evaluation Methodology

Numbers are produced by real runs and rendered into `docs/RESULTS.md` programmatically from JSON summaries (never hand-copied):

- **Track A (Real corpus, full scan + seeded sandbox replay subset; author-machine optional)**: Stream-scan all real `.jsonl` transcripts found locally under `~/.claude/transcripts` (count and byte volume recorded per scan timestamp in `runs/track_a_summary.json` — never hardcoded into static docs because live logs grow) to measure parsing yield, tool pairing rates (ID/fingerprint/queue), orphan rates, per-tool-name FIFO mispairings, secret redactions, path rebases, throughput, and wall time. Replay a fixed-seed subset inside isolated sandboxes and report `re_executed` share and `feedback_match` rates. Raw private logs are never redistributed; benchmark repair tasks shipped in `scenarios/` are 100% synthetic OpenCode-format fixtures with labeled canary secrets. On machines without `~/.claude/transcripts`, `reproduce.py` skips Track A cleanly and records `status: SKIPPED`.
- **Track B (Controlled reference policies, K=3 resets per task)**: For ≥12 tasks across S1/S2/S3, run correct reference policies (expected PASS), domain-typical faulty policies (expected FAIL), and a no-sidecar control (expected UNVERIFIED). Measure pass rate, negative-trap interception rate, state reproducibility rate (identical final workspace manifest SHA-256 across K resets), per-stage wall time (`reset`, `record`, `verify`, `export`), and cost (0 API calls, ¥0 API cost, measured CPU wall time).
- **Track C (Real local LLM rollouts via Ollama `qwen3.5:9b`)**: Multi-turn native tool-calling loop (`/api/chat` `tools`) inside reset workspaces. Every rollout is recorded by `ark.recorder`, graded by `ark verify`, and exported into SFT (PASS only) and DPO (same-task PASS chosen vs FAIL rejected). Report per-scenario pass rate, mean tool steps, measured `prompt_eval_count` / `eval_count` tokens, wall-clock latency, and ¥0 API cost. Results are explicitly bounded to this local 9B model and prompt setup, not extrapolated to frontier models.
- **External cross-validation & figures**: Cross-check all S2 STL artifacts with the local `cad-delivery-gate` script (agreement rate reported); run `verify_task.py` on key deliverables; run `pytest` suite (unit + integration + safety guards); generate charts (`docs/figures/`) and tables via `scripts/make_figures.py` and `scripts/run_benchmarks.py`.

## 6. Risks & Limitations

1. **Replay fidelity limits**: External/network/GUI/side-effecting tools cannot be faithfully re-executed in a local directory sandbox. We label `simulated_from_log` vs `re_executed` explicitly and never merge their fidelity rates silently. Sandboxing is process/path/command-filter level, not VM-level isolation.
2. **Unidentifiable pairing ambiguity**: Identical concurrent calls with identical arguments and no IDs in raw logs cannot be perfectly disambiguated if responses differ; we count same-fingerprint concurrency collisions and report them honestly.
3. **Redaction is best-effort, not a proof of non-leakage**: Regex catches standard key formats, not every obfuscated secret. Raw private transcripts are not redistributed in the git repository; only redacted samples and reproducible local pipelines are shipped.
4. **Geometry/field checks vs intent**: A PASS proves agreement with the supplied sidecar, not real-world engineering intent. Expectation arithmetic (e.g., hole wall area adds surface area) is the task author's responsibility, and Track B measures negative-trap interception to prove sidecars discriminate.
5. **Local LLM generalization**: Local 9B rollout pass rates and DPO pairs are specific to `qwen3.5:9b`, the prompt template, and these tasks. Preference pairs encode outcome verification, not human preference judgments.
6. **Cross-platform byte hashing**: CRLF/LF and encoding differences alter byte-level `sha256`; semantic checks (`json_field`, `text_regex`, `stl_geometry`) are preferred for cross-machine benchmarks, while exact `sha256` is used for snapshot identity.
7. **Ecosystem positioning (qualitative 🔶)**: Complementary to Docker-based benchmarks (e.g., SWE-bench) and GUI/agent benchmarks (e.g., OSWorld): `agent-replay-kit` targets researchers and engineers who already have local workspaces and JSONL session logs and need a lightweight, dependency-free way to make them resettable, verifiable, and exportable.
