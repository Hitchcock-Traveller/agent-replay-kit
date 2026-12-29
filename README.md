# agent-replay-kit (`ark`)

> **把真实工作空间转化为可重置、可独立判分、可诚实导出的 Agent 长程推理任务。**
> Turn real agent workspaces and session logs into resettable, verifiable, verdict-aware training & benchmark data.

- **赛事**：魔搭 AI 公开赛 2027（AI Hackathon Tour 2027）· 课题 **8.1 构建 Agent 长程推理数据的开源工具**
- **Python**：≥ 3.10 · **核心运行时依赖**：**0**（纯 Python 标准库；`pytest` 仅用于测试，`matplotlib` 仅用于画图）
- **许可证**：代码 MIT（见 `LICENSE`） · 导出示例数据 CC BY 4.0
- **互链地址**：
  - GitHub：`https://github.com/Hitchcock-Traveller/agent-replay-kit`
  - 魔搭仓库：`https://modelscope.cn/models/HitchcockYYT/agent-replay-kit`
  - 魔搭创空间（在线 Demo）：`https://modelscope.cn/studios/HitchcockYYT/agent-replay-kit`

---

## 为什么做这件事（问题与主张）

从本机真实 Agent 运行环境出发，我们看到长程 Agent 数据生产的四个硬伤：

1. **日志里的工具调用和返回对不上**：OpenCode 导出的真实 JSONL 是扁平的 `user` / `tool_use` / `tool_result` 流，**没有 `tool_call_id`**。实测最近 50 个会话有 2,102 次 `tool_use`、2,066 次 `tool_result`，紧邻配对仅 1,823 对，存在并行交错、非紧邻返回与中断孤儿调用，且 `tool_output` 有 `{}` 空结果。直接拿去训练 SFT 会因 tool message 配对不全崩溃。
2. **工作区不可重置**：真实科研/工程目录一直在变，第二次运行和第一次的初始状态不同，谈不上复现与公平比较。
3. **把「命令 exit 0」当成「任务做对」**：工具报告成功、退出码为 0，但孔没切出来、波段算反了、报告数字抄错了。只看退出码会把静默失败（silent failure）洗成正样本。
4. **未验证轨迹被悄悄混入训练集、伪造思维链补全 assistant 文本**：`ark` 坚持三件事——无独立期望值 sidecar 一律 `UNVERIFIED`；`UNVERIFIED` 不进默认 SFT 也**不进 DPO rejected**（未验证 ≠ 做错）；assistant 无真实文本时 `content=null`，**绝不编造 CoT**。

---

## 安装（零运行时依赖）

```bash
git clone https://github.com/Hitchcock-Traveller/agent-replay-kit.git
cd agent-replay-kit
python -m pip install -e .
# 开发/测试依赖（可选）：
python -m pip install -e ".[dev]"
```

不安装也能用：在仓库根目录直接运行 `python -m agent_replay_kit --help` 或 `python -m agent_replay_kit ...`。

---

## 30 秒上手 Demo（真实跑通三态判分与导出）

```bash
python examples/quickstart/demo.py
```

该脚本会在临时目录中把同一个任务跑三次（正确策略 / 漏掉 `valid` 过滤的错误策略 / 无 sidecar 对照），真实调用 `reset → record → verify → export`，打印 `PASS (0)` / `FAIL (1)` / `UNVERIFIED (2)` 与导出记录数。

也可以直接手敲 4 条核心 CLI（以自带任务包为例）：

```bash
# 1) reset：把任务初始快照恢复到工作区
python -m agent_replay_kit reset \
  --task examples/quickstart/task \
  --workspace /tmp/ark_qs_ws

# 2) record：在工作区执行命令并记录统一 schema 轨迹（产物哈希 diff、耗时、返回、退出码）
python -m agent_replay_kit record \
  --task examples/quickstart/task \
  --workspace /tmp/ark_qs_ws \
  --out runs/quickstart/correct \
  --no-reset \
  --agent-policy demo_correct \
  -- python examples/quickstart/solve_good.py

# 3) verify：对照期望值 sidecar 独立判分（PASS=0, FAIL=1, UNVERIFIED=2）
python -m agent_replay_kit verify \
  --task examples/quickstart/task \
  --workspace /tmp/ark_qs_ws \
  --trajectory runs/quickstart/correct/trajectory.json \
  --out runs/quickstart/correct/verification_report.json

# 4) export：导出 SFT / DPO / Benchmark（JSONL + dataset_card.md + manifest sha256）
python -m agent_replay_kit export \
  --input runs/quickstart \
  --out runs/quickstart_export \
  --format all \
  --tasks-root examples/quickstart
```

（Windows 下 `/tmp/...` 也可直接换成 `runs/_work/qs_ws` 等本地目录。）

---

## CLI 一览

| 命令 | 作用 | 退出码 |
|---|---|---|
| `ark reset --task T --workspace W` | 从 `snapshot/` 恢复初始工作区；拒绝清理未授权目录，永不跟随 junction/symlink | 0（错误 3） |
| `ark record --task T --workspace W --out R -- <cmd...>` | 执行命令并记录统一 schema（参数、返回、耗时、退出码、逐步产物 sha256 diff、密钥脱敏、路径重定位） | 记录成功即 0（内层命令退出码见摘要 `command_exit_code`） |
| `ark record --from-transcript F.jsonl --out R` | 导入 OpenCode 扁平或 Claude Code 嵌套会话日志，指纹/队列配对、路径重定位、密钥脱敏 | 0（错误 3） |
| `ark replay --trajectory T.json --task T --workspace W --out R` | 先 reset 再沙箱回放：安全白名单命令重执行（`re_executed`），其余显式标 `simulated_from_log` / `skipped_unsafe` | 0（错误 3） |
| `ark verify --task T --workspace W [--trajectory R/trajectory.json]` | 按 `expect.json` 独立判分（文件、哈希、JSON 字段、正则、STL 几何重测、复现脚本、自报一致性） | **0=PASS · 1=FAIL · 2=UNVERIFIED** · 3=用法/IO 错误 |
| `ark export --input DIR... --out OUT --format all` | 导出 `sft.jsonl` / `dpo.jsonl` / `benchmark.jsonl` + `dataset_card.md` + `export_manifest.json` | 0（错误 3） |
| `ark snapshot --workspace DIR --out TASK_DIR` | 把已有工作目录打包成可重置任务快照（遇 junction/symlink 拒绝） | 0（错误 3） |
| `ark ingest-scan --dir DIR --out R.json` | 流式统计真实会话语料的配对/孤儿/脱敏/重定位/吞吐指标（不落原始对话文本） | 0（错误 3） |

安装后也可直接使用命令名 `ark` 或 `agent-replay-kit`。

---

## 三态判分与 Verdict-Aware 导出契约

| Verdict | 退出码 | 含义 | 默认进 SFT | 默认当 DPO rejected |
|---|---|---|---|---|
| `PASS` | 0 | 有非空独立 `expect.json` sidecar，且所有检查通过 | ✅ 是 | 否（作为 `chosen`） |
| `FAIL` | 1 | 检查未通过 / 产物缺失 / 自报与实测矛盾 | ❌ 否 | ✅ 是（确认做错） |
| `UNVERIFIED` | 2 | 未提供 sidecar 或 checks 为空 | ❌ 否（除非显式 `--include-unverified`） | ❌ 否（未验证 ≠ 做错） |

SFT 格式：OpenAI 对话 `messages`（`system` + `user` + 交替的 `assistant.tool_calls` / `role: "tool"`），导出前用 `validate_sft_messages` 做机械配对校验。中断步骤补一条显式环境中断 tool 响应（`[ENV INTERRUPTED: no tool result recorded]`）并在 `meta.repaired_interrupted_steps` 披露计数；无对应调用的孤儿返回不映射为非法 tool 消息，丢弃并在 `meta.dropped_orphan_results` 披露。

---

## 统一 Schema（`ark.schema/v1`）

- 机器可读 JSON Schema：[`schemas/ark.schema.v1.json`](schemas/ark.schema.v1.json)
- 详细字段、Sidecar 检查类型、架构与双语设计：[`docs/DESIGN.md`](docs/DESIGN.md)

---

## 三个真实场景

| 场景 | 工作空间与任务 | 独立判分依据 | 典型陷阱 |
|---|---|---|---|
| **S1（主场景）OpenCode 会话轨迹格式修复** | 确定性合成的 OpenCode 格式会话 `raw_session.jsonl`（虚构项目路径 `<HOST_ROOT>`、故意交错的并行结果、孤儿调用、显式注入的合成测试 canary；**不含任何真实用户对话**） | 精确行数、孤儿 `interrupted` 位置、工具名序列、无密钥/宿主路径残留（独立 checker 脚本） | 丢弃孤儿凑数、只脱敏顶层字段漏掉嵌套字符串、忘记路径重定位 |
| **S2 CAD 构件几何交付闸门** | 生成带通孔/偏心孔矩形板或实心块 `part.stl` + `claim.json` | 纯标准库从 STL 字节重测体积/表面积/水密性 + `claim.json` 自报一致性 | 没切孔却自报切孔体积（exit 0 静默失败）、孔径参数错、删面导致非水密 |
| **S3 遥感植被指数与报告复现** | 确定性多波段 `.f32` + `metadata.json`（shuffled 波段顺序、scale/offset、NoData） | 独立参考实现重算 `stats.json` 统计量 + `check_report.py` 核对 `report.md` 数字一致 | B4/B8 波段颠倒、NoData `-9999` 混入均值、JSON 算对但报告抄错数 |

> S3 波段数据为确定性生成的合成夹具（synthetic fixture），明确标注、不冒充真实卫星影像；S1 的测试密钥为显式标注的合成 canary，不是真实密钥。

---

## 实测结果（自动生成，零手抄）

完整分场景表格、逐任务明细与交叉验证见 [`docs/RESULTS.md`](docs/RESULTS.md)（由 `scripts/make_figures.py` 从 `runs/*.json` 生成）。

<!-- RESULTS_TABLE_START -->
> 本表由 `tools/update_readme_results.py` 从 `runs/` 实测 JSON 自动生成，禁止手改数字。完整明细见 `docs/RESULTS.md`。


### Track B · 受控参考策略基准（K 次重复重置）

| 场景 | 正确策略 PASS 率 | 错误策略拦截率(FAIL) | 无 sidecar UNVERIFIED 率 | K 次状态复现率 | 平均单轮耗时(ms) | API 成本 |
|---|---|---|---|---|---|---|
| `s1_transcript_repair` | 100.0% (12/12) | 100.0% | 100.0% | 100.0% | 434.4 | ¥0 |
| `s2_cad_delivery` | 100.0% (12/12) | 100.0% | 100.0% | 100.0% | 416.7 | ¥0 |
| `s3_rs_vegetation` | 100.0% (12/12) | 100.0% | 100.0% | 100.0% | 484.1 | ¥0 |
| **合计/整体** | 100.0% (36/36) | 100.0% | 100.0% | 100.0% | 445.1 | ¥0 |

### Track A · 真实历史语料全量扫描与沙箱回放

- 扫描文件 **13060** 个，共 **2,042,574,400** 字节、**813,807** 行；`tool_use` **387,357** 次，配对成功 **378,219** 次，未配对孤儿 `tool_use` **9,138** 次，孤儿 `tool_result` **1** 次。
- 密钥脱敏命中 **37,720** 处，宿主路径重定位 **1,316,405** 处；扫描耗时 **379.83 s**（吞吐 **5.4 MB/s**）。
- 指纹配对 **361,637** 对，队列兜底 **16,582** 对；**按工具名朴素 FIFO 的误配率 16.7%**（63,154 次会配错）。
- 沙箱回放抽样 **40** 条会话（无初始工作区文件的纯日志重放）：重执行步骤 **335**、显式模拟回放 **429**、安全过滤跳过 **597**；重执行步骤环境反馈一致率 **41.2%**（仅统计可评估的重执行步骤，模拟回放不计入分子分母）。

### 数据集导出（Verdict-Aware Export）

LLM 训练导出（`results/dataset/`，仅含 `source_group=llm_rollout` 真实模型 rollout）：`sft.jsonl` **0** 条（仅 PASS） · `dpo.jsonl` **0** 对（chosen=PASS，rejected=FAIL） · `benchmark.jsonl` **12** 个任务。详见 `results/dataset/dataset_card.md`。

另有独立的参考策略自测夹具目录 `results/reference_fixtures/`（SFT 12 条、DPO 12 对，按 `(task_id, policy)` 去重）：其命令是调用参考脚本，仅供测试本工具 reset/verify/export 链路，**不作为通用模型训练正样本**。

### 外部几何判分交叉核对（对比本机 `cad-delivery-gate`）

抽查 STL 产物 **28** 个：与 `cad-delivery-gate` 二进制 PASS/FAIL 一致率 **100.0%**，最大体积相对偏差 **0.0000%**，最大面积相对偏差 **0.0000%**。

<!-- RESULTS_TABLE_END -->

![判分分布](docs/figures/fig1_verdict_distribution.png)
![数据导出流水线](docs/figures/fig2_data_export_pipeline.png)
![耗时与回放分布](docs/figures/fig3_timing_and_replay.png)

---

## 一键复现

**零 API 成本核心复现（pytest + 场景构建 + Track A 真实语料扫描/沙箱回放 + Track B 受控策略 K=3 重置复现 + 外部 `cad-delivery-gate` 交叉核对 + 导出与图表）：**

```bash
# Linux / macOS / Windows Git Bash
bash scripts/reproduce.sh

# Windows PowerShell（无需 bash）
python scripts/reproduce.py
```

可选参数：
- `--quick`：快速冒烟（Track A 只扫前 3,000 个文件、Track B 只跑 1 次重复）。
- `--with-llm`：额外运行 Track C 本地 Ollama（默认 `qwen3.5:9b`）真实在线 Agent rollout（零 API 费用，耗时取决于本地 GPU）。
- 单独跑本地 LLM 实验：`python scripts/run_track_c.py --model qwen3.5:9b`。

注：**开源仓库不分发任何私有原始会话日志**。仓库自带的 S1 任务夹具是 100% 确定性合成的 OpenCode 格式数据（零真实用户对话，任何机器可离线重建）。Track A 的真实语料扫描是可选的本机实验：如果运行机器没有 `~/.claude/transcripts`（私有真实日志目录），`reproduce.py` 会**自动跳过 Track A** 并在 `runs/reproduce_summary.json` 标记 `SKIPPED`（也可以用 `--skip-track-a` 显式跳过），其余 pytest、场景构建、Track B、导出与图表照常完整运行。同理，外部 `cad-delivery-gate` 交叉核对是可选增强：本机没装该工具时自动输出 `SKIPPED_GATE_UNAVAILABLE`（退出码 0），不影响核心复现。

SFT/DPO 导出严格分目录，绝不混淆训练数据与脚本夹具：
- `results/dataset/`：**仅包含真实 LLM rollout**（`source_group=llm_rollout`）的训练数据（`sft.jsonl` 仅 PASS，`dpo.jsonl` 为同任务 PASS/FAIL 对）+ `benchmark.jsonl`（12 个任务定义，`expect` 字段含答案、不可直接喂给被测 Agent）+ 数据卡。没有足够 LLM rollout 时对应文件为空并如实报 0，绝不拿脚本记录凑数。
- `results/reference_fixtures/`：参考策略自测夹具（`sft.jsonl` 按 `(task_id, policy)` 去重），其工具调用命令是运行参考脚本，仅供回归测试本工具的 reset/verify/export 链路，**不是通用模型训练正样本**。

---

## 项目结构与安全设计

- `agent_replay_kit/`：核心包（`schema` `workspace` `transcript` `recorder` `replay` `verify` `stl_utils` `exporter` `cli`）
- `schemas/ark.schema.v1.json`：JSON Schema
- `scenarios/`：S1/S2/S3 任务包生成脚本与任务定义（`solutions/`、`checks/`、`expect.json` 均在 `snapshot/` **之外**，被测 Agent 在工作区内看不到标准答案）
- `tests/`：`pytest` 测试套件
- `scripts/`：场景构建、Track A/B/C 实验、外部交叉核对、图表与一键复现
- `docs/`：`DESIGN.md`（中英设计）、`RESULTS.md`（实测）、`SUBMISSION.md`（交稿文案）、`figures/`
- `deploy/`：魔搭创空间（ModelScope Studio）Gradio Demo 源码与打包脚本

安全红线：
- **防误删**：`reset`、带重置的 `record` 与 `replay` 默认都拒绝清理根目录、用户主目录、`.agents` 保护区以及未带 `.ark_workspace.json` 标记的非空目录（必须显式传 `--force-non-ark-dir` 才放行）；重置前还校验 `snapshot/` 实测哈希与 `snapshot.manifest.json` 中 `snapshot_sha256` 是否一致（防篡改/漂移）。删除遍历基于 `os.scandir(follow_symlinks=False)` 显式 DFS：遇到任何 junction/symlink/reparse 项先剪枝、只删除链接项自身，绝不进入链接目标（含 Windows 无 `islink` 标记的 NTFS junction，有真实 `_winapi.CreateJunction` 回归测试）。
- **回放沙箱**：历史 `bash` 命令必须过可执行文件白名单 + 危险模式黑名单（禁联网、禁杀进程、禁包安装、禁重定向/管道越界、禁 `..` 逃逸）；沙箱为进程级过滤而非 VM 强隔离（`python script.py` 脚本本身可读宿主机文件——不要把白名单当成 OS 沙箱），外部工具一律标 `simulated_from_log` 分开统计。Track C 在线实验的 `run_python` 子进程已剥离 `*KEY*|*TOKEN*|*SECRET*|*PASSWORD*` 环境变量并启用软策略拦截参考答案路径，但同样不是 OS 级隔离，反作弊以 `tools/audit_anti_cheat.py` 静态审计配合人工抽查为准。
- **隐私**：默认开启密钥正则脱敏（覆盖 `sk-*`、`ghp_*`、`hf_*`、JWT、`AIza*`、`Bearer`、以及 `ZHIPU_API_KEY=` / `HF_TOKEN=` / `AWS_SECRET_ACCESS_KEY=` 等下划线前缀环境变量赋值，幂等且计数）与路径重定位（显式前缀 → `${WORKSPACE}`，其余用户主目录 → `<HOME>`）。正则脱敏对代码注释中的示例（如 `password = 'value'`）可能过报，我们优先多遮不漏，并在数据卡如实披露。

---

## 已知局限（摘要）

- 进程级沙箱不能替代 Docker/VM 隔离执行任意不可信代码；非确定性外部反馈不能真实重放，只能标 `simulated_from_log`。
- 无 ID 且同指纹并发的极端并行调用，配对归属存在原始日志本身缺失信息带来的理论歧义；我们在扫描中报告非紧邻与孤儿统计，不隐瞒配对假设。
- 正则脱敏是强防线而非数学上的零泄漏保证；公开分发前建议抽检。
- Track C 的本地 9B 模型通过率只反映特定本地模型与提示词在该任务集上的表现，不外推为前沿模型排名。
- 更多讨论见 [`docs/DESIGN.md`](docs/DESIGN.md) 第 6 节。

---

## License

- 代码：MIT（`LICENSE`）
- 使用本工具导出的数据集与示例轨迹：CC BY 4.0（用户自有语料的权利归原权利人所有；公开发布前请确认你对输入工作区与日志拥有合法授权）。
