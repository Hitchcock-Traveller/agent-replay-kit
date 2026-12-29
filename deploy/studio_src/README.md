---
title: Agent Replay Kit
emoji: 🛰️
colorFrom: blue
colorTo: green
sdk: gradio
app_file: app.py
pinned: false
license: mit
---

# agent-replay-kit · 可重置、可验证、可导出的 Agent 长程推理数据工具

魔搭 AI 公开赛 2027（AI Hackathon Tour 2027）· 课题 8.1「构建 Agent 长程推理数据的开源工具」参赛作品演示。

- **GitHub 开源仓库**：https://github.com/Hitchcock-Traveller/agent-replay-kit
- **魔搭代码/数据仓库**：https://modelscope.cn/models/HitchcockYYT/agent-replay-kit

## 这个创空间做什么

每次点击「运行闭环」，服务端都在独立临时目录中真实执行四步闭环：

1. **`reset`**：从任务包 `snapshot/` 把真实工作区恢复到初始快照（SHA-256 清单校验，拒绝跟随 junction/symlink）。
2. **`record`**：执行参考策略（正确策略 / 典型错误策略），按统一 `ark.schema/v1` 记录工具调用参数、环境返回、耗时 `duration_ms`、退出码与每步产物哈希 diff。
3. **`verify`**：对照独立期望值 sidecar（`expect.json`）重测产物——不读脚本自报数字，给出三态判分与退出码：
   - `PASS` → exit `0`（有非空 sidecar 且全部通过）
   - `FAIL` → exit `1`（产物或数值与独立期望不符）
   - `UNVERIFIED` → exit `2`（未提供 sidecar；未验证 ≠ 通过）
4. **`export`**：演示 verdict-aware 导出闸门——`PASS` 才进默认 SFT，`FAIL` 才进 DPO `rejected`，`UNVERIFIED` 两边都不进。

## 三个场景

- **S1 OpenCode 会话轨迹格式修复**：确定性合成的 OpenCode 格式事件流（虚构 `<HOST_ROOT>` 路径、交错并行结果、2 个缺失返回的孤儿调用、显式注入的合成测试 canary；不含任何真实用户对话），要求输出配对修复后的规范化轨迹。
- **S2 CAD 构件交付闸门**：纯 Python 标准库生成二值 STL，独立重测散度体积、表面积、水密性，并核对 `claim.json` 自报体积（专治「exit 0 但切割未生效」的静默失败）。
- **S3 遥感植被指数工作流**：多光谱波段夹具（明确标注 synthetic fixture）上的 NDVI / NDWI 计算与报告生成，防波段颠倒、NoData 混入均值、报告抄错数。

## 复现与数据

完整代码、测试（`pytest`）、一键复现脚本（`scripts/reproduce.sh` / `scripts/reproduce.py`）、离线本地 LLM（Ollama）实验脚本与全部设计文档见 GitHub 与魔搭仓库。
