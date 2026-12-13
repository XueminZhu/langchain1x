# 第 15 篇：给长跑的 agent 装上垃圾回收和稳压阀（单元二实战篇）

## 本篇定位

上一篇（14）把 agent 运行时当 JVM 拆：内存模型、垃圾回收、异常兜底三件事。
这一篇动手组装：四层装配法 + GC 回本点对账 + 三类故障演练，
交付一个可以直接抄进项目的装配清单。

## 实验设计

场景：物流客服 agent 一个班次 12 轮对话，前后轮互相引用（真实长会话形态）。

- **实验一（装配线）**：四层装配法组装一台 agent——
  ①闸门（ModelCallLimit）→ ②容错（ToolRetry/ModelRetry/ModelFallback）→
  ③GC（SummarizationMiddleware）→ ④观测（TraceModelCalls，最内层）。
  逐层打点打印 before_agent/before_model/wrap_model_call/wrap_tool_call/after_model
  的真实介入顺序，验证 wrap 洋葱结构。
- **实验二（GC 回本点）**：同一组 12 轮会话，无 GC 与 GC（trigger=26/keep=8）
  两组逐轮对账。GC 判定用 state 首条消息 id 是否被替换（摘要消息新 id），
  不是靠消息数猜。
- **实验三（故障演练）**：一台全装 agent 跑 12 轮，注入三类故障：
  1. 第 4 轮：工具瞬时错（ConnectionError）→ ToolRetry 0.5s 退避兜住；
  2. 第 7 轮起：主模型持续趴窝（DyingModel.dead=True）→ ModelRetry 重试
     → ModelFallback 切备用，之后一直备用在岗；
  3. 备用首次接管时抖一次（JitterBackup）→ ModelRetry 保护整条链再兜一次。

## 关键发现（output.txt 真实运行数据）

- 装配顺序：wrap_model_call 外层先入后出（闸门→容错→GC→观测），
  观测层放最内层才能看到层层改写后真正发给模型的最终请求；
- GC 回本点：12 轮对账，无 GC 49897 tok vs GC 组 45184 tok，省 4713 tok（9.4%）。
  GC 在第 7/11 轮各触发一次，触发轮多付一次摘要调用（当轮最贵，累计差冲到 +646），
  之后每轮重发历史从 26 条压到 12 条上下，第 8 轮起累计成本持续反超，
  差距逐轮扩大（-442 → -4713），每轮平均省 749 tok——对照上一篇 6 轮短会话 GC 反而更贵的结论；
- 故障演练：13 次失败尝试全部被对应层消化，任务零中断。
  第 4 轮工具瞬时错被 ToolRetry 0.5s 退避兜住（第二次模型尝试前的 +0.52s 间隙即退避）；
  第 7 轮主模型趴窝，ModelRetry 保护整条链出现主备交替（主×2 + 备用抖动×1 后成功），
  8–12 轮备用持续在岗；state 收敛在 16 条（无 GC 版 49 条）。

## 运行

```bash
uv run python -m articles.article_15_runtime_assembly.main
```

需要 `.env` 里的 `DEEPSEEK_API_KEY` / `LANGCHAIN_MODEL`。

## 文件

- `main.py`：全部实验
- `output.txt`：真实输出
- `trace.json`：官方 trace 双通道口径的存档（exp2 对账 + exp3 演练画像）
- `trace_full_rounds.json`：全装 agent 12 轮的完整交互记录
