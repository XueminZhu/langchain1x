# 第 14 篇：agent 运行时像 JVM——上下文要回收、异常要兜底、跑久要稳

单元二 · Middleware 精华（07–16）· 概念篇 8/10

## 场景

物流客服 agent 连续处理 6 笔订单查询（同 thread 长跑），每单查订单信息 + 完整物流轨迹
（轨迹文本刻意写长，模拟真实返回体量）。模型走 DeepSeek（`articles/_shared/common.py`）。

## 四个实验

| 实验 | 内容 | 关键结果 |
|---|---|---|
| 一 | 不装 GC 的长跑基线 | prompt 1167→5573 tok 线性涨，state 29 条，第 1 单原始轨迹全程滞留 |
| 二 | SummarizationMiddleware 两组参数对照 | 激进组(12/6) GC 4 次、state 收敛 10 条、23305 tok；常规组(18/10) GC 3 次、12 条、22284 tok |
| 二附 | ContextEditingMiddleware 对照 | state 12 条轨迹全文还在；请求里 2 条旧工具结果被替换成 `[cleared]` 占位符 |
| 三 | 故障注入 | 工具瞬时错 0.5→1.0s 指数退避后成功；模型抖动 +0.89s 兜住；死循环被 `run limit (6/6)` 拦截 |
| 四 | 全装长跑（GC+容错+闸门+观测） | 注入抖动被 ToolRetry 兜住、GC 触发 2 次、state 收敛 14 条（基线 29 条）、任务零中断 |

## 核心发现（全部来自真实输出）

1. **messages 是 append-only 的堆内存**：没有 GC 机制时，6 轮就从 5 条涨到 29 条，
   每轮 prompt 线性上涨——agent 不会自己清理任何东西。
2. **SummarizationMiddleware 是物理回收**：走 `before_model` 钩子，触发时用
   `RemoveMessage(id=REMOVE_ALL_MESSAGES)` 清空全部消息，回填「摘要 + 保留段」
   （summarization.py:509-517），AI/Tool 配对不会被拆散。GC 后每轮立刻回落。
3. **ContextEditingMiddleware 只是清引用**：走 `wrap_model_call`，deepcopy 消息列表
   后把旧工具输出换成占位符（context_editing.py:250-272），state 堆内存不变。
   对应 JVM 里「清引用」vs「回收对象」的区别。
4. **GC 不是免费的（本篇最大反转）**：6 轮短会话里两个 GC 组的账单（23305/22284 tok）
   都比无 GC 基线（20486 tok）贵——每轮 GC 都要花一次「读全量历史 + 写摘要」的模型调用。
   省下的是每轮线性重发的历史，成本是摘要调用的固定开销，**对话够长才回本**。
   GC 买的是 state 收敛（29→10/12 条）和长跑资格，不是眼前的账单。
5. **GC 参数要像 JVM 一样调**：激进参数（trigger=12/keep=6）让 GC 从第 3 轮起每轮触发
   （4 次 vs 常规组 3 次），摘要调用把省的又花回去——GC 风暴。
6. **异常兜底分层**：工具瞬时错在工具层被 ToolRetry 指数退避兜住（+0.50s/+1.00s 时间戳）；
   模型瞬态抖动在模型层被 ModelRetry 兜住；失控死循环靠 ModelCallLimit 在第 6 次调用前
   拦截，终态是注入的 AIMessage `Model call limits exceeded: run limit (6/6)`。

## 运行

```bash
uv run python -m articles.article_14_runtime_gc.main
```

产出 `output.txt`（真实输出）与 `trace.json` / `trace_full_rounds.json`
（官方 trace 双通道：TraceModelCalls 抓每轮最终请求 + BaseTracer 抓 token 用量）。

## 源码锚点

- `summarization.py:479-517` before_model：阈值判定 + RemoveMessage 物理回收
- `summarization.py` 摘要生成自带 3 次重试 + ContextOverflow 砍中段重试（GC 自我保护）
- `context_editing.py:58-130` ClearToolUsesEdit：keep 保留最近 N 个工具结果
- `context_editing.py:250-272` wrap_model_call：deepcopy + 占位符视图改写
- `tool_retry.py:133` / `model_retry.py:116`：max_retries/backoff_factor/jitter
