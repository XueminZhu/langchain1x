# 第 23 篇 · 重开还记得、回到上一步，靠的都是同一套状态快照

单元四「状态、恢复与人在环」第 1 篇。

## 运行

```bash
cd /Users/zhuxuemin/langchain1x/articles/article_23_checkpoint_time_travel
../../.venv/bin/python main.py 2>&1 | tee output.txt
```

依赖本仓库 `.env` 的 DeepSeek 配置与 `articles/_shared/common.py`。

## 本篇证明什么

1. **跨调用恢复**：同一 `thread_id` 连跑 4 轮，`AgentState.messages` 从 4 条涨到 10 条；`step` 每轮 +3（input → loop → 下一次输入）。
2. **重建实例仍记得**：新造一个 agent，只共享同一个 `InMemorySaver`，`get_state` 直接读到 step=12、10 条消息；续问后涨到 step=15、12 条。
3. **time travel 是快照链**：`get_state_history` 返回 17 个 `StateSnapshot`，每个带 `checkpoint_id`、`parent_config`、`metadata.source`、`values.messages`；底层 `InMemorySaver.storage['ticket-thread']['']` 里就是 17 个 id。
4. **回到旧节点是分叉，不是撤销**：从第 2 轮 checkpoint `1f1f72b4-3063…` 分叉，新分支首轮只发模型 7 条消息、prompt 518 tok；原第 4 轮 checkpoint `1f1f72b4-3ba2…` 仍可原样读回。最新上下文续问则发 11 条、prompt 625 tok。

## 取证方式

- `wrap_model_call`：记录组装后真正发给模型的 messages / system prompt / tools。
- `BaseTracer`：记录每次 LLM 调用的 `prompt_tokens` / `completion_tokens`。
- 两者都由 `articles/_shared/common.py` 提供，数据落在 `trace.json`。

## 源码锚点

- `langchain/agents/factory.py:1025`：`create_agent` 把 checkpointer 交给 `graph.compile`。
- `langgraph/checkpoint/memory/__init__.py:430`：`InMemorySaver.put` 写快照。
- `langgraph/checkpoint/memory/__init__.py:459`：按 `(thread_id, checkpoint_ns, checkpoint_id)` 存入字典。
- `langgraph/pregel/main.py:1530`：`get_state_history` 枚举快照。
- `langgraph/pregel/main.py:1564`：底层调用 `checkpointer.list()`。

## 生产提醒

`InMemorySaver` 只活在当前进程；本篇的“新实例重启”是同一进程里重建 agent 对象。真正跨进程/跨机器恢复要换持久化 saver（如 SQLite / Postgres），接口不变。
