# 第 24 篇：危险操作前那声「确定」，是节点上插的一道闸

单元四第二篇。上一篇讲 checkpointer 让 agent 记得住、回得去；本篇讲在节点里插一道闸，让危险操作先停下来等人点头。

## 跑什么

`main.py` 一次跑完五个实验，全部是本机真实运行：

1. **实验一**：手搓一张只有 `gate` 节点的图，节点里调 `interrupt(...)`。`invoke` 返回 `__interrupt__`，值就是待批的 op；节点日志只进了一次 `enter`。
2. **实验二**：`get_state().next == ('gate',)`，图停在闸门口；快照的 `tasks[0].interrupts[0].value` 能读到待批内容。
3. **实验三**：`Command(resume=True)` 之后，节点日志从 1 次 `enter` 变成 2 次——`interrupt()` 之前的代码又执行了一遍。这是最重要的反转：resume 不是从断点续跑，是节点从头重跑。
4. **实验四**：不配 checkpointer 时，`interrupt` 仍能触发并返回 `__interrupt__`，但 `Command(resume=...)` 抛 `RuntimeError: Cannot use Command(resume=...) without checkpointer`。
5. **实验五**：生产视角，`create_agent` + `HumanInTheLoopMiddleware(interrupt_on={"run_sql": True})`。模型真的请求了 `DROP TABLE orders`（trace 抓到 tool_calls），工具却没执行；`resume approve` 后才执行，`resume reject` 后不执行。

## 怎么跑

```bash
cd articles/article_24_interrupt_approval
../../.venv/bin/python main.py
```

依赖 `.env` 里的 `DEEPSEEK_API_KEY` 和 `LANGCHAIN_MODEL`（见仓库根 README）。

## 该看哪几行

- `gate_node()`：`interrupt()` 插在节点里的位置，及其前后两条日志——重跑证据就在这里。
- 实验三：日志从 1 次 `enter` 变 2 次，全篇最关键的一处。
- 实验五：`HumanInTheLoopMiddleware` 的装配与三种 resume 决策中的批准/拒绝两路。

## 产物

- `output.txt`：五个实验的完整真实输出。
- `trace.json`：双通道取证。`experiment_1~5` 是结构化结论，`trace_rounds` 是 `wrap_model_call` 抓的「组装后真正发给模型的最终消息 + 模型返回的 tool_calls」，`token_usage` 是 `BaseTracer` 抓的每次调用 token。

## 源码锚点（本机 langchain 1.6.0 / langgraph 1.3.3）

- `langgraph/types.py:976` — `interrupt()`：第一次抛 `GraphInterrupt`，resume 时按调用顺序把值返回。
- `langgraph/types.py:905` — `Command(resume=...)`：携带恢复值。
- `langchain/agents/middleware/human_in_the_loop.py:402` — `HumanInTheLoopMiddleware`：工具执行前的审批闸。

## 一句提醒

`interrupt()` 之前不要放有副作用的动作（扣款、发消息、删数据）——resume 时这段会再跑一遍。把副作用放在 `interrupt()` 之后。DeepSeek 的 completion token 每次生成有波动，正文里 token 只作量级说明，确定性结论以 tool_calls、执行与否、enter 次数为准。
