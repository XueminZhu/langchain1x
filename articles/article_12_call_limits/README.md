# 第 12 篇：三层调用上限——ModelCallLimit / ToolCallLimit / recursion_limit

`langchain1.x实战系列` 单元二 Middleware 精华（07–14）第 6 篇。

## 运行

```bash
cd langchain1x
uv run python -m articles.article_12_call_limits.main
```

## 实验清单

| 实验 | 内容 | 关键结论 |
|---|---|---|
| 1 | ModelCallLimitMiddleware(run_limit=2, end)，真模型串行任务 | 第 3 次模型调用前被拦，终态是一条**注入的** AIMessage（response_metadata 空、无 token 用量，证明不是模型说的）；两个工具在被拦前已真实执行 |
| 1b | exit_behavior="error" + 死循环假模型 | 抛 ModelCallLimitExceededError: run limit (2/2) |
| 2 | thread_limit=3 + InMemorySaver | thread_model_call_count 写进 checkpoint 跨 invoke 累计：第一次 invoke 正好踩满 3 次，第二次 invoke 0 次模型调用直接被拦 |
| 3 | ToolCallLimitMiddleware(run_limit=2, continue) | continue 拦得住工具拦不住循环：模型被调用 5 次、工具只真执行 2 次，其余轮注入 error ToolMessage 空转，最后 recursion_limit=12 强杀（GraphRecursionError） |
| 4 | ToolCallLimitMiddleware(run_limit=3, end) + 并行批次 | 第 3 轮模型并行发 2 个 tool_call：A 达上限、B 超限 → **单批连坐**，A 拿 "Execution stopped before this tool call could run..."，B 拿 "Tool call limit exceeded..."，注入 AIMessage "Tool call limit reached: run limit exceeded (4/3 calls)" |
| 5 | 裸 agent + config={"recursion_limit": 6} | 计数单位是 super-step 不是对话轮：6 步 = 模型节点 3 步 + 工具节点 3 步 = 恰好 3 次模型调用后抛 GraphRecursionError；create_agent 默认 9999（factory.py:1902） |

## 文件

- `main.py`：五个实验，真模型走 DeepSeek（`articles/_shared/common.make_model`）
- `output.txt`：真实运行输出
- `trace.json`：对照对话的完整交互记录 + token 用量（TraceModelCalls 双通道）
