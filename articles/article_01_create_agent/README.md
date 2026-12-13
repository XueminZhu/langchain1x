# 第 01 篇 · create_agent 到底创建了什么

对应文章：《create_agent 到底创建了什么》

## 这篇跑什么
用 `create_agent` + `@tool` 跑通"问一句 → 调工具 → 答结果"，
并把 `create_agent` 返回的对象拆开看：它是一张 `CompiledStateGraph`，
节点只有 `__start__` / `model` / `tools` / `__end__`。

## 怎么跑
在项目根目录：
```
.venv/bin/python articles/article_01_create_agent/main.py
```

## 看什么
- `main.py`：可运行代码（含每一步注释）
- `output.txt`：真实运行输出——图结构、最终消息序列、两轮大模型交互、token 用量
- `trace.json`：底层与大模型交互的结构化记录（每轮 messages / tools / 返回 + token）

## 底层交互怎么记的（复用官方 trace 机制，对应第一季第 22 篇）
- `wrap_model_call` 中间件（第 22 篇通道 A 的同一拦截点）：抓每轮发给模型的
  结构化 messages / tools / system_prompt / tool_choice，和模型返回（含 tool_calls）。
- `BaseTracer` callback（官方 trace 通道）：抓每次 LLM 调用的 token 用量
  （prompt / completion / total）。
两条都是 LangChain 自带拦截点，不是手写打印。注意 trace_policy 是"裁剪记录"（少记），
而这里是"完整记录"（全记）给读者看，方向相反，所以不用 trace_policy。

## 关键结论（来自真实输出）
- `create_agent` 返回的不是"一个模型 + 一个循环"，是一张图；
- 一次工具调用 = 两轮请求大模型：
  - 第 1 轮：只发 1 条 HumanMessage + 工具 schema → 模型返回 `tool_calls`；
  - 第 2 轮：发 Human + AI(带 tool_calls) + ToolMessage → 模型返回最终答案。
- 这就是 Claude Code "思考—执行—再思考"的底层：一张图，不是黑盒循环。
