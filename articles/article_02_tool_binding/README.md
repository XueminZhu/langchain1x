# 第 02 篇 · 工具是怎么绑上去的

对应文章：《langchain1.x实战系列-手撕Agent，create_agent和工具调用深入跟踪》

## 这篇跑什么
第 01 篇看清了"一次工具调用 = 两轮模型请求"。这一篇回答：
一个普通 Python 函数，凭什么大模型知道它叫什么、干什么、要什么参数，
以及本地又是怎么在大模型说"调某个函数"时准确找到并执行的。

## 怎么跑
```
cd /Users/zhuxuemin/langchain1x
.venv/bin/python articles/article_02_tool_binding/main.py
```

## 四件事（全部真跑）
1. `@tool` 把带 docstring + 类型注解的函数变成什么 —— 打印 name / description / args / 完整 OpenAI function schema
2. schema 怎么进请求体的 tools 字段 —— `wrap_model_call` trace 抓真实请求（用 `record_full_schema=True` 记完整 parameters）
3. ToolNode 怎么按 name 找到并执行函数 —— 最小图现场跑一次 + 源码两行佐证
   - `__init__`: `self._tools_by_name[tool_.name] = tool_`（按名建索引）
   - `_run_one`: `tool = self.tools_by_name.get(call["name"])`（按 call 的名字取）
4. 工具多了怎么办 —— `LLMToolSelectorMiddleware(max_tools=1)` 先筛一轮：3 个工具收窄到 1 个

## 产物
- `main.py`：可运行代码（每步带注释）
- `output.txt`：真实运行输出
- `trace.json`：第 02 篇 core 交互——tools 字段、两轮请求/返回、token

## 关键结论（来自真实输出）
- 工具的 schema 来自三处：**函数名 → name、docstring → description、类型注解 → parameters**；
  `convert_to_openai_function` 把它转成模型看得懂的 function 定义。
- 这份定义原样进请求体的 `tools` 字段；模型只读它，不执行函数。
- 模型返回 `tool_calls` 里的 `name` 是字符串；ToolNode 用它在一个 `name→函数` 的字典里查表执行。
- 工具多了会让请求体变大、模型选错；选择器先筛候选，代价是多几次 LLM 调用
  （本次：主模型 2 轮 + 选择器 2 次 = 4 次 LLM 调用）。

## 公共模块
`../_shared/common.py` 的 `TraceModelCalls` 本期新增 `record_full_schema` 开关：
默认 False（第 01 篇 trace 形态不变），True 时用官方 `convert_to_openai_function`
记录完整 function schema，给本篇看"参数怎么进请求体"。
