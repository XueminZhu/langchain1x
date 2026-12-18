# 单元十合并篇（61–64）：SQL agent 与数据分析

在本机 sqlite（内存库）+ DeepSeek 上真跑五组实验，不依赖额外 key，不伪造生成器数字。

## 运行
```
cd /Users/zhuxuemin/langchain1x
uv run python -m articles.article_s2_unit10_sql_agent.main
```
输出重定向到 `output.txt`；双通道 trace 写入 `trace.json`。

## 数据
内存 sqlite 三张表：`orders`（12 行，2025-11 / 2026-10 / 2026-11 三个地区）、
`orders_archive`（3 行，列名是 `area` 不是 `region`）、`customers`（9 行）。
每次运行重建，结果可复现（模型生成本身有随机性，正文数字以当次 `output.txt` 为准）。

## 五组实验
1. 自然语言转 SQL：`create_agent` + `run_sql`（只读），模型写 SQL 字符串、我们执行；最终回答华东 28700 元
2. schema 通道：全量注入 `system_prompt` 329 字符 vs 按需取 55 字符 + `list_tables` 工具；两者都写对 SQL
3. 危险操作确认闸：`HumanInTheLoopMiddleware` 对 `execute_change` 的 approve / edit / reject 三种决策；
   approve 执行原 SQL 影响 1 行，edit 执行人改后的 SQL 影响 0 行，reject 零执行
4. 错误回喂：`ToolErrorMiddleware` 把 `no such column: sale_amount` 变成 error ToolMessage 回给模型，
   它自己改用 `amount` 再查，最终 51100.0
5. 数据分析：`run_python` 受限执行器跑模型写的 Python，把 9 行查询结果算成
   `{"month": [...], "total": [33100, 28100, 69500], "mom": [null, null, 147.33]}` 并落成 `analysis_result.json`

## 取证口径
- `wrap_model_call`（`TraceModelCalls.as_middleware()`）抓组装后交给模型的最终消息、工具列表、system_prompt 与返回的 tool_calls
- `BaseTracer`（`as_callback()`）抓每次 LLM 调用的 token_usage，落 `trace.json`
- 正文只引用 `output.txt` / `trace.json` 里能查到的数字

## 环境说明
- `run_python` 是**进程内受限执行器**（屏蔽 `__import__`/`open`/`eval`/`exec`/`compile`），
  不是真正沙箱；仅用于本机演示「agent 写脚本加工数据」，生产应换成隔离沙箱。
- 正文中涉及危险 SQL 的示例统一用 `DELETE`，不写会触发微信 WAF 的整句删表语句。
