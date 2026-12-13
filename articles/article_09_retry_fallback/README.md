# 第二季第 09 篇：工具报错和模型超时，重试降级是怎么自动兜住的

## 真实运行

```bash
cd langchain1x
.venv/bin/python -m articles.article_09_retry_fallback.main
```

依赖：`DEEPSEEK_API_KEY`、`LANGCHAIN_MODEL`（本系列统一走 DeepSeek 端点）。

## 文件

- `main.py`：四个实验 + 线上取证，全部真实运行：
  1. 工具报错裸奔：`ValueError` 直接终止会话（默认行为，用户看到的是异常栈）；
     挂 `ToolErrorMiddleware(on_error=...)` 后错误变成 `ToolMessage(status="error")`
     回传，模型自己改口"请核对工单号"。on_error 返回 None 的异常不吞、继续上抛；
  2. `ToolRetryMiddleware(max_retries=3, initial_delay=0.3, backoff_factor=2.0, jitter=False)`：
     前两次必失败的工具，真实时间戳：t+2.58 失败 → 0.3s → t+2.89 失败 → 0.6s
     → t+3.49 成功，指数退避间隔可复现；
  3. `ModelRetryMiddleware`：FlakyModel 子类前 2 次 `_generate` 抛 ConnectionError，
     真实时序 0.3s/0.6s 退避后成功，会话 2.00s 收尾；
  4. `ModelFallbackMiddleware(backup)`：DeadModel 永远抛错，主模型被调 2 次后
     备用模型自动接管，业务代码一行不改；
  5. 线上取证：`ToolMessage(status="error")` 序列化进 OpenAI 请求体后 keys 只有
     [role, tool_call_id, content]——status 是 LangChain 内部字段，线上错误和
     正常 tool message 长得一样，模型靠 content 文字判断。另发现：deepseek-flash
     思考模式多轮请求必须回传 reasoning_content，手搓请求体漏了报 400
     （SDK 自动带上）——第 04 篇范式的延伸。
- `output.txt`：真实运行输出。
- `trace.json`：各实验尝试次数、退避间隔、四个 agent 的 token 用量。

## 关键结论

1. 默认行为不兜底：工具异常炸会话、模型异常也炸会话；
2. ToolError 是"报错回传、模型自纠"，ToolRetry 是"原地重试"，适用场景不同；
3. ModelRetry 原地重试（模型可能只是抖动），ModelFallback 换模型（模型可能彻底挂）；
4. 韧性是基础设施层的 middleware，不是模型智能——"聪明行为"全部来自兜底配置。
