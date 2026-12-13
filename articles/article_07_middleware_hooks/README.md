# 第 07 篇 · Middleware 开篇：六个钩子，一次会话的真实时序

单元二（Middleware 精华）第 1 篇，概念篇。

## 本篇回答的问题

- `AgentMiddleware` 基类有哪 6 个钩子？一次"带工具调用的会话"里，它们按什么顺序触发？
- 挂多个中间件时，`before/after` 类和 `wrap` 类的顺序规则有什么不同？
- 中间件改 `system_prompt`，发给大模型的最终消息真的变了吗？（trace 双通道取证）

## 怎么跑

```bash
cd /Users/zhuxuemin/langchain1x
.venv/bin/python -m articles.article_07_middleware_hooks.main
```

需要项目根目录 `.env` 里有 `DEEPSEEK_API_KEY` 与 `LANGCHAIN_MODEL`。

## 文件

- `main.py`：三个实验，真跑通
  1. 审计中间件（6 钩子全打点 + 毫秒级时间戳）跑一次天气查询会话；
  2. 两个中间件挂 `middleware=[A, B]`，验证顺序规则：
     `before` 类按列表序、`after` 类**反列表序**、`wrap` 类洋葱（先进后出）；
  3. `ComplianceMiddleware` 用 `request.override(system_message=...)` 注入合规要求
     （直接赋值 `request.system_prompt` 已弃用，运行时打 DeprecationWarning），trace 验证
     system_prompt 真实变化；
  4. httpx 直打端点（第 04 篇范式）：注入后的 system_prompt 就是请求体
     messages[0]（role=system）的 content，finish_reason=tool_calls、
     arguments 是 JSON 字符串，与 04/05 篇的线上格式范式对齐。
- `output.txt`：真实运行输出（约 180 行）。
- `trace.json`：钩子时序 3 组（single/A/B）+ 每轮发给大模型的最终消息 + token 用量。

## 关键结论（全部来自真实输出）

1. 单中间件时序（12 行日志）：`before_agent → before_model → wrap_model_call(进出) → after_model
   → wrap_tool_call(进出) → before_model → wrap_model_call(进出) → after_model → after_agent`。
2. 双中间件 `[A, B]`：`before_agent/before_model` 是 A→B；`after_model/after_agent`
   是 B→A（反列表序）；`wrap_model_call/wrap_tool_call` 是 A 进→B 进→B 出→A 出（洋葱）。
3. 中间件注入的 system_prompt 出现在发给模型的每一轮最终请求里（trace 两轮可见），
   线上格式对应 messages[0] role=system 的 content（httpx 直打取证）。

## 下一页（08）预告

`wrap_model_call` 不只能记录，还能改请求：08 篇用它做动态 system_prompt 与请求裁剪。
