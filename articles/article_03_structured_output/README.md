# 第 03 篇：结构化输出 —— 一份 Pydantic 契约，把模型的回答锁成你要的形状

正文标题：`langchain1.x实战系列-一份 Pydantic 契约，把模型的回答锁成你要的形状`

## 本篇回答的问题

想让模型"按固定形状回答"（下游好接），靠的不是提示词求它按格式写，
而是一份 Pydantic 契约。本篇用真实运行讲清四件事：

1. **契约本身**：`OrderReply` 的字段类型 + `Field(description=...)` +
   `Literal` 枚举，`model_json_schema()` 打出来就是模型读的那份 schema；
2. **ToolStrategy**：契约被包装成一个「答题工具」，模型通过调用它交卷，
   最后一层消息是 `ToolMessage("Returning structured response: ...")`；
3. **ProviderStrategy**：契约塞进请求体的 `response_format`（provider 原生
   json_schema），最后一层是 `AIMessage`，`content` 就是裸 JSON；
4. **语义边界（本篇核心反转）**：同样是「查无此单」——

   | 契约 | status 结果 |
   |---|---|
   | `Literal[...,'unknown']` | `'unknown'`（下游 `if status=='unknown'` 能接住）|
   | 裸 `str` | `'查无此单'`（模型自由发挥，同一分支直接漏掉）|

   两份都通过 Pydantic 校验——**格式对 ≠ 语义对**；
   格式由契约锁，语义靠枚举 + description 锁。

## 底层交互（trace 双通道，真实记录）

- `trace.json` 存了两条策略的完整交互 + 对照结果；
- 关键事实：**两条策略的 trace 里，middleware 可见的 tools 始终只有
  `get_order_status`，看不到 `OrderReply`** ——契约注入发生在模型
  bind 层（`ToolStrategy` 的答题工具 / `ProviderStrategy` 的
  response_format），不在 middleware 层。这是本篇的源码级结论。
- token 对比（DeepSeek 实测）：ToolStrategy 1268 / ProviderStrategy 1202，
  两轮结构相同（1 轮查工具 + 1 轮出结构）。

## 文件

- `main.py` —— 跑通全流程：契约 schema → ToolStrategy → ProviderStrategy
  → 底层差异 → Literal/str 对照
- `output.txt` —— 上面代码的真实运行输出
- `trace.json` —— 双策略交互记录 + 语义对照存档
- 复用 `articles/_shared/common.py` 的 `make_model()` / `TraceModelCalls`

## 复现

```bash
cd /Users/zhuxuemin/langchain1x
.venv/bin/python articles/article_03_structured_output/main.py
```

模型：DeepSeek（`LANGCHAIN_MODEL`），temperature=0。两条策略在本机
OpenAI 兼容端点上都稳定为 2 轮；ProviderStrategy 依赖端点对原生
json_schema 的支持，换 provider 时行为可能不同——这正是两种策略
选型的取舍点（正文里展开）。
