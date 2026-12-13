# 第 19 篇：A 项目存的记忆 B 项目读不到，秘密在 namespace（单元三第三篇）

## 本篇定位

单元三路线：短期记忆（17，全量重发）→ 摘要压缩（18，单 thread 内腾空间）
→ **长期记忆（19，本篇）** → Skills（20）→ 缓存（21）→ 综合（22）。

第 17 篇讲过 checkpointer 把记忆锁在 thread 里，换 thread 就断片。
这一篇解决"跨 thread、跨会话还要记得"的问题：**InMemoryStore**。
核心结论：**不串项目靠的是 namespace 设计，不是模型自动分得清。**
namespace 是 `("memory", project, scope)` 三段元组，Store 在 key 空间上
物理分开——A 项目写的事实，B 项目的 namespace 里根本查不到。

## 场景

跨项目开发助手：分别记住 pay-service（TypeScript / pnpm / vitest）和
data-platform（Python 3.12 / uv / ruff）两个项目的技术栈偏好。

## 实验设计（全部真跑）

- **实验一（checkpointer thread 级）**：不带 Store、不带记忆工具，
  同一句"pay-service 用什么语言和包管理器"——chat-A 记得、chat-B 断片。
- **实验二（Store 跨 thread）**：`create_agent(store=InMemoryStore())`，
  工具里用 `runtime.store`（官方 ToolRuntime 注入）按 namespace 读写。
  write-thread 写入、brand-new-thread 读回——两个无关 thread 照样读到。
- **实验三（namespace 隔离）**：pay-service 的 prefs 写了 3 条后，
  读 data-platform 的 prefs 返回"没有任何记忆"；`list_namespaces()`
  只有 `('memory','pay-service','prefs')` 一条，data 的 namespace 是 0 条。
- **实验四（三段式前缀搜索）**：`search(('memory',))` 跨全部项目搜出 5 条，
  `search(('memory','pay-service'))` 只看 pay 的 4 条（prefs 3 + decisions 1），
  `search(('memory','pay-service','prefs'))` 精确命中 3 条。

## 关键发现（output.txt 真实运行数据）

- checkpointer 与 Store 的根本差别：前者记忆挂在 thread_id 上（换 thread 断片），
  后者存在独立 Store 里（write-thread 写、brand-new-thread 读，照样读到）；
- 模型在一轮里连调 3 次 `remember`（trace 里工具名 `remember×3`），
  把一句话拆成 3 条事实存进同一个 namespace——Store 是 append 多条，不是覆盖一条；
- data-platform 的 namespace 0 条、读回"没有任何记忆"，而 pay 的 3 条完好——
  项目隔离是 namespace 三元组的物理隔离，不是模型自己判断；
- 三段式 `("memory", 项目, 作用域)`：一段前缀搜全部项目（5 条）、
  两段搜某项目所有作用域（4 条）、三段精确命中（3 条）。

## 运行

```bash
cd /Users/zhuxuemin/langchain1x
.venv/bin/python -m articles.article_19_namespace_memory.main
```

需要根目录 `.env` 配好 `DEEPSEEK_API_KEY` 与 `LANGCHAIN_MODEL`。
产物：`output.txt`（真实输出）、`trace.json`（交互记录 + 四实验结构化数据）。

## 交互记录口径

复用第一季第 22 篇的官方 trace 双通道（`articles/_shared/common.py`）：
- `wrap_model_call` 抓每轮真正发出的 messages / 消息数 / 模型发起的 tool_calls；
- `BaseTracer` 抓每次调用的 token_usage（exp1 302 / exp2 2234 / exp3 974 tok）。
口径＝组装后交给模型的最终消息，不另造打印器。Store 的 namespace 与条目
直接从 `runtime.store` 读原文打印，不经过模型转述。
