# 第 18 篇：长对话被压成摘要，旧工具输出去哪了（单元三第二篇）

## 本篇定位

第 17 篇掀开了"agent 没有记忆，每轮全量重发"的地基，也暴露了矛盾：
全量重发越聊越贵，粗暴裁视图又丢语义。这一篇讲第一种正规解法——
**摘要压缩（SummarizationMiddleware）**，以及它的孪生兄弟
**上下文编辑（ContextEditingMiddleware）**。

核心结论：**摘要不是把旧消息剪短，是把整段对话交给模型重写成一段文字。**
旧工具输出去哪了，取决于摘要模型写没写进去——写进去了后面就答得出，
没写进去就真的没了。这不是"存进 checkpointer 就够用"的问题。

跟第 14/15 篇的 GC 不重复：那两篇把中间件当 JVM 回收器，讲机制分类、
GC 风暴、回本点与容错装配；这一篇回答的是标题那句话——压缩那一瞬间
**摘要正文里到底写了什么、旧工具输出的字段去哪了、语义保不保得住**。

## 场景

技术支援工单排查 agent：连续查 INC-001 ~ INC-004 四张工单。
INC-001 的排查日志刻意写长（267 字），中间埋一个"当时不起眼、后来才关键"
的字段——变更单号 `CHG-08842`。压缩后再追问这个单号，看它保不保得住。

## 实验设计（全部真跑）

- **实验一（压缩瞬间）**：`SummarizationMiddleware(trigger=("messages",12),
  keep=("messages",6))` 连跑四轮。第 4 轮 state 12→10 条，首位插入一条
  `HumanMessage`，正文是 `Here is a summary...` + SESSION INTENT/SUMMARY/
  ARTIFACTS/NEXT STEPS 四段结构。打印摘要全文，量 token。
- **实验二（语义保不保得住）**：压缩后追问埋在旧工具输出里的变更单号，
  看摘要写了→答得出。
- **实验三（ContextEditing）**：`ClearToolUsesEdit(trigger=4, keep=1,
  placeholder="[已清理]")` 自定义占位符。对照 state 原文还在、发给模型的
  视图里旧 ToolMessage 被换成占位符——这是与 Summarization 完全不同的
  "消失"方式（物理删除 vs 视图改写）。
- **实验四（因果铁证）**：反向实验。自定义 `summary_prompt` 明确要求
  "不要写任何编号"，摘要只剩 "Resolved."（57 字）。同一句追问，这次
  答不出——因果链闭合：摘要写不写，决定后面记不记得。

## 关键发现（output.txt 真实运行数据）

- 第 4 轮压缩：state 12→10 条，首位换成摘要消息；原始 ToolMessage 里
  的 CHG-08842 **被物理删除**（state 里不再有），但出现在摘要正文里；
- **摘要比它替换的工具输出还长**：原文 LOG_001 267 字，默认摘要 858 字
  （四段结构）——它不是剪短，是重写；
- **压缩当轮反而翻倍**：第 3 轮 prompt 1846 tok → 第 4 轮 3391 tok，
  先读全量历史 + 再生成摘要是两次模型活，省的是后面每轮的重发；
- 摘要里写了 CHG-08842 → 实验二追问**答对**；摘要被要求别写编号（57 字
  "Resolved."）→ 实验四同一句追问**答不出**，模型诚实说"给出任何单号都是编的"；
- ContextEditing：3 轮后 state 12 条、含 CHG-08842 的 tool 原文 1 条仍在；
  发给模型 11 条里有 2 条被换成 `[已清理]`，第 3 轮的原文照发（keep=1）。

## 运行

```bash
cd /Users/zhuxuemin/langchain1x
.venv/bin/python -m articles.article_18_summarization.main
```

需要根目录 `.env` 配好 `DEEPSEEK_API_KEY` 与 `LANGCHAIN_MODEL`。
产物：`output.txt`（真实输出）、`trace.json`（交互记录 + 四实验结构化数据）。

## 交互记录口径

复用第一季第 22 篇的官方 trace 双通道（`articles/_shared/common.py`）：
- `wrap_model_call` 抓每轮真正发出的 messages / system_prompt / 消息数；
- `BaseTracer` 抓每次调用的 token_usage。
口径＝组装后交给模型的最终消息，不另造打印器。trace 里 `exp1_rounds_sent`
记下压缩前后每轮真正发给模型的消息列表，`trace_full.exp3.sent_messages`
记下被占位符改写后的请求视图——都是拦截点抓的，不是重放的。
