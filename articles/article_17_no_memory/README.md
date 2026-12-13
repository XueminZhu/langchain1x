# 第 17 篇：agent 其实没有记忆，每轮都在重发完整对话（单元三开篇）

## 本篇定位

单元二讲完了 middleware。单元三进「上下文工程与记忆」，第一篇先把地基掀开：
大家天天说「agent 记得上下文」，它到底凭什么记得？

结论：**它没有任何记忆**。所谓记忆 = checkpointer 把每轮消息 append 进
`AgentState.messages`，下一轮把整段历史重新打包发给模型。模型自己无状态，
每次看到的都是一份「从第一条到当前」的完整副本。

这跟第 14/15 篇的 GC 不重复：GC 讲长到爆了怎么回收；这一篇讲「为什么会涨」——
涨的根源就是全量重发，先把这个机制裸奔出来。

## 场景

记账助手：一笔笔报收入和支出，最后问结余。system_prompt 固定不变，
唯一在变的是越攒越长的对话历史——这正是要量化的对象。

## 实验设计

- **实验一（append-only 增长）**：带 `InMemorySaver` 连跑 8 轮同一 thread，
  打印 `AgentState.messages` 如何从 2 条涨到 16 条；用 trace 双通道量出每轮
  真正发给模型的消息数（1→15）与 prompt token，看近线性上涨。
- **实验二（thread 隔离）**：同一 agent、同一 checkpointer，只换 thread_id，
  历史归零——证明「记忆」挂在 thread 上，不在模型脑子里。同一句「那我这个月
  结余是多少」，老 thread 答对、新 thread 答「没有记录」。
- **实验三（手动裁剪对照）**：在 `wrap_model_call` 里把发给模型的视图裁到
  首条 + 最近 4 条，`AgentState.messages` 仍是全量 16 条。token 立刻降下来，
  但结余题算错——模型甚至反过来「更正」说用户没报过支出。引出下一篇摘要压缩。

## 关键发现（output.txt 真实运行数据）

- state 条数严格 2/4/6/…/16，发给模型的条数严格 1/3/5/…/15——
  `state 条数 = 发给模型的条数 + 1`（最后一条是本轮刚生成的回答，还没轮到再发）；
- 8 轮 prompt 合计 1328 tok，第 1 轮 93 → 第 8 轮 240 tok（2.6×），
  线性上涨来自每轮把整段历史重新发一遍；
- 第 8 轮真正的请求体里 15 条消息，把前 7 轮账目一字不差全部重发（trace.json 取证）；
- 换 thread_id 后同一句话，老 thread 答「结余 8707」、新 thread 答「结余 0」——
  记忆是 thread 上的一份消息列表，不是模型的脑内状态；
- 裁剪版 8 轮 prompt 1032 tok，比全量 1328 省 296 tok（22%），但最后结余题
  算成 12500（把支出全丢了），还幻觉式地「更正」用户没报过支出。

## 运行

```bash
cd /Users/zhuxuemin/langchain1x
uv run python -m articles.article_17_no_memory.main
```

需要根目录 `.env` 配好 `DEEPSEEK_API_KEY` 与 `LANGCHAIN_MODEL`。
产物：`output.txt`（真实输出）、`trace.json`（交互记录 + 三实验结构化数据）。

## 交互记录口径

复用第一季第 22 篇的官方 trace 双通道（`articles/_shared/common.py`）：
- `wrap_model_call` 抓每轮真正发出的 messages / system_prompt / 消息数；
- `BaseTracer` 抓每次调用的 token_usage。
口径＝组装后交给模型的最终消息，不另造打印器。
