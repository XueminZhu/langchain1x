# 第 26 篇：把 agent 当子图，装进一个更大的工作流

《LangChain 1.x 实战系列》第二季 · 单元四「状态、恢复与人在环」第四篇。

## 本篇讲什么

`create_agent` 返回的不是一个「调用大模型的函数」，而是一张 `CompiledStateGraph`。
既然是图，就能 `add_node` 塞进另一张更大的图，当一个节点用。
这一篇把这件事真跑一遍：前置一个分类节点、一条条件边路由、子 agent 节点、后置确定性收尾，
再看清两件容易踩坑的事——消息怎么在父子状态间流动、checkpointer 到底归谁管。

## 四组实验（来自 output.txt / trace.json）

| 实验 | 结论 | 真实证据 |
|---|---|---|
| 一 | create_agent 产物就是图 | 类型 `CompiledStateGraph`，节点 `['__start__', 'model', 'tools', '__end__']` |
| 二 | 两条分支都走过 | 订单分支 category=order、4 条消息；闲聊分支 category=general、2 条消息 |
| 三 | 子图节点占一个 super-step | 父图 5 份快照；`next=['order_agent']` 那一步消息 1→4（子图内部 3 条一次性并入） |
| 四 | 子图 saver 是摆设（关键反转） | 子图自带 `InMemorySaver` 但 storage 命名空间为空；父图 `('scope-thread-26', 2)`；子图直接 `get_state` 读到 0 条 |

## 关键反转

给子 agent 单独配一个 checkpointer，以为它的内部状态能单独存、单独读。实际跑完发现：
子图作为节点嵌入父图后，**子图自己的 saver 一次都没写**（storage 为空），
所有 checkpoint 由父图用单一 thread 统一管理。
子图直接 `get_state(thread_id)` 读到的是 0 条消息，父图跑出的 4 条它一条都看不到。
状态作用域跟着外层图走，不跟着子 agent 走。

另一处值得记：父图快照里 `next` 会停在 `('order_agent',)` 这一步，
消息数在这一步从 1 跳到 4——子图内部的多轮模型调用对父图是一个原子节点，
分类、路由、收尾这些确定性步骤才在父图层面可见。

## 源码锚点

- `langchain/agents/factory.py` — `create_agent` 返回 `CompiledStateGraph`
- `langgraph/graph/state.py` — `StateGraph.add_node` 接受子图作为节点
- `langgraph/pregel/main.py` — 子图节点作为一个 super-step 执行

## 运行

```bash
cd /Users/zhuxuemin/langchain1x
.venv/bin/python articles/article_26_subgraph/main.py
```

产物：`output.txt`（完整打印）、`trace.json`（双通道记录 + 快照链 + 作用域取证）。
