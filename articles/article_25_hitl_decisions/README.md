# 第 25 篇：审批 / 编辑 / 拒绝三种决策，怎么在 agent 里落地

《LangChain 1.x 实战系列》第二季 · 单元四「状态、恢复与人在环」第三篇。

## 本篇讲什么

第 24 篇把「危险操作前插一道闸」拆开看了 `interrupt/resume`。这一篇往前走一步：
闸拦下来之后，人到底有哪几种决策、每种决策在底层干了什么。答案是三种（外加一个 `respond`），
而且它们不是三句提示词，是一套「暂停 → 决策 → 恢复」的协议。

用同一个「客服退款」工具 `refund_order`，配一个 `HumanInTheLoopMiddleware(interrupt_on={"refund_order": True})`，
跑四组实验，每组都用官方双通道 trace 抓到底层交互：

| 实验 | 决策 | 真实结果 |
|---|---|---|
| 一 | `approve` | 模型请求 `amount=999`，恢复后工具按 `999` 执行，ToolMessage `status=success` |
| 二 | `edit` | 模型原始调用仍是 `999`，审核人改成 `100`，工具真实执行 `100`；模型自己发现矛盾 |
| 三 | `reject` | 工具执行日志为空（一次都没跑），人工塞一条 `status=error` 的 ToolMessage 回喂拒绝理由 |
| 四 | `allowed_decisions` | 只给 `approve/reject` 的工具传 `edit`，抛 `ValueError` |

## 真跑数字（来自 output.txt / trace.json）

- approve：拦下的 `action_requests` = `[{name: refund_order, args: {order_id: A100, amount: 999}}]`；恢复后 `EXECUTED = [{order_id: A100, amount: 999}]`
- edit：AI 消息里模型 `tool_calls` 的 `amount=999`，但 `EXECUTED = [{order_id: B200, amount: 100}]`，ToolMessage 开头是 `Note: a human reviewer replaced this tool call before it ran...`
- reject：`EXECUTED = []`，ToolMessage `status='error'`，content = `User rejected the tool call for refund_order with reason: 金额过大，需主管复核`
- allowed_decisions：`review_configs = [{action_name: refund_order, allowed_decisions: [approve, reject]}]`，传 edit → `ValueError: Decision type 'edit' is not allowed`
- 7 轮 LLM 调用，合计 prompt 2819 / completion 830 / total 3649 token

## 关键反转

`edit` 决策不会改写 AI 消息里的 `tool_calls`——模型那边记录的还是它自己发出的 999。
替换发生在 `wrap_tool_call` 执行工具那一刻：中间件用审核人的 `edited_action` 覆盖参数，
并在 ToolMessage 前面加一段 notice 告诉模型「你写的调用不是真正执行的那个」。
所以第 4 轮模型看到 999 的请求配 100 的结果，会自己说出「实际退款与要求的 999 元不一致，还差 899 元」。
这不是模型幻觉，是 notice 把两个数字同时摆到了它面前。

## 源码锚点

本机 langchain 1.6.0 / langgraph 1.3.3：

- `langchain/agents/middleware/human_in_the_loop.py:402` — `HumanInTheLoopMiddleware`
- `:644` — `after_model` 里 `interrupt(hitl_request)` 暂停
- `:663` — `decisions` 按位置匹配 `action_requests`
- `:620` — `_process_decision`：approve / edit / reject 分流
- `:1016` — `wrap_tool_call` 在工具执行时替换 `edited_action`
- `:268` — `_answer_message`：reject 造 `status=error` 的 ToolMessage

## 运行

```bash
cd /Users/zhuxuemin/langchain1x
.venv/bin/python articles/article_25_hitl_decisions/main.py
```

产物：`output.txt`（完整打印）、`trace.json`（双通道记录 + 决策取证）。
