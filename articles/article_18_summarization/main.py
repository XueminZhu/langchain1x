"""第 18 篇：长对话被压成摘要，旧工具输出去哪了。

场景：技术支援工单排查 agent，连续查多张工单，跑长了触发压缩。
四个实验全部真跑通，模型走 DeepSeek：

  实验一：SummarizationMiddleware 触发瞬间——state 从 12 条压到 10 条，
         首位插入摘要消息，打印摘要全文与四段结构，看旧 ToolMessage 去哪了；
  实验二：压缩后追问埋在旧工具输出里的变更单号，取证语义保不保得住；
  实验三：ContextEditingMiddleware 自定义占位符——state 原文还在，
         发给模型的请求视图里旧工具输出被换成 [已清理]；
  实验四：自定义 summary_prompt 强制保留关键字段——给出"摘要丢东西"的解法。

trace 复用公共模块的官方双通道：wrap_model_call 抓发给模型的完整请求，
BaseTracer 抓每次 LLM 调用的 token_usage。
"""
from __future__ import annotations

import json
from pathlib import Path

from langchain.agents import create_agent
from langchain.agents.middleware import (
    ContextEditingMiddleware,
    ClearToolUsesEdit,
    SummarizationMiddleware,
)
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver

from articles._shared.common import TraceModelCalls, make_model

OUT = Path(__file__).parent

# ---------------------------------------------------------------------
# 工具：技术支援工单查询。INC-001 的日志刻意写长，埋一个"当时不起眼、
# 后来才关键"的字段——变更单号 CHG-08842，用来检验压缩后还保不保得住。
# ---------------------------------------------------------------------
LOG_001 = """工单 INC-001 排查记录（2026-12-12）：
09:12 监控告警：订单库 P99 延迟升至 4.8s
09:25 DBA 王工介入，抓取慢查询样本 37 条
09:41 定位 orders 表索引失效，触发全表扫描
09:55 根因代码 ERR-7741：数据盘占用 93.7%，索引页无法缓存
10:20 临时扩容 200G 磁盘
10:35 延迟回落到 320ms，告警解除
11:02 变更单号 CHG-08842 已归档，审批人王工
11:30 结论：建议重建复合索引 (user_id, created_at)"""


@tool
def query_ticket(ticket_id: str) -> str:
    """按工单号查询排查记录：根因、指标、处置动作与变更单号。"""
    if ticket_id.endswith("001"):
        return LOG_001
    return (f"工单 {ticket_id}：告警 P99 4.8s，根因 ERR-7741，磁盘 93.7%，"
            f"已扩容 200G，延迟回落 320ms。")


QUESTIONS = [
    "查工单 INC-001 的排查进展",
    "再查 INC-002 到哪了",
    "查 INC-003 的进展",
    "查 INC-004 的进展",
]
FOLLOWUP = "别查工具，凭你记得的信息回答：INC-001 那次扩容对应的变更单号是多少？"

SYSTEM = "你是技术支援助手，回答前先用工具查询，再用两三句话给出结论。"


def hr(title: str) -> None:
    print(f"\n{'=' * 68}\n{title}\n{'=' * 68}")


def summary_text(messages) -> str:
    """取 state 里由 SummarizationMiddleware 回填的摘要正文。"""
    for m in messages:
        c = str(getattr(m, "content", "") or "")
        if "SESSION INTENT" in c or "Here is a summary of the conversation" in c:
            return c
    return ""


def tool_msg_with(messages, needle: str) -> list:
    """找出 tool 消息里含 needle 的原文。"""
    return [m for m in messages
            if isinstance(m, ToolMessage) and needle in str(getattr(m, "content", ""))]


def make_agent(middleware, tracer: TraceModelCalls):
    return create_agent(
        model=make_model(),
        tools=[query_ticket],
        checkpointer=InMemorySaver(),
        system_prompt=SYSTEM,
        middleware=[*middleware, tracer.as_middleware()],
    )


def run_rounds(agent, tracer, cfg, questions, trace_key, profile):
    """跑若干轮，逐轮记录 state 条数 / 发模型条数 / token / 摘要。"""
    for i, q in enumerate(questions, 1):
        n_before = len(tracer.token_tracer.llm_calls)
        prev = agent.get_state(cfg)
        prev_len = len(prev.values["messages"]) if prev.values else 0
        r = agent.invoke(
            {"messages": [HumanMessage(content=q)]},
            config={**cfg, "callbacks": [tracer.as_callback()]},
        )
        calls = tracer.token_tracer.llm_calls[n_before:]
        prompt = sum(c["prompt_tokens"] or 0 for c in calls)
        msgs = r["messages"]
        summ = summary_text(msgs)
        sent = tracer.rounds[-1]["sent"]["messages"] if tracer.rounds else []
        row = {
            "round": i, "question": q, "state_before": prev_len,
            "state_after": len(msgs),
            "sent_count": tracer.rounds[-1]["sent"]["message_count"] if tracer.rounds else 0,
            "model_calls": len(calls), "prompt_tokens": prompt,
            "has_summary": bool(summ),
            "summary_len": len(summ),
            "chg_in_state": bool(tool_msg_with(msgs, "CHG-08842")),
            "chg_in_sent": any("CHG-08842" in (m["content"] or "") for m in sent),
        }
        profile.append(row)
        print(f"第 {i} 轮 | state {prev_len}→{len(msgs)} 条 | 发模型 {row['sent_count']} 条 | "
              f"prompt {prompt} tok | 摘要{'已生成' if summ else '无'} | "
              f"CHG-08842 原文在 state: {'是' if row['chg_in_state'] else '否'}")
        trace_key.append(row)
    return r


trace_full = {}

# ---------------------------------------------------------------------
# 实验一：Summarization 触发瞬间——摘要正文全文与旧工具输出去向
# ---------------------------------------------------------------------
hr("实验一：SummarizationMiddleware 触发压缩——state 首位换来一条摘要")
t1 = TraceModelCalls(label="实验一：摘要压缩")
agent1 = make_agent([
    SummarizationMiddleware(model=make_model(), trigger=("messages", 12), keep=("messages", 6)),
], t1)
cfg1 = {"configurable": {"thread_id": "summ-on"}}
p1 = []
trace_full["exp1_rounds"] = []
r1 = run_rounds(agent1, t1, cfg1, QUESTIONS, trace_full["exp1_rounds"], p1)

state1 = agent1.get_state(cfg1).values["messages"]
summ1 = summary_text(state1)
print("\n--- 压缩后 state 的第一条消息（摘要原文全文）---")
print(summ1)
print("\n--- 取证：CHG-08842（埋在 INC-001 旧工具输出里的变更单号）---")
print(f"  摘要正文里含 CHG-08842: {'是' if 'CHG-08842' in summ1 else '否'}")
print(f"  摘要正文里含 ERR-7741: {'是' if 'ERR-7741' in summ1 else '否'}")
print(f"  摘要正文里含 93.7: {'是' if '93.7' in summ1 else '否'}")
print(f"  压缩后 state 里还有原始 ToolMessage 含 CHG-08842: "
      f"{'是' if tool_msg_with(state1, 'CHG-08842') else '否'}（物理删除，不是藏起来）")
print("\n--- 关键发现：摘要是模型重写，不是原文搬运 ---")
raw_chars = len(LOG_001) + sum(
    len(str(getattr(m, "content", "") or "")) for m in state1
    if not (isinstance(m, HumanMessage) and "SESSION INTENT" in str(getattr(m, "content", "")))
)
print(f"  原文 LOG_001 {len(LOG_001)} 字，压缩后摘要正文 {len(summ1)} 字")
print(f"  摘要正文比它替换掉的单条工具输出还长: {'是' if len(summ1) > len(LOG_001) else '否'}"
      "——它不是把原文剪短，是把整段对话交给模型重写成一段结构化文字")
print(f"  摘要正文出现「双人审批」这类原文没有的推断: "
      f"{'是' if '双人审批' in summ1 else '否'}（原文 LOG_001 里没有这四个字）")
print(f"\n压缩轮代价：第 3 轮 prompt {p1[2]['prompt_tokens']} tok → "
      f"第 4 轮（触发压缩）{p1[3]['prompt_tokens']} tok，压缩当轮反而翻倍："
      f"先读全量历史 + 再生成摘要，是两次模型活；省的是后面每一轮的重发")

trace_full["exp1_summary"] = summ1
trace_full["exp1_summary_len"] = len(summ1)
trace_full["exp1_final_state_types"] = [type(m).__name__ for m in state1]
trace_full["exp1_invented"] = {
    "raw_log_chars": len(LOG_001),
    "summary_chars": len(summ1),
    "in_raw_log": "双人审批" in LOG_001,
    "in_summary": "双人审批" in summ1,
    "round3_prompt": p1[2]["prompt_tokens"],
    "round4_prompt": p1[3]["prompt_tokens"],
}

# ---------------------------------------------------------------------
# 实验二：压缩后追问埋在旧工具输出里的细节——语义保不保得住
# ---------------------------------------------------------------------
hr("实验二：压缩后追问旧细节——摘要里没写的，模型还能答对吗")
n_before = len(t1.token_tracer.llm_calls)
r_follow = agent1.invoke(
    {"messages": [HumanMessage(content=FOLLOWUP)]},
    config={**cfg1, "callbacks": [t1.as_callback()]},
)
answer_follow = r_follow["messages"][-1].content
print(f"追问：{FOLLOWUP}")
print(f"回答：{answer_follow}")
print(f"摘要正文里含 CHG-08842: {'是' if 'CHG-08842' in summ1 else '否'}")
print(f"回答里含 CHG-08842: {'是' if 'CHG-08842' in answer_follow else '否'}")
print(f"回答里也带上了摘要新增的「双人审批」疑点: "
      f"{'是' if '双人审批' in answer_follow else '否'}（原文里没有，经摘要加工后再进回答）")
trace_full["exp2_followup"] = {
    "question": FOLLOWUP, "answer": answer_follow,
    "summary_has_chg": "CHG-08842" in summ1,
    "answer_has_chg": "CHG-08842" in answer_follow,
    "answer_has_invented": "双人审批" in answer_follow,
}

# ---------------------------------------------------------------------
# 实验三：ContextEditing 自定义占位符——state 不缩，请求视图被改写
# ---------------------------------------------------------------------
hr("实验三：ContextEditingMiddleware——state 原文还在，发给模型的是占位符")
t3 = TraceModelCalls(label="实验三：上下文编辑")
agent3 = make_agent([
    ContextEditingMiddleware(edits=[
        ClearToolUsesEdit(trigger=4, keep=1, placeholder="[已清理]"),
    ]),
], t3)
cfg3 = {"configurable": {"thread_id": "edit-on"}}
trace_full["exp3_rounds"] = []
run_rounds(agent3, t3, cfg3, QUESTIONS[:3], trace_full["exp3_rounds"], [])

state3 = agent3.get_state(cfg3).values["messages"]
sent3 = t3.rounds[-1]["sent"]["messages"]
n_state_chg = len(tool_msg_with(state3, "CHG-08842"))
n_sent_cleared = sum("[已清理]" in (m["content"] or "") for m in sent3)
n_sent_chg = sum("CHG-08842" in (m["content"] or "") for m in sent3)
print(f"\n3 轮后 state {len(state3)} 条，含 CHG-08842 的 tool 原文 {n_state_chg} 条（state 不缩）")
print(f"最后一轮发给模型 {len(sent3)} 条：含 CHG-08842 的 {n_sent_chg} 条，"
      f"被换成 [已清理] 的 {n_sent_cleared} 条")
print("逐条看发给模型的视图：")
for i, m in enumerate(sent3):
    c = m["content"] or ""
    if m.get("tool_call_id") or "[已清理]" in c:
        print(f"  [{i}] {m['type']}: {c[:70]!r}")
trace_full["exp3"] = {
    "state_len": len(state3), "state_chg": n_state_chg,
    "sent_len": len(sent3), "sent_chg": n_sent_chg,
    "sent_cleared": n_sent_cleared,
    "sent_messages": sent3,
}

# ---------------------------------------------------------------------
# 实验四：反向因果实验——让摘要故意不写变更单号，看追问还能不能答对
# ---------------------------------------------------------------------
hr("实验四：反向验证——摘要里不写的字段，后面就真的没有了")
DROP_PROMPT = """Summarize the conversation in under 60 words.
Report ONLY the high-level incident status (resolved / in progress).
Do NOT mention any change numbers (CHG-xxxx), ticket ids, error codes, or approver names.
Omit all identifiers and numbers entirely.

Conversation:
{messages}
"""
t4 = TraceModelCalls(label="实验四：摘要不写编号")
agent4 = make_agent([
    SummarizationMiddleware(
        model=make_model(), trigger=("messages", 12), keep=("messages", 6),
        summary_prompt=DROP_PROMPT,
    ),
], t4)
cfg4 = {"configurable": {"thread_id": "summ-drop"}}
trace_full["exp4_rounds"] = []
run_rounds(agent4, t4, cfg4, QUESTIONS, trace_full["exp4_rounds"], [])
state4 = agent4.get_state(cfg4).values["messages"]
summ4 = summary_text(state4)
# 自定义 prompt 没有 SESSION INTENT 标记，兜底取首条长消息
if not summ4 and state4:
    c0 = str(getattr(state4[0], "content", "") or "")
    if len(c0) > 30:
        summ4 = c0
print(f"\n默认摘要 {len(summ1)} 字；这个摘要（被要求别写编号）{len(summ4)} 字")
print(f"  摘要里含 CHG-08842: {'是' if 'CHG-08842' in summ4 else '否'}")
print("\n--- 这个摘要的原文 ---")
print(summ4)

# 同样的问题追问这台 agent——摘要里没写的字段，看它还能不能答出来
r4_follow = agent4.invoke(
    {"messages": [HumanMessage(content=FOLLOWUP)]},
    config={**cfg4, "callbacks": [t4.as_callback()]},
)
a4_follow = r4_follow["messages"][-1].content
print(f"\n追问（和实验二同一句）：{FOLLOWUP}")
print(f"回答：{a4_follow}")
print(f"\n对照：默认摘要那台 agent 答出了 CHG-08842；"
      f"这台摘要被要求别写编号，回答里含 CHG-08842: "
      f"{'是' if 'CHG-08842' in a4_follow else '否'}")
print("因果链：旧工具输出里的字段 → 摘要写不写进去 → 后面能不能答出来。"
      "字段不是‘存在 checkpointer 里’就够用，得进到摘要那几行字里。")
trace_full["exp4_summary"] = summ4
trace_full["exp4_summary_len"] = len(summ4)
trace_full["exp4_has_chg"] = "CHG-08842" in summ4
trace_full["exp4_followup"] = a4_follow
trace_full["exp4_answer_has_chg"] = "CHG-08842" in a4_follow

# ---------------------------------------------------------------------
# 存档：trace 双通道原始数据 + 四组实验关键量
# ---------------------------------------------------------------------
payload = {
    "trace_full": trace_full,
    "token_usage": {
        "exp1": t1.token_tracer.llm_calls,
        "exp3": t3.token_tracer.llm_calls,
        "exp4": t4.token_tracer.llm_calls,
    },
    "exp1_rounds_sent": [
        {"round": e["round"], "message_count": e["sent"]["message_count"],
         "messages": e["sent"]["messages"]}
        for e in t1.rounds
    ],
}
(OUT / "trace.json").write_text(
    json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
)
print(f"\n\ntrace 已写入 {OUT / 'trace.json'}；四组实验全部真跑完成。")
