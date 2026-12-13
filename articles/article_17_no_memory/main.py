"""
第二季第 17 篇：agent 其实没有记忆，每轮都在重发完整对话（单元三开篇）
======================================================================
单元二讲完了 middleware。单元三进「上下文工程与记忆」，第一篇先把地基掀开：
大家天天说「agent 记得上下文」，它到底凭什么记得？

结论先给：它没有任何记忆。所谓记忆 = checkpointer 把每轮消息 append 进
AgentState.messages，然后下一轮把整段历史重新打包发给模型。模型自己是
无状态的，它每次看到的都是一份「从第一条到当前」的完整副本。

这跟 GC（第 14/15 篇）不重复：GC 讲的是长到爆了怎么回收；这一篇讲的是
「为什么会涨」——涨的根源就是全量重发，先把这个机制裸奔出来。

三条实验线（记账助手，贴近真实生活：一笔笔报账，最后问结余）：
  实验一  append-only 增长：连续 invoke 同一 thread，打印 AgentState.messages
          如何从 2 条涨到 16 条；同时用 trace 双通道量出每轮真正发给模型的
          消息数与 prompt token，看近线性上涨。
  实验二  thread 隔离：换一个 thread_id，历史归零——证明「记忆」挂在 thread
          上，不是模型脑子里；同一个 agent 换个 id 就失忆。
  实验三  手动裁剪对比：在 wrap_model_call 里把发给模型的视图裁到「首条 +
          最近 N 条」，state 仍是全量。对比 token 立刻降下来，引出下一篇的
          摘要压缩（裁掉的信息怎么办）。

交互记录全部走 _shared/common.py 的官方 trace 双通道：
  - wrap_model_call 拿每轮真正发出的 messages / system_prompt；
  - BaseTracer 拿每次调用的 token_usage。
"""
from __future__ import annotations

import json
from pathlib import Path

from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware, ModelRequest, wrap_model_call
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from articles._shared.common import TraceModelCalls, make_model

HERE = Path(__file__).resolve().parent


def hr(title: str):
    print("\n" + "=" * 66)
    print(title)
    print("=" * 66)


# 记账助手：一笔笔报账，最后问结余。system_prompt 固定不变，
# 唯一在变的是越攒越长的对话历史——这正是要量化的对象。
SYSTEM = (
    "你是记账助手。用户会一笔笔报收入和支出，你要在心里记账。"
    "最后用户问结余时，用一句话报出『收入合计 X、支出合计 Y、结余 Z』。"
    "平时每次只回一句简短确认，不要复述历史。"
)

LINES = [
    "这个月工资到手 12000 元",
    "房租交了 3500",
    "中午吃饭 45",
    "打车 28",
    "买菜 120",
    "充了 100 话费",
    "朋友还我 500",
    "那我这个月结余是多少",
]


class NoopMiddleware(AgentMiddleware):
    """占位中间件，让实验一/二的 agent 结构与实验三一致，唯一差别是裁剪。"""

    pass


class HistoryTrimMiddleware(AgentMiddleware):
    """手动裁剪：只改发给模型的视图，state 里的完整历史一分不动。

    这是第 08 篇 wrap_model_call 的同一招，这里拿它做对照组——
    证明「记忆膨胀」的根源是发给模型的那份全量副本，裁视图就能立刻止血。
    但粗暴切片会丢中间账目，最后那道结余题就会算错：这是下一篇摘要的引子。
    """

    def __init__(self, keep: int = 4):
        self.keep = keep
        self.events: list[dict] = []

    def wrap_model_call(self, request: ModelRequest, handler):
        msgs = request.messages
        if len(msgs) <= self.keep:
            return handler(request)
        trimmed = [msgs[0]] + msgs[-(self.keep - 1):]
        self.events.append({"before": len(msgs), "after": len(trimmed)})
        return handler(request.override(messages=trimmed))


def build_agent(mw, checkpointer):
    """装配一台记账 agent；tools 为空——这题不需要工具，纯看历史怎么涨。"""
    return create_agent(
        model=make_model(),
        system_prompt=SYSTEM,
        tools=[],
        checkpointer=checkpointer,
        middleware=mw,
    )


def state_messages(agent, thread_id: str):
    """从 checkpointer 读回这台 agent 在该 thread 上存的完整消息列表。"""
    snap = agent.get_state({"configurable": {"thread_id": thread_id}})
    return list(snap.values.get("messages") or [])


# ---------------------------------------------------------------------
# 实验一：append-only 增长——state 涨、发给模型的副本涨、token 涨
# ---------------------------------------------------------------------
hr("实验一：append-only 增长——同一个 thread 连跑 8 轮")

t1 = TraceModelCalls(label="实验一·全量重发")
agent1 = build_agent([NoopMiddleware(), t1.as_middleware()], InMemorySaver())
cfg1 = {"configurable": {"thread_id": "ledger-full"},
        "callbacks": [t1.as_callback()]}

exp1_profile = []
for i, q in enumerate(LINES, 1):
    r = agent1.invoke({"messages": [HumanMessage(content=q)]}, config=cfg1)
    msgs = state_messages(agent1, "ledger-full")
    # 本轮这一次模型调用记在 tracer 的 token 列表末尾
    call = t1.token_tracer.llm_calls[-1] if t1.token_tracer.llm_calls else {}
    prompt = call.get("prompt_tokens") or 0
    comp = call.get("completion_tokens") or 0
    sent = t1.rounds[-1]["sent"]["message_count"]
    exp1_profile.append({
        "round": i, "line": q, "state_messages": len(msgs),
        "sent_messages": sent, "prompt_tokens": prompt, "completion_tokens": comp,
    })
    print(f"[全量] 第 {i} 轮 | state {len(msgs):2d} 条 | "
          f"发给模型 {sent:2d} 条 | prompt {prompt:5d} tok | "
          f"回答: {str(r['messages'][-1].content)[:34]!r}")

total_prompt = sum(x["prompt_tokens"] for x in exp1_profile)
print(f"\n8 轮 prompt 合计 {total_prompt} tok；"
      f"第 1 轮 {exp1_profile[0]['prompt_tokens']} → "
      f"第 8 轮 {exp1_profile[-1]['prompt_tokens']} tok（"
      f"{exp1_profile[-1]['prompt_tokens'] / max(exp1_profile[0]['prompt_tokens'], 1):.1f}×）。")
print("state 条数 = 发往模型的条数 + 1（最后一条是本轮刚生成的回答，还没轮到再发）。")

# ---------------------------------------------------------------------
# 实验二：thread 隔离——换 id 就失忆，证明「记忆」挂在 thread 上
# ---------------------------------------------------------------------
hr("实验二：换个 thread_id 就失忆——记忆挂在 thread 上，不在模型脑子里")

# 同一个 agent、同一个 checkpointer，只换 thread_id
cfg_new = {"configurable": {"thread_id": "ledger-brand-new"},
           "callbacks": [t1.as_callback()]}
r_new = agent1.invoke(
    {"messages": [HumanMessage(content="那我这个月结余是多少")]},
    config=cfg_new,
)
msgs_new = state_messages(agent1, "ledger-brand-new")
msgs_old = state_messages(agent1, "ledger-full")
print(f"新 thread 首轮：state 只有 {len(msgs_new)} 条（1 问 + 1 答）")
print(f"老 thread 已有：state {len(msgs_old)} 条（8 轮账目全在）")
print(f"同一句『那我这个月结余是多少』——")
print(f"  老 thread 回答: {str(msgs_old[-1].content)[:80]!r}")
print(f"  新 thread 回答: {str(msgs_new[-1].content)[:120]!r}")
print("注意问句里的『那』——它依赖前面的报账。新 thread 没那些消息，模型自然接不住。")

exp2 = {
    "old_thread_messages": len(msgs_old),
    "new_thread_messages": len(msgs_new),
    "old_answer": str(msgs_old[-1].content),
    "new_answer": str(msgs_new[-1].content),
}

# ---------------------------------------------------------------------
# 实验三：手动裁剪——state 是全量，发给模型的视图被压到 5 条
# ---------------------------------------------------------------------
hr("实验三：手动裁剪对照——视图裁到 5 条，token 立刻降，但账算错了")

trim = HistoryTrimMiddleware(keep=5)
t3 = TraceModelCalls(label="实验三·手动裁剪")
agent3 = build_agent([trim, t3.as_middleware()], InMemorySaver())
cfg3 = {"configurable": {"thread_id": "ledger-trim"},
        "callbacks": [t3.as_callback()]}

exp3_profile = []
for i, q in enumerate(LINES, 1):
    r = agent3.invoke({"messages": [HumanMessage(content=q)]}, config=cfg3)
    msgs = state_messages(agent3, "ledger-trim")
    call = t3.token_tracer.llm_calls[-1] if t3.token_tracer.llm_calls else {}
    prompt = call.get("prompt_tokens") or 0
    sent = t3.rounds[-1]["sent"]["message_count"]
    exp3_profile.append({
        "round": i, "state_messages": len(msgs),
        "sent_messages": sent, "prompt_tokens": prompt,
    })
    print(f"[裁剪] 第 {i} 轮 | state {len(msgs):2d} 条 | "
          f"发给模型 {sent:2d} 条 | prompt {prompt:5d} tok | "
          f"回答: {str(r['messages'][-1].content)[:34]!r}")

full_last = str(msgs_old[-1].content)
trim_last = str(state_messages(agent3, "ledger-trim")[-1].content)
trim_prompt = sum(x["prompt_tokens"] for x in exp3_profile)
print(f"\n裁剪版 8 轮 prompt 合计 {trim_prompt} tok，"
      f"全量版 {total_prompt} tok，省 {total_prompt - trim_prompt} tok"
      f"（{(total_prompt - trim_prompt) / total_prompt * 100:.0f}%）。")
print(f"但最后结余题——")
print(f"  全量版: {full_last[:100]!r}")
print(f"  裁剪版: {trim_last[:140]!r}")
print("裁剪版 state 里账目一条没少，少的只是发给模型的那份；"
      "它保留首条（工资）+最近 4 条，中间的房租/午餐/打车/买菜被裁掉了，"
      "所以算不出正确结余。")
print("这就是下一篇要解的题：不是简单删掉，而是压成摘要——保住语义，腾出空间。")

exp3 = {
    "keep": trim.keep,
    "trim_events": trim.events,
    "profile": exp3_profile,
    "total_prompt": trim_prompt,
    "full_total_prompt": total_prompt,
    "full_answer": full_last,
    "trim_answer": trim_last,
}

# ---------------------------------------------------------------------
# dump 交互记录
# ---------------------------------------------------------------------
trace = {
    "exp1_full": {
        "profile": exp1_profile,
        "total_prompt": total_prompt,
        "final_state_count": len(msgs_old),
        "sent_messages_per_round": [x["sent_messages"] for x in exp1_profile],
    },
    "exp2_thread_isolation": exp2,
    "exp3_trim": exp3,
    "trace_full": {
        "exp1_rounds": t1.rounds,
        "exp3_rounds": t3.rounds,
        "exp1_tokens": t1.token_tracer.llm_calls,
        "exp3_tokens": t3.token_tracer.llm_calls,
    },
}
(HERE / "trace.json").write_text(
    json.dumps(trace, ensure_ascii=False, indent=2), encoding="utf-8"
)
print(f"\n[OK] 交互记录已写入 {HERE / 'trace.json'}")
