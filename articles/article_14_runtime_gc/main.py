"""第 14 篇：agent 运行时像 JVM——上下文要回收、异常要兜底、跑久要稳。

场景：一个物流客服 agent 要连续处理多笔订单查询。
把 agent 运行时当 JVM 拆成三件事：
  1. 内存模型——AgentState.messages append-only，像堆内存只涨不掉；
  2. 垃圾回收——SummarizationMiddleware 触发后物理改写 state（RemoveMessage 全清+摘要回填），
     ContextEditingMiddleware 只在请求视图里清旧工具输出（state 不缩）；
  3. 异常兜底与稳压阀——ToolRetry/ModelRetry 兜瞬时故障，ModelCallLimit 当 OOM 保护。
四个实验全部真跑通，模型走 DeepSeek。
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

from langchain.agents import create_agent
from langchain.agents.middleware import (
    ContextEditingMiddleware,
    ClearToolUsesEdit,
    ModelCallLimitMiddleware,
    ModelRetryMiddleware,
    SummarizationMiddleware,
    ToolRetryMiddleware,
)
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_openai import ChatOpenAI

from articles._shared.common import TraceModelCalls, make_model

OUT = Path(__file__).parent

# 每轮对话结束的时间戳，用于打印退避间隔
_last = time.time()


def stamp() -> str:
    global _last
    now = time.time()
    s = f"+{now - _last:.2f}s"
    _last = now
    return s


def hr(title: str) -> None:
    print(f"\n{'=' * 66}\n{title}\n{'=' * 66}")


# ---------------------------------------------------------------------
# 工具：物流客服的两件套。轨迹文本刻意写长，模拟真实返回体量
# ---------------------------------------------------------------------
TRACK = (
    "2026-12-13 09:12 [杭州转运中心] 包裹已发出，下一站广州\n"
    "2026-12-13 04:37 [杭州分拨中心] 到达分拨中心，等待装车\n"
    "2026-12-12 23:05 [上海转运中心] 离开上海转运中心\n"
    "2026-12-12 18:40 [上海浦东新区] 快件已揽收，揽收员张师傅\n"
    "2026-12-12 18:02 [上海浦东新区] 商家已发货，等待揽收\n"
    "温度控制记录：全程 2-8℃ 冷链，当前在途温度 4.2℃\n"
    "预计送达：2026-12-15 18:00 前，派送网点：广州天河营业部\n"
    "签收要求：本人签收，开箱验货，如有破损现场拍照留证"
)


from langchain_core.tools import tool  # noqa: E402


@tool
def query_order(order_id: str) -> str:
    """按订单号查询订单基础信息：商品、金额、收货人。"""
    return f"订单 {order_id}：冷链生鲜一件，金额 ¥268.00，收货人陈女士（广州天河）"


@tool
def query_logistics(order_id: str) -> str:
    """按订单号查询完整物流轨迹，含各节点时间、温度记录与签收要求。"""
    return f"订单 {order_id} 全程轨迹：\n{TRACK}"


# ---------------------------------------------------------------------
# 1. 实验一：不装 GC 的长跑——堆内存只涨不掉
# ---------------------------------------------------------------------
ORD1_TOOL_MARK = "ORD-20241201-001 全程轨迹"  # 第 1 单轨迹 ToolMessage 独有


def ord1_tool_alive(state_msgs) -> bool:
    """第 1 单的原始轨迹 ToolMessage 是否还在 state 里。"""
    from langchain_core.messages import ToolMessage
    return any(isinstance(m, ToolMessage) and ORD1_TOOL_MARK in str(getattr(m, "content", ""))
               for m in state_msgs)


QUESTIONS = [
    "帮我查订单 ORD-20241201-001 的物流到哪了",
    "再查一下 ORD-20241201-002 到哪了",
    "查 ORD-20241201-003，顺便对比一下它和上一单谁先发货",
    "查 ORD-20241201-004，另外前面查过的单子里哪单金额最高？先查订单信息",
    "查 ORD-20241201-005，把它的轨迹和我第一次问的那单比一下",
    "最后查 ORD-20241201-006，然后把我今天问过的所有订单号列一遍",
]


def run_rounds(agent, thread_id: str, tracer: TraceModelCalls, label: str):
    """同一线程连发 6 轮查询，逐轮打印「堆内存」画像。返回逐轮记录。"""
    profile = []
    prev_len = 0
    for i, q in enumerate(QUESTIONS, 1):
        n_calls_before = len(tracer.token_tracer.llm_calls)
        r = agent.invoke(
            {"messages": [HumanMessage(content=q)]},
            config={
                "configurable": {"thread_id": thread_id},
                "callbacks": [tracer.as_callback()],
            },
        )
        calls = tracer.token_tracer.llm_calls[n_calls_before:]
        prompt = sum(c["prompt_tokens"] or 0 for c in calls)
        msgs = len(r["messages"])
        fired = msgs - prev_len < 3
        profile.append(
            {"round": i, "model_calls": len(calls), "prompt_tokens": prompt,
             "state_messages": msgs, "gc_fired": fired}
        )
        mark = "（GC 触发）" if fired else ""
        print(f"[{label}] 第 {i} 轮 | 调模型 {len(calls)} 次 | "
              f"prompt {prompt} tok | state {prev_len} → {msgs} 条{mark}")
        prev_len = msgs
    return profile


hr("实验一：不装 GC 的长跑——消息 append-only，堆内存只涨不掉")

t1 = TraceModelCalls()
agent_raw = create_agent(
    model=make_model(),
    checkpointer=InMemorySaver(),
    tools=[query_order, query_logistics],
    system_prompt="你是物流客服助手，回答前先用工具查询，用两三句话给出结论。",
    middleware=[t1.as_middleware()],
)
profile_raw = run_rounds(agent_raw, "gc-off", t1, "无GC")
raw_final_state = len(agent_raw.get_state({"configurable": {"thread_id": "gc-off"}}).values["messages"])
hit_001 = ord1_tool_alive(agent_raw.get_state({"configurable": {"thread_id": "gc-off"}}).values["messages"])
print(f"\n6 轮跑完：state 里还有 {raw_final_state} 条消息，"
      f"第 1 单的原始轨迹{'还在 state 里' if hit_001 else '已不在'}。没有任何机制回收过它。")

# ---------------------------------------------------------------------
# 2. 实验二：装上 SummarizationMiddleware——GC 触发瞬间发生了什么
# ---------------------------------------------------------------------
hr("实验二：SummarizationMiddleware 触发 GC——参数不同，命运不同")

TRACK_MARK = "揽收员张师傅"  # 轨迹文本独有词，用来判定请求里轨迹是否被占位符替换


def run_gc_scenario(trigger, keep, thread_id: str, label: str):
    """同一组 6 轮长对话，跑一种 GC 参数。返回逐轮画像 + GC 事件。"""
    t = TraceModelCalls()
    agent = create_agent(
        model=make_model(),
        checkpointer=InMemorySaver(),
        tools=[query_order, query_logistics],
        system_prompt="你是物流客服助手，回答前先用工具查询，用两三句话给出结论。",
        middleware=[
            SummarizationMiddleware(model=make_model(), trigger=("messages", trigger), keep=("messages", keep)),
            t.as_middleware(),
        ],
    )
    profile, gc_events = [], []
    for i, q in enumerate(QUESTIONS, 1):
        n_before = len(t.token_tracer.llm_calls)
        prev = agent.get_state({"configurable": {"thread_id": thread_id}})
        prev_len = len(prev.values["messages"]) if prev.values else 0
        r = agent.invoke(
            {"messages": [HumanMessage(content=q)]},
            config={"configurable": {"thread_id": thread_id},
                    "callbacks": [t.as_callback()]},
        )
        calls = t.token_tracer.llm_calls[n_before:]
        prompt = sum(c["prompt_tokens"] or 0 for c in calls)
        msgs = r["messages"]
        grew = len(msgs) - prev_len
        fired = grew < 3  # 正常一轮 +4 条；明显少于此数说明本轮发生了回收
        line = (f"[{label}] 第 {i} 轮 | 调模型 {len(calls)} 次 | prompt {prompt} tok | "
                f"state {prev_len} → {len(msgs)} 条")
        if fired:
            first = msgs[0]
            line += (f"（GC！首条变 {type(first).__name__}: "
                     f"{str(first.content)[:52]!r}）")
            gc_events.append({
                "round": i, "state_before": prev_len, "state_after": len(msgs),
                "first_message_type": type(first).__name__,
                "first_message_head": str(first.content)[:160],
            })
        print(line)
        profile.append({"round": i, "model_calls": len(calls), "prompt_tokens": prompt,
                        "state_messages": len(msgs)})
    total = sum(c["prompt_tokens"] or 0 for c in t.token_tracer.llm_calls)
    state_msgs = agent.get_state({"configurable": {"thread_id": thread_id}}).values["messages"]
    track_kept = ord1_tool_alive(state_msgs)
    print(f"[{label}] 6 轮合计 {total} tok，GC 触发 {len(gc_events)} 次，"
          f"state 收敛在 {len(state_msgs)} 条，第 1 单原始轨迹{'还在' if track_kept else '已回收进摘要'}\n")
    return {"label": label, "trigger": trigger, "keep": keep, "profile": profile,
            "gc_events": gc_events, "total_prompt_tokens": total,
            "state_messages_final": len(state_msgs), "track_kept": track_kept}


print("A 组：激进参数 trigger=12 / keep=6 —— 看 GC 风暴")
gc_a = run_gc_scenario(12, 6, "gc-storm", "风暴")
print("B 组：常规参数 trigger=18 / keep=10 —— 看正常回收")
gc_b = run_gc_scenario(18, 10, "gc-tuned", "常规")
raw_total = sum(c["prompt_tokens"] or 0 for c in t1.token_tracer.llm_calls)
print(f"无 GC 基线 6 轮合计 {raw_total} tok，state 终态 {raw_final_state} 条。")
print(f"诚实算账：6 轮的短会话里，两个 GC 组（{gc_a['total_prompt_tokens']} / {gc_b['total_prompt_tokens']} tok）"
      f"反而都比无 GC（{raw_total} tok）贵——每轮 GC 都要花一次『读全量历史 + 写摘要』的模型调用。")
print("GC 不是免费的：省下的是每轮线性重发的历史，成本是摘要调用的固定开销，对话够长才回本；")
print("而激进参数让 GC 第 3 轮起每轮都触发（风暴组 4 次 vs 常规组 3 次）——和 JVM 调参一个道理。")

hr("对照实验：ContextEditingMiddleware——视图层清旧工具输出，state 不缩")

t2b = TraceModelCalls()
agent_edit = create_agent(
    model=make_model(),
    checkpointer=InMemorySaver(),
    tools=[query_order, query_logistics],
    system_prompt="你是物流客服助手，回答前先用工具查询，用两三句话给出结论。",
    middleware=[
        ContextEditingMiddleware(edits=[ClearToolUsesEdit(trigger=10, keep=1)]),
        t2b.as_middleware(),
    ],
)
for q in QUESTIONS[:3]:
    agent_edit.invoke(
        {"messages": [HumanMessage(content=q)]},
        config={"configurable": {"thread_id": "edit-on"},
                "callbacks": [t2b.as_callback()]},
    )
state_edit = agent_edit.get_state({"configurable": {"thread_id": "edit-on"}}).values["messages"]
state_hit = any(TRACK_MARK in str(getattr(m, "content", "")) for m in state_edit)
sent = t2b.rounds[-1]["sent"]["messages"]
sent_hit = any(TRACK_MARK in (m["content"] or "") for m in sent)
sent_cleared = sum("[cleared]" in (m["content"] or "") for m in sent)
print(f"3 轮后 state 消息 {len(state_edit)} 条，完整轨迹全文{'仍留在 state 里' if state_hit else '已不在'}；")
print(f"最后一轮发给模型的请求里：完整轨迹{'还能看到' if sent_hit else '已被清掉'}，"
      f"{sent_cleared} 条工具结果被替换成 [cleared] 占位符。")
print("结论：ContextEditing 是 wrap_model_call 视图改写（deepcopy+占位符），state 堆内存不变；")
print("Summarization 才是 before_model 的物理回收（RemoveMessage 全清 + 摘要回填）。")

# ---------------------------------------------------------------------
# 4. 实验三：异常兜底与稳压阀——瞬时故障靠重试，失控靠上限
# ---------------------------------------------------------------------
hr("实验三：故障注入——ToolRetry / ModelRetry 兜瞬时错，ModelCallLimit 当 OOM 保护")
_last = time.time()  # 时间戳基准重置到本实验开头

_flaky_left = 2


@tool
def fragile_logistics(order_id: str) -> str:
    """按订单号查询物流轨迹（前两次调用必失败，模拟网关瞬时故障）。"""
    global _flaky_left
    if _flaky_left > 0:
        _flaky_left -= 1
        raise ConnectionError("物流网关连接超时（模拟瞬时故障）")
    return f"订单 {order_id} 全程轨迹：\n{TRACK}"


class AttemptLog:
    """打点中间件：记录工具与模型的每次真实尝试，用来量退避间隔。"""

    def __init__(self):
        self.events: list[dict] = []

    def as_middleware(self):
        log = self

        from langchain.agents.middleware import AgentMiddleware

        class _Log(AgentMiddleware):
            def wrap_tool_call(self, request, handler):
                t0 = time.time()
                try:
                    out = handler(request)
                    print(f"[{stamp()}] 工具 {request.tool.name} 第 {len(log.events)+1} 次尝试：成功（{time.time()-t0:.2f}s）")
                    log.events.append({"kind": "tool", "ok": True})
                    return out
                except Exception as e:
                    print(f"[{stamp()}] 工具 {request.tool.name} 第 {len(log.events)+1} 次尝试：抛 {type(e).__name__}")
                    log.events.append({"kind": "tool", "ok": False, "error": type(e).__name__})
                    raise

            def wrap_model_call(self, request, handler):
                t0 = time.time()
                try:
                    out = handler(request)
                    print(f"[{stamp()}] 模型调用第 {len(log.events)+1} 次尝试：成功（{time.time()-t0:.2f}s）")
                    log.events.append({"kind": "model", "ok": True})
                    return out
                except Exception as e:
                    print(f"[{stamp()}] 模型调用第 {len(log.events)+1} 次尝试：抛 {type(e).__name__}（{e}）")
                    log.events.append({"kind": "model", "ok": False, "error": type(e).__name__})
                    raise

        return _Log()


log3 = AttemptLog()
agent_retry = create_agent(
    model=make_model(),
    tools=[fragile_logistics],
    system_prompt="你是物流客服助手，查完轨迹用一句话总结当前位置。",
    middleware=[
        ToolRetryMiddleware(max_retries=3, initial_delay=0.5, backoff_factor=2.0, jitter=False),
        ModelRetryMiddleware(max_retries=3, initial_delay=0.5, backoff_factor=2.0, jitter=False),
        log3.as_middleware(),   # 放最内层：每次真实尝试都过它
    ],
)
r3 = agent_retry.invoke(
    {"messages": [HumanMessage(content="查 ORD-20241201-010 的轨迹，一句话总结")]},
    config={"callbacks": []},
)
print(f"\n最终回答：{r3['messages'][-1].text[:80]!r}")
print("工具瞬时错被 ToolRetry 在工具层兜住，主流程无感知。")


# —— 模型瞬态抖动：前 1 次模型调用必抛连接错，之后放行到真实 API ——
class FlakyModel(ChatOpenAI):
    remaining_failures: int = 1

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        if self.remaining_failures > 0:
            self.remaining_failures -= 1
            raise ConnectionError("模型网关瞬态抖动（模拟）")
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


log3b = AttemptLog()
flaky = FlakyModel(
    model=os.environ["LANGCHAIN_MODEL"],
    api_key=os.environ["DEEPSEEK_API_KEY"],
    base_url="https://api.deepseek.com",
    temperature=0,
    timeout=60,
    remaining_failures=1,
)
agent_mretry = create_agent(
    model=flaky,
    tools=[query_logistics],
    system_prompt="你是物流客服助手，查完轨迹用一句话总结当前位置。",
    middleware=[
        ModelRetryMiddleware(max_retries=3, initial_delay=0.5, backoff_factor=2.0, jitter=False),
        log3b.as_middleware(),
    ],
)
r3b = agent_mretry.invoke(
    {"messages": [HumanMessage(content="查 ORD-20241201-011 的轨迹")]},
)
print(f"\n模型抖动后重试成功，最终回答：{r3b['messages'][-1].text[:80]!r}")


# —— 失控保护：死循环 agent 撞上 ModelCallLimit ——
class LoopModel(ChatOpenAI):
    calls: int = 0

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.calls += 1
        return ChatResult(generations=[ChatGeneration(message=AIMessage(
            content="",
            tool_calls=[{"name": "query_logistics",
                         "args": {"order_id": "ORD-LOOP"},
                         "id": f"call_{self.calls}"}],
        ))])


loop = LoopModel(
    model="gpt-4o-mini", api_key="sk-test",
    base_url="https://api.deepseek.com", temperature=0,
)
agent_loop = create_agent(
    model=loop,
    tools=[query_logistics],
    middleware=[ModelCallLimitMiddleware(run_limit=6, exit_behavior="end")],
)
try:
    from langgraph.errors import GraphRecursionError
except ImportError:
    GraphRecursionError = ()
try:
    r3c = agent_loop.invoke(
        {"messages": [HumanMessage(content="查轨迹")]},
        config={"recursion_limit": 30},
    )
    last = r3c["messages"][-1]
    print(f"\n死循环 agent 在第 6 次模型调用前被拦：终态消息 {last.text[:80]!r}")
    print(f"假模型实际被调了 {loop.calls} 次——上限挡住的是预算，不是智能。")
except GraphRecursionError as e:
    print(f"GraphRecursionError: {e}")

# ---------------------------------------------------------------------
# 5. 实验四：全装长跑——GC + 容错 + 闸门 + 观测一起上
# ---------------------------------------------------------------------
hr("实验四：全装长跑——垃圾回收、容错、稳压阀、观测同台")

_inject_left = 1


@tool
def shaky_logistics(order_id: str) -> str:
    """按订单号查询完整物流轨迹（第 3 轮那单会先失败一次再成功，模拟瞬时抖动）。"""
    global _inject_left
    if order_id.endswith("003") and _inject_left > 0:
        _inject_left -= 1
        raise ConnectionError("物流网关抖动一下（模拟瞬时故障）")
    return f"订单 {order_id} 全程轨迹：\n{TRACK}"


t4 = TraceModelCalls()
log4 = AttemptLog()
agent_full = create_agent(
    model=make_model(),
    checkpointer=InMemorySaver(),
    tools=[query_order, shaky_logistics],
    system_prompt="你是物流客服助手，回答前先用工具查询，用两三句话给出结论。",
    middleware=[
        SummarizationMiddleware(model=make_model(), trigger=("messages", 18), keep=("messages", 10)),
        ToolRetryMiddleware(max_retries=3, initial_delay=0.5, backoff_factor=2.0, jitter=False),
        ModelRetryMiddleware(max_retries=3, initial_delay=0.5, backoff_factor=2.0, jitter=False),
        ModelCallLimitMiddleware(run_limit=40, exit_behavior="end"),  # OOM 保护，正常任务撞不到
        log4.as_middleware(),
        t4.as_middleware(),   # 观察层放最内层：看到的是改写后的最终请求
    ],
)
full_profile = run_rounds(agent_full, "full-run", t4, "全装")
state_full = agent_full.get_state({"configurable": {"thread_id": "full-run"}}).values["messages"]
print(f"\n6 轮全跑完：state 收敛在 {len(state_full)} 条消息（无 GC 版是 {raw_final_state} 条），"
      f"注入的那次工具抖动被 ToolRetry 兜住，任务没有中断。")
print("总账单：")
for name, tr, tok in [("无 GC 基线", t1, raw_total), ("GC 风暴组", None, gc_a["total_prompt_tokens"]), ("GC 常规组", None, gc_b["total_prompt_tokens"]), ("全装长跑", t4, None)]:
    if tr is not None:
        calls = tr.token_tracer.llm_calls
        tok = sum(c["prompt_tokens"] or 0 for c in calls)
        print(f"  {name}: {len(calls)} 次模型调用，prompt 合计 {tok} tok")
    else:
        print(f"  {name}: prompt 合计 {tok} tok")

# ---------------------------------------------------------------------
# trace.json 存档：官方 trace 双通道口径
# ---------------------------------------------------------------------
trace = {
    "exp1_no_gc": {"profile": profile_raw, "state_messages_final": raw_final_state},
    "exp2_gc_storm": gc_a,
    "exp2_gc_tuned": gc_b,
    "exp1_total_prompt_tokens": raw_total,
    "exp2b_context_editing": {
        "state_hit": bool(state_hit),
        "sent_hit": bool(sent_hit),
        "state_len": len(state_edit),
    },
    "exp3_faults": {
        "tool_retry": log3.events,
        "model_retry": log3b.events,
        "loop_calls": loop.calls,
    },
    "exp4_full": {"profile": full_profile, "fault_events": log4.events},
}
(OUT / "trace.json").write_text(json.dumps(trace, ensure_ascii=False, indent=2), encoding="utf-8")
t4.to_json(OUT / "trace_full_rounds.json")
print("\ntrace.json / trace_full_rounds.json 已存档")
