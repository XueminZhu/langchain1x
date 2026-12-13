"""第 15 篇（实战）：给长跑的 agent 装上垃圾回收和稳压阀。

场景：物流客服 agent 一个班次 10 轮对话。
上一篇拆了运行时的三件事，这一篇动手组装：
  1. 装配线——四层装配法（闸门→容错→GC→观测）组装一台 agent，
     用逐层打点验证各层的真实介入顺序；
  2. 回本点——同一组 10 轮会话，无 GC 与有 GC 逐轮对账，
     找出 GC 开始比不回收便宜的临界轮次；
  3. 故障演练——一台全装 agent 长跑 10 轮，注入三类故障：
     工具瞬时错（ToolRetry 兜）、主模型持续故障（ModelFallback 接管）、
     备用模型抖动（ModelRetry 兜），全程零中断。
模型走 DeepSeek，全部真实运行。
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

from langchain.agents import create_agent
from langchain.agents.middleware import (
    AgentMiddleware,
    ModelCallLimitMiddleware,
    ModelFallbackMiddleware,
    ModelRetryMiddleware,
    SummarizationMiddleware,
    ToolRetryMiddleware,
)
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver

from articles._shared.common import TraceModelCalls, make_model

OUT = Path(__file__).parent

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
# 工具与长会话脚本：10 轮真实客服对话，前后轮互相引用
# ---------------------------------------------------------------------
TRACK = (
    "2026-12-13 09:12 [杭州转运中心] 包裹已发出，下一站广州\n"
    "2026-12-13 04:37 [杭州分拨中心] 到达分拨中心，等待装车\n"
    "2026-12-12 23:05 [上海转运中心] 离开上海转运中心\n"
    "2026-12-12 18:40 [上海浦东新区] 快件已揽收\n"
    "温度控制记录：全程 2-8℃ 冷链，当前在途温度 4.2℃\n"
    "预计送达：2026-12-15 18:00 前，派送网点：广州天河营业部"
)


@tool
def query_order(order_id: str) -> str:
    """按订单号查询订单基础信息：商品、金额、收货人。"""
    return f"订单 {order_id}：冷链生鲜一件，金额 ¥268.00，收货人陈女士（广州天河）"


_inject_tool_left = 1
FAULT_ON = False  # 故障演练总开关：只有实验三打开，前两个实验用干净工具


@tool
def query_logistics(order_id: str) -> str:
    """按订单号查询完整物流轨迹，含各节点时间与温度记录。"""
    global _inject_tool_left
    if FAULT_ON and order_id.endswith("004") and _inject_tool_left > 0:
        _inject_tool_left -= 1
        raise ConnectionError("物流网关连接超时（演练注入：工具瞬时故障）")
    return f"订单 {order_id} 全程轨迹：\n{TRACK}"


QUESTIONS = [
    "帮我查订单 ORD-20241201-001 的物流到哪了",
    "再查 ORD-20241201-002，和刚才那单谁先发货",
    "查 ORD-20241201-003 的订单信息和金额",
    "查 ORD-20241201-004 的轨迹",
    "查 ORD-20241201-005 的轨迹，对比它和第 2 单的温度记录",
    "查 ORD-20241201-006 的订单金额",
    "查 ORD-20241201-007 的轨迹",
    "查 ORD-20241201-008 的轨迹，并和今天第一单对比派送网点",
    "查 ORD-20241201-009 的轨迹",
    "查 ORD-20241201-010 的轨迹和订单金额",
    "查 ORD-20241201-011 的订单信息，顺便说它和前面哪单收货人相同",
    "把我今天查过的所有订单号列一遍，再总结哪些单在冷链运输",
]

# ---------------------------------------------------------------------
# 故障道具：主模型持续故障 + 备用模型抖动
# ---------------------------------------------------------------------
class DyingModel(ChatOpenAI):
    """主模型：dead=True 起持续抛连接错，模拟线上主模型趴窝。"""

    dead: bool = False

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        if self.dead:
            raise ConnectionError("主模型网关不可用（演练注入：持续故障）")
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


class JitterBackup(ChatOpenAI):
    """备用模型：前 remaining_failures 次调用抖一下再放行。"""

    remaining_failures: int = 1

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        if self.remaining_failures > 0:
            self.remaining_failures -= 1
            raise ConnectionError("备用模型瞬态抖动（演练注入）")
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


# ---------------------------------------------------------------------
# 1. 实验一：装配线——四层装配法 + 逐层介入顺序验证
# ---------------------------------------------------------------------
hr("实验一：装配线——四层装配法组装，逐层打点验证介入顺序")


class LayerLog:
    """打点件：印出本层在每一步运行时钩子里的位置。"""

    def __init__(self, tag: str):
        self.tag = tag

    def as_middleware(self):
        tag = self.tag

        class _Layer(AgentMiddleware):
            pass

        # create_agent 按类名判重，四个打点件必须是不同类名
        cls_name = "_Layer_" + {"① 闸门": "gate", "② 容错": "fault",
                                "③ GC": "gc", "④ 观测": "observe"}.get(tag, "x")
        _Layer.__name__ = cls_name
        _Layer.__qualname__ = cls_name

        def before_agent(self, state, runtime):
            print(f"[{stamp()}] before_agent　← {tag} 层")

        def before_model(self, state, runtime):
            print(f"[{stamp()}] before_model　　← {tag} 层")

        def wrap_model_call(self, request, handler):
            print(f"[{stamp()}] wrap_model_call 进入 ← {tag} 层（请求 {len(request.messages)} 条消息）")
            resp = handler(request)
            print(f"[{stamp()}] wrap_model_call 返回 ← {tag} 层")
            return resp

        def wrap_tool_call(self, request, handler):
            print(f"[{stamp()}] wrap_tool_call　　← {tag} 层（工具 {request.tool.name}）")
            return handler(request)

        def after_model(self, state, runtime):
            print(f"[{stamp()}] after_model　　 ← {tag} 层")

        _Layer.before_agent = before_agent
        _Layer.before_model = before_model
        _Layer.wrap_model_call = wrap_model_call
        _Layer.wrap_tool_call = wrap_tool_call
        _Layer.after_model = after_model
        return _Layer()


backup_smoke = make_model()
smoke_agent = create_agent(
    model=make_model(),
    checkpointer=InMemorySaver(),
    tools=[query_order],
    system_prompt="你是物流客服助手，回答前先用工具查询，一句话回答。",
    middleware=[
        LayerLog("① 闸门").as_middleware(),                      # 预算与失控保护，站最外层
        ModelCallLimitMiddleware(run_limit=40, exit_behavior="end"),
        LayerLog("② 容错").as_middleware(),                      # 重试与备用链，包住模型调用
        ToolRetryMiddleware(max_retries=2, initial_delay=0.5, backoff_factor=2.0, jitter=False),
        ModelRetryMiddleware(max_retries=2, initial_delay=0.5, backoff_factor=2.0, jitter=False),
        ModelFallbackMiddleware(backup_smoke),
        LayerLog("③ GC").as_middleware(),                        # 上下文回收，改写发给模型的请求
        SummarizationMiddleware(model=make_model(), trigger=("messages", 18), keep=("messages", 10)),
        LayerLog("④ 观测").as_middleware(),                      # 看终态，站最内层才看到改写后的请求
        TraceModelCalls().as_middleware(),
    ],
)
r1 = smoke_agent.invoke(
    {"messages": [HumanMessage(content="查订单 ORD-20241201-001 的金额")]},
    config={"configurable": {"thread_id": "smoke"}, "callbacks": []},
)
print(f"\n冒烟回答：{r1['messages'][-1].text[:60]!r}")
print("顺序读法：wrap_model_call 外层先入后出（闸门→容错→GC→观测），")
print("观测层在洋葱最内层，拿到的就是层层改写后真正发给模型的最终请求。")

# ---------------------------------------------------------------------
# 2. 实验二：回本点——GC 省下的什么时候超过摘要花的
# ---------------------------------------------------------------------
hr("实验二：GC 回本点——12 轮对账，找回收支平衡的临界轮次")


def _first_head(agent, thread_id: str) -> str:
    """state 首条消息的 id 指纹：GC 触发会整条换成新摘要消息，id 必变。"""
    st = agent.get_state({"configurable": {"thread_id": thread_id}})
    if not st.values.get("messages"):
        return ""
    return str(st.values["messages"][0].id)


def run_long(agent, thread_id: str, tracer: TraceModelCalls, label: str):
    """同一组 12 轮会话跑一个 agent，返回逐轮画像。"""
    profile = []
    prev_len = 0
    for i, q in enumerate(QUESTIONS, 1):
        head_before = _first_head(agent, thread_id)
        n_before = len(tracer.token_tracer.llm_calls)
        r = agent.invoke(
            {"messages": [HumanMessage(content=q)]},
            config={
                "configurable": {"thread_id": thread_id},
                "callbacks": [tracer.as_callback()],
            },
        )
        calls = tracer.token_tracer.llm_calls[n_before:]
        prompt = sum(c["prompt_tokens"] or 0 for c in calls)
        msgs = len(r["messages"])
        fired = bool(head_before) and _first_head(agent, thread_id) != head_before
        profile.append({"round": i, "model_calls": len(calls),
                        "prompt_tokens": prompt, "state_messages": msgs,
                        "gc_fired": fired})
        mark = "（GC）" if fired else ""
        print(f"[{label}] 第 {i:2d} 轮 | 调模型 {len(calls)} 次 | "
              f"prompt {prompt:5d} tok | state {prev_len:2d} → {msgs:2d} 条{mark}")
        prev_len = msgs
    return profile


t_base = TraceModelCalls()
agent_base = create_agent(
    model=make_model(),
    checkpointer=InMemorySaver(),
    tools=[query_order, query_logistics],
    system_prompt="你是物流客服助手，回答前先用工具查询，用两三句话给出结论。",
    middleware=[t_base.as_middleware()],
)
print("A 组：不装 GC，12 轮裸跑")
p_base = run_long(agent_base, "breakeven-off", t_base, "无GC")

t_gc = TraceModelCalls()
agent_gc = create_agent(
    model=make_model(),
    checkpointer=InMemorySaver(),
    tools=[query_order, query_logistics],
    system_prompt="你是物流客服助手，回答前先用工具查询，用两三句话给出结论。",
    middleware=[
        SummarizationMiddleware(model=make_model(), trigger=("messages", 26), keep=("messages", 8)),
        t_gc.as_middleware(),
    ],
)
print("\nB 组：装 GC（trigger=26 / keep=8），同样 12 轮")
p_gc = run_long(agent_gc, "breakeven-on", t_gc, "GC组")

print("\n对账（累计 prompt tokens）：")
base_cum = gc_cum = 0
diffs = []
for b, g in zip(p_base, p_gc):
    base_cum += b["prompt_tokens"]
    gc_cum += g["prompt_tokens"]
    diffs.append(gc_cum - base_cum)
    print(f"  第 {b['round']:2d} 轮 | 无GC 累计 {base_cum:6d} | GC 累计 {gc_cum:6d} | "
          f"差 {gc_cum - base_cum:+6d}")
gc_events = [p["round"] for p in p_gc if p["gc_fired"]]
print(f"GC 共触发 {len(gc_events)} 次（第 {gc_events} 轮）。")
saved = base_cum - gc_cum
if saved > 0:
    print(f"{len(QUESTIONS)} 轮合计：无 GC {base_cum} tok，GC 组 {gc_cum} tok，"
          f"省 {saved} tok（{saved / base_cum * 100:.1f}%）。")
    if gc_events:
        first = gc_events[0]
        b_after = [p["prompt_tokens"] for p in p_base if p["round"] >= first]
        g_after = [p["prompt_tokens"] for p in p_gc if p["round"] >= first]
        bavg = sum(b_after) / len(b_after)
        gavg = sum(g_after) / len(g_after)
        print(f"第 {first} 轮首次 GC 后：无 GC 平均每轮 {bavg:.0f} tok，GC 组平均 {gavg:.0f} tok，"
              f"每轮省 {bavg - gavg:.0f} tok。")
        print("触发轮要多付一次摘要调用（当轮最贵），之后每轮重发历史从 26 条压到 12 条上下，")
        print("且差距逐轮扩大——会话越长，省得越多。这就是长跑 agent 必须装 GC 的原因。")
else:
    print(f"{len(QUESTIONS)} 轮合计 GC 组仍贵 {-saved} tok：摘要调用的固定开销还没赚回来，")
    print("但差距已在收敛；会话再拉长就会过临界点（对照上一篇 6 轮短会话的结论）。")
breakeven_round = gc_events[0] if gc_events else None
base_total = base_cum
gc_total = gc_cum

# ---------------------------------------------------------------------
# 3. 实验三：故障演练——三类故障注入一台全装 agent
# ---------------------------------------------------------------------
hr("实验三：故障演练——工具瞬时错、主模型趴窝、备用抖动，一台 agent 全兜住")
_last = time.time()
FAULT_ON = True

primary = DyingModel(
    model=os.environ["LANGCHAIN_MODEL"],
    api_key=os.environ["DEEPSEEK_API_KEY"],
    base_url="https://api.deepseek.com",
    temperature=0, timeout=60, dead=False,
)
backup = JitterBackup(
    model=os.environ["LANGCHAIN_MODEL"],
    api_key=os.environ["DEEPSEEK_API_KEY"],
    base_url="https://api.deepseek.com",
    temperature=0, timeout=60, remaining_failures=1,
)


class FaultLog:
    """打点件：记录每一次模型调用的真实尝试（主/备、成败）。"""

    def __init__(self):
        self.events: list[dict] = []

    def as_middleware(self):
        log = self

        class _Log(AgentMiddleware):
            def wrap_model_call(self, request, handler):
                t0 = time.time()
                try:
                    out = handler(request)
                    print(f"[{stamp()}] 模型尝试成功（{time.time() - t0:.2f}s）")
                    log.events.append({"ok": True, "latency": round(time.time() - t0, 2)})
                    return out
                except Exception as e:
                    print(f"[{stamp()}] 模型尝试失败：{type(e).__name__}（{e}）")
                    log.events.append({"ok": False, "error": type(e).__name__,
                                       "latency": round(time.time() - t0, 2)})
                    raise

        return _Log()


t_full = TraceModelCalls()
flog = FaultLog()
full_agent = create_agent(
    model=primary,                       # 主模型：DyingModel，可被一键掐死
    checkpointer=InMemorySaver(),
    tools=[query_order, query_logistics],
    system_prompt="你是物流客服助手，回答前先用工具查询，用两三句话给出结论。",
    middleware=[
        ModelCallLimitMiddleware(run_limit=60, exit_behavior="end"),   # 闸门：预算保护
        ToolRetryMiddleware(max_retries=3, initial_delay=0.5, backoff_factor=2.0, jitter=False),
        ModelRetryMiddleware(max_retries=1, initial_delay=0.3, backoff_factor=2.0, jitter=False),
        ModelFallbackMiddleware(backup),                               # 备用链：抖动备用
        SummarizationMiddleware(model=make_model(), trigger=("messages", 26), keep=("messages", 8)),
        flog.as_middleware(),
        t_full.as_middleware(),        # 观测层最内层
    ],
)

p_full = []
prev_len = 0
for i, q in enumerate(QUESTIONS, 1):
    if i == 7:
        primary.dead = True            # 演练注入：主模型从第 7 轮起持续趴窝
        print(f"—— 第 {i} 轮起注入：主模型持续故障，备用链接管 ——")
    head_before = _first_head(full_agent, "fault-drill")
    n_before = len(t_full.token_tracer.llm_calls)
    tries_before = len(flog.events)
    r = full_agent.invoke(
        {"messages": [HumanMessage(content=q)]},
        config={"configurable": {"thread_id": "fault-drill"},
                "callbacks": [t_full.as_callback()]},
    )
    calls = t_full.token_tracer.llm_calls[n_before:]
    prompt = sum(c["prompt_tokens"] or 0 for c in calls)
    msgs = len(r["messages"])
    fails = sum(1 for e in flog.events[tries_before:] if not e["ok"])
    note = ""
    if i == 4:
        note = "（工具瞬时错，ToolRetry 兜住）"
    elif i == 7:
        note = "（主模型趴窝，ModelRetry×1 后 Fallback 接管）"
    elif i > 7:
        note = "（备用在岗）"
    gc_fired_full = bool(head_before) and _first_head(full_agent, "fault-drill") != head_before
    p_full.append({"round": i, "model_calls": len(calls), "prompt_tokens": prompt,
                   "state_messages": msgs, "failed_attempts": fails,
                   "gc_fired": gc_fired_full})
    print(f"[全装] 第 {i:2d} 轮 | 调模型 {len(calls)} 次 | prompt {prompt:5d} tok | "
          f"state {prev_len:2d} → {msgs:2d} 条 | 失败尝试 {fails} 次{note}")
    prev_len = msgs

full_state = full_agent.get_state(
    {"configurable": {"thread_id": "fault-drill"}}).values["messages"]
fails_total = sum(1 for e in flog.events if not e["ok"])
print(f"\n12 轮跑完：state 收敛在 {len(full_state)} 条，"
      f"全装 agent 经历 {fails_total} 次失败尝试，任务零中断。")
print("稳定性画像：")
for b, f in zip(p_base, p_full):
    print(f"  第 {f['round']:2d} 轮 | 无GC裸跑 {b['state_messages']:2d} 条 → 全装 {f['state_messages']:2d} 条")
print("结论：垃圾回收管内存、重试管抖动、备用管趴窝、闸门管预算——")
print("每一类故障都在自己的层被消化，主流程只管干活。")

# ---------------------------------------------------------------------
# trace.json 存档
# ---------------------------------------------------------------------
trace = {
    "exp1_smoke": {"final": r1["messages"][-1].text[:120]},
    "exp2_breakeven": {
        "base_profile": p_base, "gc_profile": p_gc,
        "base_total_prompt": base_total, "gc_total_prompt": gc_total,
        "gc_events": gc_events, "breakeven_round": breakeven_round,
    },
    "exp3_fault_drill": {
        "profile": p_full, "model_attempts": flog.events,
        "state_messages_final": len(full_state),
        "failed_attempts_total": fails_total,
    },
}
(OUT / "trace.json").write_text(json.dumps(trace, ensure_ascii=False, indent=2), encoding="utf-8")
t_full.to_json(OUT / "trace_full_rounds.json")
print("\ntrace.json / trace_full_rounds.json 已存档")
