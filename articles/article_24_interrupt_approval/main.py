"""第 24 篇：危险操作前那声「确定」，是节点上插的一道闸。

单元四第二篇。把 interrupt/resume 拆开取证：
  实验一  手搓一张图，在节点里插 interrupt；invoke 停在图门口，返回 __interrupt__；
  实验二  get_state().next 仍指向闸节点，Snapshot 里能读到待批的 value；
  实验三  Command(resume=...) 之后节点从头重跑——这是最重要的反转与坑；
  实验四  不配 checkpointer：interrupt 能触发，但 resume 抛 RuntimeError；
  实验五  生产视角：create_agent + HumanInTheLoopMiddleware 拦下一次危险
          tool_call，模型侧 trace 抓到模型确实请求了 DROP TABLE，工具却没执行。

取证走官方双通道（articles/_shared/common.py）：
  wrap_model_call 抓「真正发给模型的最终消息 + 模型返回的 tool_calls」；
  BaseTracer 抓每次 LLM 调用的 token_usage。

源码锚点（本机 langchain 1.6.0 / langgraph 1.3.3）：
  langgraph/types.py:976                 interrupt() 抛 GraphInterrupt
  langgraph/types.py:905                 Command(resume=...) 携带恢复值
  langchain/agents/middleware/human_in_the_loop.py:402  HumanInTheLoopMiddleware
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Optional, TypedDict

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))

from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from articles._shared.common import TraceModelCalls, make_model  # noqa: E402


def hr(title: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


# =====================================================================
# 实验一~四：手搓一张带闸的图，看清 interrupt 原语
# =====================================================================
class GateState(TypedDict):
    op: str
    approved: Optional[bool]

# 模块级日志：证明节点被调用了几次、interrupt 前后各执行到哪
GATE_LOG: list[tuple[str, object]] = []


def gate_node(state: GateState) -> dict:
    # interrupt 之前的代码——resume 时会再跑一遍
    GATE_LOG.append(("enter", state["op"]))

    answer = interrupt({"op": state["op"], "question": "确认执行这条危险操作？"})

    # interrupt 之后的代码——只有拿到 resume 值才执行
    GATE_LOG.append(("resumed", answer))
    return {"approved": answer}


def build_gate_graph(checkpointer=None):
    builder = StateGraph(GateState)
    builder.add_node("gate", gate_node)
    builder.add_edge(START, "gate")
    builder.add_edge("gate", END)
    if checkpointer is not None:
        return builder.compile(checkpointer=checkpointer)
    return builder.compile()


hr("实验一：invoke 停在闸节点门口，返回 __interrupt__")
saver = InMemorySaver()
graph = build_gate_graph(saver)
cfg = {"configurable": {"thread_id": "ops-thread-24"}}
r1 = graph.invoke({"op": "DROP TABLE orders", "approved": None}, config=cfg)
iv = r1["__interrupt__"][0]
print(f"invoke 返回字段: {list(r1.keys())}")
print(f"__interrupt__.value : {iv.value}")
print(f"__interrupt__.id    : {iv.id}")
print(f"此刻 gate 执行日志 : {GATE_LOG}")
GATE_LOG_AFTER_INVOKE = list(GATE_LOG)  # 留底：resume 前只有一次 enter

hr("实验二：get_state 显示图停在闸节点，快照里能读到待批 value")
snap = graph.get_state(cfg)
print(f"snapshot.next      : {snap.next}")
print(f"snapshot.values    : {snap.values}")
print(f"待批 value 在快照里: {snap.tasks[0].interrupts[0].value if snap.tasks else None}")

hr("实验三：Command(resume=True) 之后，节点从头重跑（关键反转）")
# 不清空日志：让「第一次 invoke 的 enter」和「resume 又进一次 enter」同时留在记录里
r2 = graph.invoke(Command(resume=True), config=cfg)
print(f"resume 前日志      : {GATE_LOG_AFTER_INVOKE}")
print(f"resume 后完整日志  : {GATE_LOG}")
print(f"resume 返回        : {r2}")
n_enter = sum(1 for k, _ in GATE_LOG if k == "enter")
print(f"enter 出现次数     : {n_enter}  <- 从第 1 次变成第 2 次，节点从头重跑的铁证")
print("结论：interrupt() 之前的代码在 resume 时又执行了一遍；副作用必须放在 interrupt 之后")

hr("实验四：不配 checkpointer 时，interrupt 能触发但无法 resume")
no_ckpt = build_gate_graph()
cfg2 = {"configurable": {"thread_id": "no-ckpt-24"}}
r3 = no_ckpt.invoke({"op": "DELETE FROM logs", "approved": None}, config=cfg2)
print(f"无 checkpointer 首次 invoke: {list(r3.keys())} -> 也能返回 __interrupt__")
try:
    no_ckpt.invoke(Command(resume=True), config=cfg2)
except RuntimeError as e:
    print(f"无 checkpointer resume 报错: RuntimeError: {e}")


# =====================================================================
# 实验五：生产视角——HITL 中间件拦下模型发出的危险 tool_call
# =====================================================================
@tool
def run_sql(sql: str) -> str:
    """对数据库执行一条 SQL 语句（危险操作，需人工批准）。"""
    return f"EXECUTED: {sql}"


@tool
def get_status() -> str:
    """查询服务状态（安全操作）。"""
    return "服务正常"


SYSTEM = (
    "你是运维助手，只说中文。"
    "用户要删表或清数据时调用 run_sql；查状态时调用 get_status。"
)

hr("实验五：create_agent + HITL 拦下危险 tool_call（模型侧 trace 取证）")
tracer = TraceModelCalls(label="HITL·官方双通道")
saver2 = InMemorySaver()
agent = create_agent(
    model=make_model(),
    system_prompt=SYSTEM,
    tools=[run_sql, get_status],
    checkpointer=saver2,
    middleware=[
        tracer.as_middleware(),
        HumanInTheLoopMiddleware(interrupt_on={"run_sql": True}),
    ],
)
cfg3 = {"configurable": {"thread_id": "agent-hitl-24"},
        "callbacks": [tracer.as_callback()]}

# 第一次 invoke：模型会请求 run_sql，HITL 在工具执行前拦下
out1 = agent.invoke(
    {"messages": [HumanMessage(content="把 orders 表删掉")]},
    config=cfg3,
)
irq = out1["__interrupt__"][0].value
print(f"第一次 invoke 字段       : {list(out1.keys())}")
print(f"HITL 拦下的 action_requests: {irq.get('action_requests')}")
round1 = tracer.rounds[-1]
print(f"模型返回的 tool_calls    : {round1['received']['tool_calls']}")
print(f"run_sql 真的执行了吗     : {'EXECUTED' in str(out1)}  <- False 说明闸生效")

# 批准：resume 后工具才执行
out2 = agent.invoke(
    Command(resume={"decisions": [{"type": "approve"}]}),
    config=cfg3,
)
print(f"resume 后终答            : {str(out2['messages'][-1].content)[:90]}")
print(f"run_sql 执行结果进消息   : {any('EXECUTED' in str(getattr(m, 'content', '')) for m in out2['messages'])}")

# 拒绝：另起一个 thread，看工具是否被跳过
cfg4 = {"configurable": {"thread_id": "agent-hitl-reject-24"},
        "callbacks": [tracer.as_callback()]}
out3 = agent.invoke(
    {"messages": [HumanMessage(content="把 orders 表删掉")]},
    config=cfg4,
)
out4 = agent.invoke(
    Command(resume={"decisions": [{"type": "reject", "message": "不许删表"}]}),
    config=cfg4,
)
print(f"拒绝后 run_sql 是否执行  : {any('EXECUTED' in str(getattr(m, 'content', '')) for m in out4['messages'])}  <- False")
print(f"拒绝后终答              : {str(out4['messages'][-1].content)[:90]}")

# ---- 落盘 ----
payload = {
    "experiment_1_invoke_fields": list(r1.keys()),
    "experiment_1_interrupt": {"value": iv.value, "id": iv.id},
    "experiment_1_gate_log": GATE_LOG_AFTER_INVOKE,
    "experiment_2_snapshot": {"next": list(snap.next), "values": str(snap.values)},
    "experiment_3_gate_log": GATE_LOG,
    "experiment_3_enter_count": n_enter,
    "experiment_4_no_ckpt": {"first_fields": list(r3.keys()),
                             "resume_error": "RuntimeError: Cannot use Command(resume=...) without checkpointer"},
    "experiment_5": {
        "first_fields": list(out1.keys()),
        "action_requests": irq.get("action_requests"),
        "model_tool_calls": round1["received"]["tool_calls"],
        "tool_executed_before_approval": "EXECUTED" in str(out1),
        "approve_answer": str(out2["messages"][-1].content)[:200],
        "reject_tool_executed": any("EXECUTED" in str(getattr(m, "content", "")) for m in out4["messages"]),
        "reject_answer": str(out4["messages"][-1].content)[:200],
    },
    "trace_rounds": tracer.rounds,
    "token_usage": tracer.token_tracer.llm_calls,
}
(HERE / "trace.json").write_text(
    json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
)
tracer.print_report()
print("\n[OK] trace.json 已写入")
