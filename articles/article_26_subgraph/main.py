"""第 26 篇：把 agent 当子图，装进一个更大的工作流。

单元四第四篇。把 create_agent 产物（一个 CompiledStateGraph）作为节点装进父 StateGraph：
  实验一  create_agent 产物就是图：拿它的节点清单和类型做证据；
  实验二  手搓父图：前置分类节点 + 条件边路由 + 子 agent 节点 + 后置确定性步骤，
          跑订单分支和闲聊分支，看消息怎么流；
  实验三  父图快照链：next 会在子 agent 节点停一步，子图内部消息一次性合并进父图；
  实验四  子图 checkpointer 作用域（关键反转）：子图自带 saver 却完全没被用，
          父图用单一 thread 统一管理所有 checkpoint。

取证走官方双通道（articles/_shared/common.py）：
  wrap_model_call 抓"真正发给模型的最终消息 + 模型返回的 tool_calls"；
  BaseTracer 抓每次 LLM 调用的 token_usage。

源码锚点（本机 langchain 1.6.0 / langgraph 1.3.3）：
  langchain/agents/factory.py:1025   create_agent 返回一个 CompiledStateGraph
  langgraph/graph/state.py           StateGraph.add_node 接受子图作为节点
  langgraph/pregel/main.py           子图节点作为 super-step 执行
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Annotated, TypedDict

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))

from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from articles._shared.common import TraceModelCalls, make_model  # noqa: E402


def hr(title: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


@tool
def lookup_order(order_id: str) -> str:
    """按订单号查订单状态。"""
    return f"订单 {order_id} 状态：已发货"


SYS = "你是客服助手，只说中文。查订单时调用 lookup_order 工具，回答简短。"


# 父图状态：消息走 add_messages 累加，另有分类与确定性步骤输出
class ParentState(TypedDict):
    messages: Annotated[list, add_messages]
    route: str
    category: str


def classify(state: ParentState) -> dict:
    text = str(state["messages"][-1].content)
    return {"category": "order" if "订单" in text else "general"}


def route_fn(state: ParentState) -> str:
    return "order_agent" if state["category"] == "order" else "general_agent"


def finalize(state: ParentState) -> dict:
    return {"route": f"done after {len(state['messages'])} messages"}


def build_sub(tracer, checkpointer=None):
    return create_agent(
        model=make_model(),
        system_prompt=SYS,
        tools=[lookup_order],
        checkpointer=checkpointer,
        middleware=[tracer.as_middleware()],
    )


def build_parent(sub_agent, parent_saver):
    b = StateGraph(ParentState)
    b.add_node("classify", classify)
    b.add_node("order_agent", sub_agent)
    b.add_node("general_agent", sub_agent)
    b.add_node("finalize", finalize)
    b.add_edge(START, "classify")
    b.add_conditional_edges(
        "classify", route_fn,
        {"order_agent": "order_agent", "general_agent": "general_agent"},
    )
    b.add_edge("order_agent", "finalize")
    b.add_edge("general_agent", "finalize")
    b.add_edge("finalize", END)
    return b.compile(checkpointer=parent_saver)


# =====================================================================
# 实验一：create_agent 的产物本身就是一张 CompiledStateGraph
# =====================================================================
hr("实验一：create_agent 的产物是一张图")
tracer = TraceModelCalls(label="subgraph·官方双通道")
sub = build_sub(tracer)
print(f"agent 类型          : {type(sub).__name__}")
print(f"有 invoke/get_state : {hasattr(sub, 'invoke')} / {hasattr(sub, 'get_state')}")
print(f"内部图节点          : {list(sub.get_graph().nodes.keys())}")
print("结论：它就是 CompiledStateGraph，能直接 add_node 塞进父图")

# =====================================================================
# 实验二：父图 = 分类 + 条件边 + 子 agent + 确定性收尾
# =====================================================================
hr("实验二：两条分支都真实走过")
parent_saver = InMemorySaver()
parent = build_parent(sub, parent_saver)
print(f"父图节点 : {list(parent.get_graph().nodes.keys())}")

# 订单分支
cfg_order = {"configurable": {"thread_id": "parent-order-26"},
             "callbacks": [tracer.as_callback()]}
out_order = parent.invoke(
    {"messages": [HumanMessage(content="帮我查订单 A100 的状态")]}, config=cfg_order
)
print("\n[订单分支]")
print(f"  category        : {out_order['category']}")
print(f"  route           : {out_order['route']}")
print(f"  消息序列        : {[(type(m).__name__, str(m.content)[:24]) for m in out_order['messages']]}")
order_msgs = [(type(m).__name__, str(m.content)[:200]) for m in out_order["messages"]]

# 闲聊分支
cfg_gen = {"configurable": {"thread_id": "parent-general-26"},
           "callbacks": [tracer.as_callback()]}
out_gen = parent.invoke(
    {"messages": [HumanMessage(content="今天天气不错")]}, config=cfg_gen
)
print("\n[闲聊分支]")
print(f"  category        : {out_gen['category']}")
print(f"  route           : {out_gen['route']}")
print(f"  消息序列        : {[(type(m).__name__, str(m.content)[:24]) for m in out_gen['messages']]}")
gen_msgs = [(type(m).__name__, str(m.content)[:200]) for m in out_gen["messages"]]

# =====================================================================
# 实验三：父图快照链——子 agent 节点在 next 里停一步
# =====================================================================
hr("实验三：父图快照链，子图节点占一个 super-step")
history = list(parent.get_state_history(cfg_order))
print(f"订单分支快照总数 : {len(history)}")
steps = []
for i, snap in enumerate(reversed(history)):
    n_msg = len(snap.values.get("messages", []))
    row = {
        "i": i,
        "next": list(snap.next),
        "messages": n_msg,
        "route": snap.values.get("route"),
        "category": snap.values.get("category"),
    }
    steps.append(row)
    print(f"  [{i}] next={row['next']}  msgs={n_msg}  "
          f"category={row['category']}  route={row['route']}")
sub_step = next((r for r in steps if r["next"] == ["order_agent"]), None)
print(f"子 agent 节点在快照里出现 : {sub_step is not None}  <- next=('order_agent',)")
before, after = steps[2]["messages"], steps[3]["messages"]
print(f"消息数跨越子图节点 : {before} -> {after}  (+{after - before}，子图内部消息一次性并入)")

# =====================================================================
# 实验四：子图 checkpointer 作用域（关键反转）
# =====================================================================
hr("实验四：子图自带 saver，却完全没被用到（关键反转）")
sub_saver = InMemorySaver()
parent_saver2 = InMemorySaver()
sub2 = build_sub(tracer, checkpointer=sub_saver)
parent2 = build_parent(sub2, parent_saver2)
cfg_shared = {"configurable": {"thread_id": "scope-thread-26"},
              "callbacks": [tracer.as_callback()]}
out_shared = parent2.invoke(
    {"messages": [HumanMessage(content="查订单 B200")]}, config=cfg_shared
)
print(f"父图完成            : {out_shared['route']}")
print(f"子图 checkpointer   : {type(sub2.checkpointer).__name__}")
print(f"父图 checkpointer   : {type(parent2.checkpointer).__name__}")
print(f"是同一个对象吗      : {sub2.checkpointer is parent2.checkpointer}")
sub_ns = [(ns, len(w)) for ns, w in sub_saver.storage.items()]
par_ns = [(ns, len(w)) for ns, w in parent_saver2.storage.items()]
print(f"子图 saver 命名空间 : {sub_ns}   <- 空：子图 saver 一次没写")
print(f"父图 saver 命名空间 : {par_ns}")
# 子图直接读同一 thread：读不到父图期间产生的消息
try:
    ss = sub2.get_state(cfg_shared)
    sub_direct_msgs = len(ss.values.get("messages", []))
    print(f"子图直接 get_state(thread_id) 消息数 : {sub_direct_msgs}  <- 读不到父图跑出的 4 条")
except Exception as exc:  # noqa: BLE001
    sub_direct_msgs = f"error: {type(exc).__name__}"
    print(f"子图直接 get_state 报错: {type(exc).__name__}: {str(exc)[:100]}")
print("结论：子图作为节点时由父图统一存快照；子图自己的 saver 是摆设，单独读它读不到东西")

# ---- 落盘 ----
payload = {
    "experiment_1": {
        "agent_type": type(sub).__name__,
        "has_invoke": hasattr(sub, "invoke"),
        "has_get_state": hasattr(sub, "get_state"),
        "internal_nodes": list(sub.get_graph().nodes.keys()),
    },
    "experiment_2": {
        "parent_nodes": list(parent.get_graph().nodes.keys()),
        "order": {"category": out_order["category"], "route": out_order["route"],
                  "messages": order_msgs},
        "general": {"category": out_gen["category"], "route": out_gen["route"],
                    "messages": gen_msgs},
    },
    "experiment_3": {
        "snapshot_count": len(history),
        "steps": steps,
        "sub_agent_step_found": sub_step is not None,
        "messages_before_sub": before,
        "messages_after_sub": after,
    },
    "experiment_4": {
        "route": out_shared["route"],
        "sub_checkpointer": type(sub2.checkpointer).__name__,
        "parent_checkpointer": type(parent2.checkpointer).__name__,
        "same_object": sub2.checkpointer is parent2.checkpointer,
        "sub_saver_namespaces": sub_ns,
        "parent_saver_namespaces": par_ns,
        "sub_direct_get_state_messages": sub_direct_msgs,
    },
    "trace_rounds": tracer.rounds,
    "token_usage": tracer.token_tracer.llm_calls,
}
(HERE / "trace.json").write_text(
    json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
)

tracer.print_report()
print("\n[OK] trace.json 已写入")
