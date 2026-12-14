"""第 27 篇（单元四收官实战）：重构任务崩在第 20 个文件，怎么从原地接着跑。

把第二季单元四 23-26 的能力装进一个真实的任务 agent：
  实验一  装配批处理图：scan → plan(子 agent 真实调 LLM 做迁移规划) →
          transform(循环处理 20 个文件) → delete_gate(危险操作确认) → finalize；
  实验二  跑到第 20 个文件故意抛错（模拟磁盘满），看断点状态，
          再用普通 invoke 从 next 续跑，证明前 19 个文件一次没重做；
  实验三  interrupt 确认：危险删除暂停，approve 才删，打印暂停值与恢复后状态；
  实验四  reject 走分支：拒绝删除不执行，文件进 kept 清单，流程继续；
  实验五  time travel：get_state_history 打印快照链，从旧 checkpoint 分叉；
  反转    崩溃恢复用普通 invoke 从 next 续跑，interrupt 暂停才用 Command(resume)——
          两种「接着跑」走的是两条完全不同的路。

取证走官方双通道（articles/_shared/common.py）：
  wrap_model_call 抓"真正发给模型的最终消息 + 系统提示 + tool_calls"；
  BaseTracer 抓每次 LLM 调用的 token_usage。

源码锚点（本机 langchain 1.6.0 / langgraph 1.3.3）：
  langgraph/pregel/main.py            invoke 从 checkpoint 的 next 续跑
  langgraph/types.py:976              interrupt 暂停值与 Command(resume=)
  langgraph/graph/state.py            StateGraph.add_node / add_conditional_edges
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import TypedDict

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))

from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from articles._shared.common import TraceModelCalls, make_model  # noqa: E402


def hr(title: str) -> None:
    print(f"\n{'=' * 72}\n{title}\n{'=' * 72}")


FILES = [f"src/mod_{i:02d}.py" for i in range(20)]

# 崩溃只发生一次：第一次到第 20 个文件时抛错，恢复后不再抛
CRASH = {"armed": True}


# ---------- 子 agent：迁移规划（真实调 LLM，走双通道 trace） ----------
@tool
def classify_migration(file: str) -> str:
    """判断一个文件需要的迁移策略。"""
    if "mod_1" in file or "mod_2" in file:
        return "rewrite+import"
    return "rewrite"


SYS = ("你是代码重构规划助手。用 classify_migration 工具判断每个文件的迁移策略，"
       "最后用一句话总结。只说中文，简短。")


# ---------- 任务图状态 ----------
class TaskState(TypedDict):
    files: list
    done: list
    current: int
    event: str
    decision: str
    kept: list
    deleted: list
    plog: list
    auto: bool
    plan: str


def scan(state: TaskState) -> dict:
    return {"files": list(FILES), "done": [], "current": 0,
            "event": "scanned", "kept": [], "deleted": [], "plog": [],
            "auto": state.get("auto", False), "plan": ""}


def build_planner(tracer: TraceModelCalls):
    return create_agent(
        model=make_model(),
        system_prompt=SYS,
        tools=[classify_migration],
        middleware=[tracer.as_middleware()],
    )


# ---------- 图节点 ----------
def delete_gate(state: TaskState) -> dict:
    victim = state["files"][state["current"] - 1] + ".old"
    if state.get("auto"):
        decision = {"type": "approve"}
    else:
        decision = interrupt({"victim": victim, "question": "确认删除旧文件？"})
    t = decision["type"] if isinstance(decision, dict) else decision
    if t == "approve":
        return {"decision": t, "deleted": state["deleted"] + [victim],
                "event": "deleted:" + victim}
    return {"decision": t, "kept": state["kept"] + [victim],
            "event": "kept:" + victim + "(rejected)"}


def route_after_transform(state: TaskState) -> str:
    if state["current"] >= len(state["files"]):
        return "finalize"
    if state["current"] % 5 == 0:
        return "delete_gate"
    return "transform"


def finalize(state: TaskState) -> dict:
    return {"event": "done"}


def build_graph(planner, tracer, saver):
    """装配批处理图。plan 节点内部调子 agent 做真实迁移规划。"""

    def plan(state: TaskState) -> dict:
        q = ("这批 20 个文件要从 old_sdk 迁到 new_sdk，"
             "先判断这 3 个文件的迁移策略："
             + "、".join(FILES[:3]) + "。只回答策略，不要推进任务。")
        res = planner.invoke(
            {"messages": [HumanMessage(content=q)]},
            config={"callbacks": [tracer.as_callback()]},
        )
        last = str(res["messages"][-1].content)
        return {"plan": last[:120], "event": "planned"}

    def transform(state: TaskState) -> dict:
        i = state["current"]
        f = state["files"][i]
        if i == 19 and CRASH["armed"]:
            CRASH["armed"] = False
            print(f"   [CRASH] 处理 {f} 抛 RuntimeError（模拟磁盘满）")
            raise RuntimeError(f"文件 {f} 写入失败：磁盘已满（模拟）")
        done = state["done"] + [f]
        plog = state["plog"] + ["transform:" + f]
        return {"done": done, "current": i + 1, "plog": plog,
                "event": "transformed:" + f}

    b = StateGraph(TaskState)
    b.add_node("scan", scan)
    b.add_node("plan", plan)
    b.add_node("transform", transform)
    b.add_node("delete_gate", delete_gate)
    b.add_node("finalize", finalize)
    b.add_edge(START, "scan")
    b.add_edge("scan", "plan")
    b.add_edge("plan", "transform")
    b.add_conditional_edges(
        "transform", route_after_transform,
        {"transform": "transform", "delete_gate": "delete_gate",
         "finalize": "finalize"},
    )
    b.add_edge("delete_gate", "transform")
    b.add_edge("finalize", END)
    return b.compile(checkpointer=saver)


# =====================================================================
# 实验一：装配
# =====================================================================
hr("实验一：装配批处理重构 agent")
tracer = TraceModelCalls(label="refactor-resume·官方双通道")
planner = build_planner(tracer)
saver = InMemorySaver()
graph = build_graph(planner, tracer, saver)
print(f"父图节点         : {list(graph.get_graph().nodes.keys())}")
print(f"planner 类型     : {type(planner).__name__}")
print("能力来源：23 checkpointer / 24 interrupt-resume / 25 拒绝分支 / 26 子 agent 节点")

# =====================================================================
# 实验二：崩溃与恢复（核心反转）
# =====================================================================
hr("实验二：崩在第 20 个文件，从原地接着跑")
cfg_crash = {"configurable": {"thread_id": "refactor-crash-27"}}
try:
    first = graph.invoke({"auto": True}, config=cfg_crash)
    print(f"首次 invoke 返回 : event={first['event']}")
except RuntimeError as e:
    print(f"首次 invoke 抛出 : RuntimeError: {e}")

snap = graph.get_state(cfg_crash)
print(f"崩溃断点          : current={snap.values['current']} "
      f"done={len(snap.values['done'])} event={snap.values['event']}")
print(f"崩溃断点 next     : {snap.next}")
print(f"崩溃时 plan 摘要  : {snap.values['plan']}")

print("\n恢复：普通 invoke（不带 Command），图从 next 续跑……")
resumed = graph.invoke(None, config=cfg_crash)
snap2 = graph.get_state(cfg_crash)
plog = snap2.values["plog"]
print(f"恢复后            : current={snap2.values['current']} "
      f"done={len(snap2.values['done'])} event={snap2.values['event']}")
print(f"处理日志          : 共 {len(plog)} 条，唯一 {len(set(plog))} 条")
print(f"前 19 个是否重做  : {snap2.values['done'][:19] == FILES[:19]} "
      f"（done 列表前缀 == 原始 20 文件的前 19 个）")
print("反转：崩溃恢复用的是普通 invoke 从 next 续跑，不是 Command(resume)")

# =====================================================================
# 实验三：interrupt 确认（危险删除）
# =====================================================================
hr("实验三：危险删除前 interrupt，approve 才执行")
saver_a = InMemorySaver()
graph_a = build_graph(planner, tracer, saver_a)
cfg_a = {"configurable": {"thread_id": "refactor-approve-27"}}
out_a = graph_a.invoke({"auto": False}, config=cfg_a)
print(f"返回含 __interrupt__ : {'__interrupt__' in out_a}")
iv = out_a.get("__interrupt__")
if iv:
    print(f"暂停值              : {iv[0].value}")
sa = graph_a.get_state(cfg_a)
print(f"暂停时状态          : current={sa.values['current']} next={sa.next}")
print(f"暂停时 deleted/kept : {len(sa.values['deleted'])} / {len(sa.values['kept'])}")

# 连续 approve 直到跑完
rounds_a = 0
while "__interrupt__" in out_a:
    out_a = graph_a.invoke(Command(resume={"type": "approve"}), config=cfg_a)
    rounds_a += 1
sa = graph_a.get_state(cfg_a)
print(f"approve {rounds_a} 次后 : event={sa.values['event']} "
      f"deleted={len(sa.values['deleted'])} kept={len(sa.values['kept'])}")
print(f"删除的旧文件        : {sa.values['deleted']}")

# =====================================================================
# 实验四：reject 走分支
# =====================================================================
hr("实验四：reject 不删文件，走 kept 分支")
saver_r = InMemorySaver()
graph_r = build_graph(planner, tracer, saver_r)
cfg_r = {"configurable": {"thread_id": "refactor-reject-27"}}
out_r = graph_r.invoke({"auto": False}, config=cfg_r)
print(f"返回含 __interrupt__ : {'__interrupt__' in out_r}")
rounds_r = 0
while "__interrupt__" in out_r:
    out_r = graph_r.invoke(Command(resume={"type": "reject"}), config=cfg_r)
    rounds_r += 1
sr = graph_r.get_state(cfg_r)
print(f"reject {rounds_r} 次后  : event={sr.values['event']} "
      f"deleted={len(sr.values['deleted'])} kept={len(sr.values['kept'])}")
print(f"保留的旧文件        : {sr.values['kept']}")
print(f"工具执行日志(删除)  : {sr.values['deleted']} —— reject 分支一次都没删")

# =====================================================================
# 实验五：time travel
# =====================================================================
hr("实验五：time travel 回看快照链，从旧 checkpoint 分叉")
hist = list(graph_a.get_state_history(cfg_a))
print(f"approve 线程快照数  : {len(hist)}")
for i, h in enumerate(hist[:7]):
    print(f"  [{i}] next={h.next} current={h.values.get('current')} "
          f"done={len(h.values.get('done', []))} event={h.values.get('event')}")
old = hist[4]
old_id = old.config["configurable"]["checkpoint_id"]
print(f"取第 4 份快照 checkpoint_id={old_id}（当时的 event={old.values.get('event')}）")

# 从旧快照读到的是历史状态，不是最新状态
print(f"旧快照 current={old.values.get('current')} "
      f"done={len(old.values.get('done', []))} —— 与最新 {len(sa.values['done'])} 不同")
print("结论：回退不是撤销，旧快照仍完整可读；换 checkpoint_id 就从那个点分叉")

# =====================================================================
# trace 落盘
# =====================================================================
payload = {
    "article": 27,
    "label": tracer.label,
    "trace_rounds": tracer.rounds,
    "token_usage": tracer.token_tracer.llm_calls,
    "evidence": {
        "crash_breakpoint": {"current": snap.values["current"],
                             "done": len(snap.values["done"]), "next": list(snap.next)},
        "resume": {"current": snap2.values["current"], "done": len(snap2.values["done"]),
                   "plog_total": len(plog), "plog_unique": len(set(plog))},
        "approve": {"deleted": len(sa.values["deleted"]), "kept": len(sa.values["kept"])},
        "reject": {"deleted": len(sr.values["deleted"]), "kept": len(sr.values["kept"])},
        "snapshots": len(hist),
    },
}
(HERE / "trace.json").write_text(
    json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
)
tracer.print_report()
print("\n[OK] trace.json 已写入")
