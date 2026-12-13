"""第 23 篇：重开还记得、回到上一步，靠的都是同一套状态快照。

单元四开篇。把「跨调用恢复」和「time travel」拆开取证：
  实验一  同一个 thread 连跑 4 轮，checkpointer 把每轮消息 append 进快照；
  实验二  重建一个全新 agent 实例，只共享同一个 saver，仍能读回历史并接着答；
  实验三  get_state_history 列出快照链，打印 checkpoint_id / step / parent；
  实验四  从旧 checkpoint 分支重放——不是撤销，是分叉；旧分支还在。

取证走官方双通道（articles/_shared/common.py）：
  wrap_model_call 抓「真正发给模型的最终消息」；
  BaseTracer 抓每次 LLM 调用的 token_usage。

源码锚点（本机 langchain 1.6.0 / langgraph 1.3.3）：
  langchain/agents/factory.py:1025    create_agent 把 checkpointer 传给 graph.compile
  langgraph/checkpoint/memory/__init__.py:430  InMemorySaver.put 写快照
  langgraph/checkpoint/memory/__init__.py:459  以 (thread_id, ns, checkpoint_id) 存
  langgraph/pregel/main.py:1530       get_state_history 枚举快照
  langgraph/pregel/main.py:1564       底层走 checkpointer.list()
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))

from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver

from articles._shared.common import TraceModelCalls, make_model  # noqa: E402

THREAD = "ticket-thread-23"
SYSTEM = (
    "你是工单值班助手。回答简短、只用中文。"
    "用户问工单事实时调用 lookup_ticket；用户问刚才说过什么时，直接用对话历史回答，不要调用工具。"
)


def hr(title: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


@tool
def lookup_ticket(ticket_id: str) -> str:
    """按工单号查根因与处置动作。"""
    return (
        f"工单 {ticket_id}：根因是磁盘写满；处置是先扩容 200G，再重启 worker；"
        "关联变更单 CHG-08842。"
    )


def build_agent(saver: InMemorySaver, tracer: TraceModelCalls):
    """每次调用都造一个新 agent 实例——模拟进程重启后重新装配。"""
    return create_agent(
        model=make_model(),
        system_prompt=SYSTEM,
        tools=[lookup_ticket],
        checkpointer=saver,
        middleware=[tracer.as_middleware()],
    )


def invoke_cfg(tracer: TraceModelCalls) -> dict:
    return {
        "configurable": {"thread_id": THREAD},
        "callbacks": [tracer.as_callback()],
    }


def plain_cfg(checkpoint_id: str | None = None) -> dict:
    cfg = {"configurable": {"thread_id": THREAD}}
    if checkpoint_id:
        cfg["configurable"]["checkpoint_id"] = checkpoint_id
    return cfg


def cid(snapshot) -> str:
    return snapshot.config["configurable"]["checkpoint_id"]


def step(snapshot) -> int:
    return int((snapshot.metadata or {}).get("step") or 0)


def last_text(snapshot) -> str:
    msgs = snapshot.values.get("messages") or []
    if not msgs:
        return ""
    c = getattr(msgs[-1], "content", "")
    return str(c).replace("\n", " ")[:46]


def last_token(tracer: TraceModelCalls) -> dict:
    calls = tracer.token_tracer.llm_calls
    return calls[-1] if calls else {}


saver = InMemorySaver()
main_tracer = TraceModelCalls(label="主分支·官方双通道")
agent = build_agent(saver, main_tracer)

# ---------------------------------------------------------------------
# 实验一：同一个 thread 连跑 4 轮
# ---------------------------------------------------------------------
hr("实验一：同一个 thread 连跑 4 轮，快照 append-only 增长")
TURNS = [
    "查一下 INC-101，发生了什么？",
    "刚才那个工单的根因是什么？一句话。",
    "记下处理方式：先扩容 200G，再重启 worker。",
    "我刚才记的处理方式是什么？",
]
turn_snapshots = []
for i, q in enumerate(TURNS, 1):
    r = agent.invoke({"messages": [HumanMessage(content=q)]}, config=invoke_cfg(main_tracer))
    snap = agent.get_state(plain_cfg())
    turn_snapshots.append(snap)
    tok = last_token(main_tracer)
    sent = main_tracer.rounds[-1]["sent"]["message_count"]
    print(
        f"第 {i} 轮 | 问：{q}\n"
        f"       | step={step(snap):>2} 快照消息={len(snap.values.get('messages') or []):>2} 条 "
        f"| 发模型={sent:>2} 条 | prompt={tok.get('prompt_tokens')} tok\n"
        f"       | checkpoint_id={cid(snap)}\n"
        f"       | 答：{str(r['messages'][-1].content)[:70]}"
    )

# ---------------------------------------------------------------------
# 实验二：重建 agent 实例，模拟「关掉重开」
# ---------------------------------------------------------------------
hr("实验二：新建一个 agent 实例，只共享 saver，还能接着聊")
agent2 = build_agent(saver, main_tracer)
before = agent2.get_state(plain_cfg())
print(
    f"新实例 get_state：step={step(before)} "
    f"消息={len(before.values.get('messages') or [])} 条 "
    f"checkpoint_id={cid(before)}"
)
round_mark = len(main_tracer.rounds)
r2 = agent2.invoke(
    {"messages": [HumanMessage(content="不用改，照刚才记的再复述一遍。")]},
    config=invoke_cfg(main_tracer),
)
after = agent2.get_state(plain_cfg())
print(f"续问答：{str(r2['messages'][-1].content)[:90]}")
print(
    f"续问后：step={step(after)} 消息={len(after.values.get('messages') or [])} 条 "
    f"| 发模型={main_tracer.rounds[round_mark]['sent']['message_count']} 条 "
    f"| prompt={last_token(main_tracer).get('prompt_tokens')} tok"
)

# ---------------------------------------------------------------------
# 实验三：get_state_history 列出快照链
# ---------------------------------------------------------------------
hr("实验三：get_state_history 列出的不是日志，是快照链")
history = list(agent2.get_state_history(plain_cfg()))
print(f"当前 thread 共 {len(history)} 个快照（get_state_history 倒序返回）")
checkpoints = []
for s in history[:10]:
    rec = {
        "step": step(s),
        "checkpoint_id": cid(s),
        "parent": (s.parent_config or {}).get("configurable", {}).get("checkpoint_id"),
        "source": s.metadata.get("source"),
        "messages": len(s.values.get("messages") or []),
        "next": list(s.next or []),
        "last": last_text(s),
    }
    checkpoints.append(rec)
    print(
        f"step={step(s):>2} | id={cid(s)[:12]}… | parent={(rec['parent'] or '—')[:12]}… "
        f"| source={rec['source']} | 消息={rec['messages']:>2} 条 | 末条={rec['last']!r}"
    )

raw_ids = []
for ns, records in saver.storage[THREAD].items():
    raw_ids.extend(records.keys())
    print(f"InMemorySaver.storage 命名空间={ns!r}，快照 {len(records)} 个")
print("前 3 个原始 checkpoint_id：")
for x in raw_ids[:3]:
    print(f"  {x}")

# ---------------------------------------------------------------------
# 实验四：从旧 checkpoint 分叉
# ---------------------------------------------------------------------
hr("实验四：从第 2 轮快照分叉——不是撤销，是另起一条分支")
branch_id = cid(turn_snapshots[1])
print(f"选取第 2 轮结束时的 checkpoint_id={branch_id}")
branch_tracer = TraceModelCalls(label="分支·官方双通道")
branch_agent = build_agent(saver, branch_tracer)
rb = branch_agent.invoke(
    {
        "messages": [
            HumanMessage(content="换个方案：先回滚到上一个稳定版本，再观察半小时。")
        ]
    },
    config={
        "configurable": {"thread_id": THREAD, "checkpoint_id": branch_id},
        "callbacks": [branch_tracer.as_callback()],
    },
)
branch_sent = branch_tracer.rounds[0]["sent"]["message_count"]
branch_tok = last_token(branch_tracer)
print(
    f"分支回答：{str(rb['messages'][-1].content)[:90]}\n"
    f"分支首轮发模型={branch_sent} 条 | prompt={branch_tok.get('prompt_tokens')} tok "
    f"| 分叉父 checkpoint={branch_id[:12]}…"
)

orig_snap = branch_agent.get_state(plain_cfg(cid(turn_snapshots[3])))
branch_head = branch_agent.get_state(plain_cfg())
print(
    f"原第 4 轮快照仍可读：id={cid(orig_snap)} step={step(orig_snap)} "
    f"末条={last_text(orig_snap)!r}"
)
print(
    f"新分支头：id={cid(branch_head)} step={step(branch_head)} "
    f"末条={last_text(branch_head)!r}"
)
print(
    f"对照：续问（最新上下文）发模型={main_tracer.rounds[round_mark]['sent']['message_count']} 条，"
    f"分支回退（旧上下文）发模型={branch_sent} 条。"
)

payload = {
    "thread_id": THREAD,
    "main_rounds": main_tracer.rounds,
    "main_tokens": main_tracer.token_tracer.llm_calls,
    "branch_rounds": branch_tracer.rounds,
    "branch_tokens": branch_tracer.token_tracer.llm_calls,
    "checkpoints": checkpoints,
    "raw_checkpoint_ids": raw_ids[:20],
}
(HERE / "trace.json").write_text(
    json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
)
print(f"\ntrace.json 已写入：{HERE / 'trace.json'}")
