"""第 25 篇：审批 / 编辑 / 拒绝三种决策，怎么在 agent 里落地。

单元四第三篇。把 HumanInTheLoopMiddleware 的三种决策拆开取证：
  实验一  approve：模型请求什么参数，工具就按什么参数执行；
  实验二  edit：审核人把 999 改成 100，AI 消息里模型原始调用仍是 999，
          但 wrap_tool_call 在执行时替换成 100——模型最后自己发现了这件事；
  实验三  reject：工具一次都没执行，人工塞一条 status=error 的 ToolMessage
          把拒绝理由回喂给模型；
  实验四  allowed_decisions 限制：只给 approve/reject 的工具传 edit 会抛 ValueError。

取证走官方双通道（articles/_shared/common.py）：
  wrap_model_call 抓"真正发给模型的最终消息 + 模型返回的 tool_calls"；
  BaseTracer 抓每次 LLM 调用的 token_usage。

源码锚点（本机 langchain 1.6.0 / langgraph 1.3.3）：
  langchain/agents/middleware/human_in_the_loop.py:402  HumanInTheLoopMiddleware
  human_in_the_loop.py:644    after_model 里 interrupt(hitl_request) 暂停
  human_in_the_loop.py:663    decisions 按位置匹配 action_requests
  human_in_the_loop.py:620    _process_decision：approve/edit/reject 分流
  human_in_the_loop.py:1016   wrap_tool_call 在工具执行时替换 edited_action
  human_in_the_loop.py:268    _answer_message：reject 造 status=error 的 ToolMessage
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))

from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from articles._shared.common import TraceModelCalls, make_model  # noqa: E402


def hr(title: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


# 模块级日志：工具真正被执行时记录参数，用来证明 edit 到底执行了什么
EXECUTED: list[dict] = []


@tool
def refund_order(order_id: str, amount: int) -> str:
    """为客户订单退款，amount 为退款金额（元）。"""
    EXECUTED.append({"order_id": order_id, "amount": amount})
    return f"REFUNDED order={order_id} amount={amount}"


SYSTEM = "你是客服助手，只说中文。用户要求退款时必须调用 refund_order 工具。"


def build_agent(middleware_hitl, tracer):
    return create_agent(
        model=make_model(),
        system_prompt=SYSTEM,
        tools=[refund_order],
        checkpointer=InMemorySaver(),
        middleware=[tracer.as_middleware(), middleware_hitl],
    )


def invoke_with_interrupt(agent, tracer, thread_id: str, text: str):
    cfg = {"configurable": {"thread_id": thread_id}, "callbacks": [tracer.as_callback()]}
    out = agent.invoke({"messages": [HumanMessage(content=text)]}, config=cfg)
    irq = out["__interrupt__"][0].value
    return out, cfg, irq


def tool_messages(out):
    return [m for m in out["messages"] if isinstance(m, ToolMessage)]


# =====================================================================
# 实验一：approve —— 模型请求什么，工具就执行什么
# =====================================================================
hr("实验一：approve，原样批准")
tracer = TraceModelCalls(label="HITL·三种决策·官方双通道")
agent = build_agent(HumanInTheLoopMiddleware(interrupt_on={"refund_order": True}), tracer)

out1, cfg1, irq1 = invoke_with_interrupt(
    agent, tracer, "decision-approve-25", "订单 A100 客户要退款 999 元，请办理"
)
print(f"首次 invoke 字段        : {list(out1.keys())}")
print(f"拦下的 action_requests  : {irq1['action_requests']}")
req_tc = tracer.rounds[-1]["received"]["tool_calls"]
print(f"模型返回的 tool_calls   : {req_tc}")
print(f"工具已执行？            : {list(EXECUTED)}  <- 空，说明闸在工具执行前")

EXECUTED.clear()
out2 = agent.invoke(
    Command(resume={"decisions": [{"type": "approve"}]}), config=cfg1
)
tm2 = tool_messages(out2)[-1]
print(f"恢复后工具执行参数      : {list(EXECUTED)}")
print(f"ToolMessage status      : {tm2.status!r} / {str(tm2.content)[:80]!r}")
approve_executed = list(EXECUTED)
approve_answer = str(out2["messages"][-1].content)[:200]

# =====================================================================
# 实验二：edit —— 审核人改参数，执行时才替换（关键反转）
# =====================================================================
hr("实验二：edit，审核人把 999 改成 100")
out3, cfg3, irq3 = invoke_with_interrupt(
    agent, tracer, "decision-edit-25", "订单 B200 客户要退款 999 元，请办理"
)
print(f"拦下的 action_requests  : {irq3['action_requests']}")

EXECUTED.clear()
out4 = agent.invoke(
    Command(
        resume={
            "decisions": [
                {
                    "type": "edit",
                    "edited_action": {
                        "name": "refund_order",
                        "args": {"order_id": "B200", "amount": 100},
                    },
                }
            ]
        }
    ),
    config=cfg3,
)
tm4 = tool_messages(out4)[-1]
ai_calls4 = [
    tc
    for m in out4["messages"]
    if hasattr(m, "tool_calls")
    for tc in (m.tool_calls or [])
]
print(f"AI 消息里的 tool_calls  : {ai_calls4}  <- 仍是模型的 999")
print(f"工具真实执行参数        : {list(EXECUTED)}  <- 却是审核人的 100")
print(f"ToolMessage 开头        : {str(tm4.content)[:180]!r}")
edit_answer = str(out4["messages"][-1].content)[:300]
print(f"模型终答（发现了矛盾）  : {edit_answer}")
edit_executed = list(EXECUTED)

# =====================================================================
# 实验三：reject —— 工具不执行，人工 ToolMessage 回喂拒绝理由
# =====================================================================
hr("实验三：reject，工具一次都不执行")
out5, cfg5, irq5 = invoke_with_interrupt(
    agent, tracer, "decision-reject-25", "订单 C300 客户要退款 999 元，请办理"
)
print(f"拦下的 action_requests  : {irq5['action_requests']}")

EXECUTED.clear()
out6 = agent.invoke(
    Command(
        resume={
            "decisions": [
                {"type": "reject", "message": "金额过大，需主管复核"}
            ]
        }
    ),
    config=cfg5,
)
tm6 = tool_messages(out6)[-1]
print(f"工具真实执行参数        : {list(EXECUTED)}  <- 空，工具没跑")
print(f"ToolMessage status      : {tm6.status!r}")
print(f"ToolMessage content     : {str(tm6.content)!r}")
reject_answer = str(out6["messages"][-1].content)[:200]
print(f"模型终答                : {reject_answer}")
reject_executed = list(EXECUTED)

# =====================================================================
# 实验四：allowed_decisions —— 配置限制了能选哪些决策
# =====================================================================
hr("实验四：allowed_decisions 限制")
agent_limited = build_agent(
    HumanInTheLoopMiddleware(
        interrupt_on={"refund_order": {"allowed_decisions": ["approve", "reject"]}}
    ),
    tracer,
)
out7, cfg7, irq7 = invoke_with_interrupt(
    agent_limited, tracer, "decision-limit-25", "订单 D400 退款 50 元"
)
print(f"review_configs          : {irq7['review_configs']}")
limit_error = ""
try:
    agent_limited.invoke(
        Command(
            resume={
                "decisions": [
                    {
                        "type": "edit",
                        "edited_action": {
                            "name": "refund_order",
                            "args": {"order_id": "D400", "amount": 1},
                        },
                    }
                ]
            }
        ),
        config=cfg7,
    )
    limit_error = "未报错（意外）"
except Exception as exc:  # noqa: BLE001
    limit_error = f"{type(exc).__name__}: {exc}"
print(f"传 edit 的结果          : {limit_error[:200]}")

# ---- 落盘 ----
payload = {
    "approve": {
        "action_requests": irq1["action_requests"],
        "model_tool_calls": req_tc,
        "executed_before_resume": [],
        "executed_after_resume": approve_executed,
        "tool_message": {"status": tm2.status, "content": str(tm2.content)[:300]},
        "final_answer": approve_answer,
    },
    "edit": {
        "action_requests": irq3["action_requests"],
        "ai_message_tool_calls_after_resume": ai_calls4,
        "executed": edit_executed,
        "tool_message_head": str(tm4.content)[:300],
        "final_answer": edit_answer,
    },
    "reject": {
        "action_requests": irq5["action_requests"],
        "executed": reject_executed,
        "tool_message": {"status": tm6.status, "content": str(tm6.content)},
        "final_answer": reject_answer,
    },
    "allowed_decisions": {
        "review_configs": irq7["review_configs"],
        "edit_error": limit_error[:400],
    },
    "trace_rounds": tracer.rounds,
    "token_usage": tracer.token_tracer.llm_calls,
}
(HERE / "trace.json").write_text(
    json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
)

tracer.print_report()
print("\n[OK] trace.json 已写入")
