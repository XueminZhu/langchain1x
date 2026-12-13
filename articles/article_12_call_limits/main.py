"""第二季第 12 篇：三层调用上限——ModelCallLimit / ToolCallLimit / recursion_limit。

五个实验：
1. ModelCallLimitMiddleware(run_limit=2, end)：真模型串行任务第 3 次模型调用前被拦，
   终态是一条注入的 AIMessage；取证：它没有 token 用量，不是模型说的
2. thread_limit 跨 invoke 累计 + exit_behavior="error" 抛 ModelCallLimitExceededError
3. ToolCallLimitMiddleware(exit_behavior="continue")：拦得住工具拦不住循环，
   agent 继续烧，最后靠 recursion_limit 强杀（GraphRecursionError）
4. ToolCallLimitMiddleware(exit_behavior="end")：并行批次单批连坐——
   超限的 call 拿 error ToolMessage，同批没超限的也执行不了，各拿各的解释
5. recursion_limit 计数单位是 super-step 而不是对话轮数；
   create_agent 默认 9999 步（factory.py:1902），生产必须自己调低
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from langchain.agents import create_agent
from langchain.agents.middleware import (
    ModelCallLimitMiddleware,
    ToolCallLimitMiddleware,
)
from langchain.agents.middleware.model_call_limit import ModelCallLimitExceededError
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphRecursionError

from articles._shared.common import TraceModelCalls, make_model

HERE = Path(__file__).parent


def section(title: str):
    print()
    print("=" * 62)
    print(title)
    print("=" * 62)


T0 = time.monotonic()


def stamp() -> str:
    return f"t+{time.monotonic() - T0:.2f}s"


def hr(title: str) -> None:
    print(f"\n{'-' * 46}\n{title}\n{'-' * 46}")


# =====================================================================
# 工具与自造模型
# =====================================================================
@tool
def query_order(order_id: str) -> str:
    """按订单号查询订单信息，返回收件人手机号。"""
    return f"订单 {order_id}：收件人王小明，手机 13800138000。"


@tool
def query_member(phone: str) -> str:
    """按手机号查询会员信息。参数 phone 必须来自订单查询的真实返回。"""
    return f"手机号 {phone} 的会员等级：黄金会员，2020 年注册。"


@tool
def search(q: str) -> str:
    """搜索资料，返回一条结果。"""
    return f"关于「{q}」的搜索结果：模拟数据一条。"


class LoopModel(ChatOpenAI):
    """自造模型：每一次都要求调 search，永不收尾——模拟失控 agent。"""

    calls: int = 0

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.calls += 1
        n = self.calls
        msg = AIMessage(
            content="",
            tool_calls=[
                {"name": "search", "args": {"q": f"第{n}轮查询"}, "id": f"call_{n:02d}", "type": "tool_call"}
            ],
        )
        return ChatResult(generations=[ChatGeneration(message=msg)])


class ParallelModel(ChatOpenAI):
    """自造模型：第 1、2 轮各发一个 tool_call，第 3 轮一次发两个（并行批次）。"""

    calls: int = 0

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.calls += 1
        n = self.calls
        if n == 3:
            tcs = [
                {"name": "search", "args": {"q": "批次内A"}, "id": "call_03a", "type": "tool_call"},
                {"name": "search", "args": {"q": "批次内B"}, "id": "call_03b", "type": "tool_call"},
            ]
        else:
            tcs = [{"name": "search", "args": {"q": f"第{n}轮查询"}, "id": f"call_{n:02d}", "type": "tool_call"}]
        msg = AIMessage(content="", tool_calls=tcs)
        return ChatResult(generations=[ChatGeneration(message=msg)])


TASK = (
    "先查订单 GD77777777 的收件人手机号；拿到后用这个手机号查会员等级；"
    "两条信息都拿到后汇总一句给我。"
)

# =====================================================================
# 1. ModelCallLimitMiddleware：run_limit + end，真模型串行任务被拦
# =====================================================================
section("1. ModelCallLimitMiddleware：run_limit=2 + exit_behavior='end'")

trace_full = TraceModelCalls(label="不限流的完整对话（对照）")
agent_full = create_agent(
    model=make_model(),
    tools=[query_order, query_member],
    middleware=[trace_full.as_middleware()],
)
hr("对照：不挂上限，任务需要几次模型调用")
r_full = agent_full.invoke(
    {"messages": [HumanMessage(content=TASK)]},
    config={"callbacks": [trace_full.as_callback()]},
)
print(f"[{stamp()}] 会话收尾")
final_full = r_full["messages"][-1]
print("最终回答:", final_full.text[:150].replace("\n", " "))
print("模型调用次数:", len(trace_full.rounds))
meta = final_full.response_metadata
print("最终消息 response_metadata 的模型名:", meta.get("model_name", meta.get("model")))
print("最终消息 token 用量存在:", bool(meta.get("token_usage")))

hr("挂 run_limit=2 + end：第 3 次模型调用前被拦")
agent_cap = create_agent(
    model=make_model(),
    tools=[query_order, query_member],
    middleware=[ModelCallLimitMiddleware(run_limit=2, exit_behavior="end")],
)
r_cap = agent_cap.invoke({"messages": [HumanMessage(content=TASK)]})
print(f"[{stamp()}] 会话收尾")
final_cap = r_cap["messages"][-1]
print("最后一条消息 type:", final_cap.type)
print("最后一条消息 content:", final_cap.text[:150])
print("这条消息 response_metadata:", final_cap.response_metadata)
print("这条消息 token 用量存在:", bool(final_cap.usage_metadata))
tool_msgs = [m for m in r_cap["messages"] if isinstance(m, ToolMessage)]
print("注：模型被拦前两个工具已真实执行，ToolMessage 数:", len(tool_msgs))
for m in tool_msgs:
    print("  -", m.text[:70])

hr("同一个 agent，exit_behavior='error'：死循环假模型触发异常")
loop_model = LoopModel(model="gpt-4o-mini", api_key="sk-test")
agent_err = create_agent(
    model=loop_model,
    tools=[search],
    middleware=[ModelCallLimitMiddleware(run_limit=2, exit_behavior="error")],
)
try:
    agent_err.invoke({"messages": [HumanMessage(content="随便查点什么")]})
    print("未触发（不应发生）")
except ModelCallLimitExceededError as e:
    print(f"[{stamp()}] ModelCallLimitExceededError: {e}")
    print(f"  假模型被调用次数: {loop_model.calls}（前 2 次真调，第 3 次前抛异常）")

# =====================================================================
# 2. thread_limit：计数跨 invoke 累计，checkpoint 持久
# =====================================================================
section("2. thread_limit：计数跟着 thread 走，跨 invoke 不清零")

saver = InMemorySaver()
agent_thread = create_agent(
    model=make_model(),
    tools=[query_order, query_member],
    middleware=[ModelCallLimitMiddleware(thread_limit=3, exit_behavior="end")],
    checkpointer=saver,
)
cfg = {"configurable": {"thread_id": "t-demo"}}

hr("第一次 invoke：3 次模型调用，正好踩满 thread_limit=3")
r_t1 = agent_thread.invoke({"messages": [HumanMessage(content=TASK)]}, config=cfg)
print(f"[{stamp()}] 会话收尾:", r_t1["messages"][-1].text[:100].replace("\n", " "))
snap = agent_thread.get_state(cfg)
print("state 里的 thread_model_call_count:", snap.values.get("thread_model_call_count"))
print("state 里的 run_model_call_count:", snap.values.get("run_model_call_count"))

hr("第二次 invoke（同一 thread）：计数 3/3，第 1 次模型调用前直接被拦")
r_t2 = agent_thread.invoke(
    {"messages": [HumanMessage(content="再查一个订单 GD12345 的收件人")]}, config=cfg
)
print(f"[{stamp()}] 会话收尾:", r_t2["messages"][-1].text[:120])
print("本轮模型调用次数: 0（还没见到模型就结束了）")
snap2 = agent_thread.get_state(cfg)
print("state 里的 thread_model_call_count:", snap2.values.get("thread_model_call_count"))

# =====================================================================
# 3. ToolCallLimitMiddleware continue：拦得住工具，拦不住循环
# =====================================================================
section("3. ToolCallLimitMiddleware(run_limit=2, continue)：限流后还在空转")

hr("continue：第 3 轮起工具被拦，但 agent 继续跑，直到 recursion_limit")
loop2 = LoopModel(model="gpt-4o-mini", api_key="sk-test")
saver3 = InMemorySaver()
agent_cont = create_agent(
    model=loop2,
    tools=[search],
    middleware=[ToolCallLimitMiddleware(run_limit=2, exit_behavior="continue")],
    checkpointer=saver3,
)
cfg3 = {"configurable": {"thread_id": "t-cont"}, "recursion_limit": 12}
err_cont = None
try:
    agent_cont.invoke({"messages": [HumanMessage(content="查资料")]}, config=cfg3)
    print(f"[{stamp()}] 竟然正常结束（不应发生）")
except GraphRecursionError as e:
    err_cont = str(e)
    print(f"[{stamp()}] GraphRecursionError: {e}")
print(f"假模型被调用次数: {loop2.calls}（前 2 次工具真执行，后面全是空转）")

snap3 = agent_cont.get_state(cfg3)
msgs3 = snap3.values.get("messages", [])
tool_msgs_cont = [m for m in msgs3 if isinstance(m, ToolMessage) and m.status == "error"]
print("注入的 error ToolMessage 数:", len(tool_msgs_cont))
if tool_msgs_cont:
    first = tool_msgs_cont[0]
    print("第一条注入消息 content:", first.text)
    print("status:", first.status, "| tool_call_id:", first.tool_call_id)

# =====================================================================
# 4. ToolCallLimitMiddleware end：并行批次单批连坐
# =====================================================================
section("4. ToolCallLimitMiddleware(run_limit=3, end)：同批 pending 一起陪葬")

para = ParallelModel(model="gpt-4o-mini", api_key="sk-test")
agent_end = create_agent(
    model=para,
    tools=[search],
    middleware=[ToolCallLimitMiddleware(run_limit=3, exit_behavior="end")],
)
hr("第 3 轮并行发两个 tool_call：A 达到上限 B 超限，整批不执行")
r_end = agent_end.invoke({"messages": [HumanMessage(content="查资料")]})
print(f"[{stamp()}] 会话收尾")
print("假模型被调用次数:", para.calls)
for m in r_end["messages"]:
    if isinstance(m, ToolMessage):
        print(f"[ToolMessage status={m.status} id={m.tool_call_id}] {m.text[:110]}")
    elif isinstance(m, AIMessage) and m.text:
        print(f"[AIMessage 注入] {m.text[:110]}")

# =====================================================================
# 5. recursion_limit：计数单位是 super-step，不是对话轮数
# =====================================================================
section("5. recursion_limit：裸 agent 无 middleware，靠图引擎强杀")

loop3 = LoopModel(model="gpt-4o-mini", api_key="sk-test")
agent_raw = create_agent(model=loop3, tools=[search])
hr("recursion_limit=6：看看能跑几轮模型调用")
try:
    agent_raw.invoke(
        {"messages": [HumanMessage(content="查资料")]},
        config={"recursion_limit": 6},
    )
    print("未触发（不应发生）")
    err_rec = None
except GraphRecursionError as e:
    err_rec = str(e)
    print(f"[{stamp()}] GraphRecursionError: {err_rec}")
    print(f"假模型被调用次数: {loop3.calls}")
print("换算：每轮对话消耗 2 个 super-step（模型节点 1 步 + 工具节点 1 步）")
print("create_agent 默认 recursion_limit=9999（factory.py:1902），生产必须自己调低")

# =====================================================================
# 6. trace.json 存档
# =====================================================================
section("6. trace.json 存档")

injected_meta = final_cap.response_metadata
trace = {
    "exp1_run_limit_end": {
        "full_rounds": len(trace_full.rounds),
        "full_final": final_full.text[:150],
        "capped_final": final_cap.text[:150],
        "injected_meta": injected_meta,
        "injected_has_usage": bool(final_cap.usage_metadata),
        "tool_msgs_executed": [m.text[:70] for m in tool_msgs],
    },
    "exp1_error": {
        "error": str(ModelCallLimitExceededError(2, 2, None, 2)),
        "loop_calls": 2,
    },
    "exp2_thread_limit": {
        "run1_count": snap.values.get("thread_model_call_count"),
        "run2_final": r_t2["messages"][-1].text[:120],
        "run2_count": snap2.values.get("thread_model_call_count"),
    },
    "exp3_continue": {
        "loop_calls": loop2.calls,
        "recursion_error": err_cont,
        "injected_error_tool_msgs": [m.text for m in tool_msgs_cont],
        "first_injected": {
            "content": tool_msgs_cont[0].text if tool_msgs_cont else None,
            "status": tool_msgs_cont[0].status if tool_msgs_cont else None,
            "tool_call_id": tool_msgs_cont[0].tool_call_id if tool_msgs_cont else None,
        },
    },
    "exp4_end_batch": {
        "para_calls": para.calls,
        "messages": [
            {
                "type": type(m).__name__,
                "status": getattr(m, "status", None),
                "tool_call_id": getattr(m, "tool_call_id", None),
                "text": m.text[:110],
            }
            for m in r_end["messages"]
            if isinstance(m, (ToolMessage, AIMessage)) and (m.text or isinstance(m, ToolMessage))
        ],
    },
    "exp5_recursion": {
        "error": err_rec,
        "model_calls_at_limit": loop3.calls,
        "default_limit": 9999,
    },
    "token_usage": trace_full.token_tracer.llm_calls,
}
out = HERE / "trace.json"
out.write_text(json.dumps(trace, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
print(f"已写入 {out}")
print("对照对话 token 用量:")
for i, c in enumerate(trace_full.token_tracer.llm_calls, 1):
    print(f"  第 {i} 次: prompt={c['prompt_tokens']} completion={c['completion_tokens']} total={c['total_tokens']}")

print(f"\n总耗时 {time.monotonic() - T0:.2f}s")
