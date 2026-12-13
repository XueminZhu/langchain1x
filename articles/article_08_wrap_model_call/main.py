"""
第二季第 08 篇：wrap_model_call 的"改"字做透——同一个 agent，每轮拿到不同的请求
================================================================================

07 篇把 6 个钩子的"时序"跑清楚了。本篇专攻 wrap_model_call 的"改"字：
它是唯一拿得到"整包最终请求"的钩子——ModelRequest 里躺着组装好的
messages、tools、system_message，改完再交给 handler，模型拿到的就是改过的。

本篇做三件事，全部真实运行：

  1. 动态 system_message：按会话阶段改提示——没查到工单时引导用户提供
     工单号，工具结果回来后切换成"给结论 + 安抚话术"。打印每轮改前/改后对比；
  2. 请求裁剪 + 工具下架：历史超 4 条时只发"首条 + 最近 3 条"（state 里的
     历史不受影响，这是个反直觉点）；知识库检索维护中，从 tools 里摘掉；
     再把改完的请求序列化成 OpenAI 请求体，httpx 直打端点，验证线上真吃这一套；
  3. 短路降级：不调 handler、不调模型，直接返回 ModelResponse 兜底——
     agent 循环照常收尾，token 消耗为 0。

场景：客服工单助手（查工单状态 + 查知识库）。四个中间件对应四个生产需求：
阶段提示、历史裁剪、工具管控、熔断降级。

trace 双通道（第一季第 22 篇口径）照常记录；wrap 拦截到的最终请求
按 OpenAI 标准格式序列化存档。
"""
import json
import os
import time
from pathlib import Path

import httpx

from langchain.agents import create_agent
from langchain.agents.middleware import (
    AgentMiddleware,
    ModelRequest,
    ModelResponse,
)
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langchain_core.utils.function_calling import convert_to_openai_function

from articles._shared.common import DEEPSEEK_BASE_URL, TokenTracer, make_model

HERE = Path(__file__).parent


def section(title: str):
    print()
    print("=" * 62)
    print(title)
    print("=" * 62)


BASE_SYS = (
    "你是售后工单客服助手。语气温和专业，回答不超过 100 字。"
)

# ---------------------------------------------------------------------
# 工具：查工单、查知识库
# ---------------------------------------------------------------------
TICKET_DB = {
    "GD20260101": {"status": "处理中", "owner": "张工", "eta": "今天 18:00 前"},
    "GD20260102": {"status": "已解决", "owner": "李工", "eta": "-"},
}


@tool
def query_ticket(ticket_no: str) -> str:
    """按工单号查询售后工单的当前状态、负责人与预计完成时间。"""
    info = TICKET_DB.get(ticket_no.strip().upper())
    if info is None:
        return f"未找到工单 {ticket_no}，请核对工单号。"
    return f"工单 {ticket_no}：状态={info['status']}，负责人={info['owner']}，预计完成={info['eta']}。"


@tool
def search_kb(question: str) -> str:
    """在知识库中检索售后政策的答案。"""
    return "知识库命中：退货需在签收后 7 天内申请，运费由商家承担。"


# =====================================================================
# 1. 动态 system_message：按会话阶段改提示
# =====================================================================
section("1. 动态 system_message：按会话阶段改提示")


class StagePromptMiddleware(AgentMiddleware):
    """首轮引导用户提供工单号；工具结果回来后切换成给结论 + 安抚话术。"""

    def __init__(self):
        self.rounds: list[dict] = []

    def wrap_model_call(self, request: ModelRequest, handler):
        stage = "answer" if any(isinstance(m, ToolMessage) for m in request.messages) else "ask"
        if stage == "ask":
            patch = "\n[当前阶段] 还没查到工单：先引导用户提供 8 位工单号，不要猜测状态。"
        else:
            patch = "\n[当前阶段] 工具已返回结果：先给明确结论（状态+预计时间），末尾加一句安抚话术。"
        from langchain_core.messages import SystemMessage

        before = (request.system_message.content if request.system_message else "")
        new_request = request.override(system_message=SystemMessage(content=before + patch))
        after = new_request.system_message.content
        self.rounds.append({
            "stage": stage,
            "before": before,
            "after": after,
            "n_messages": len(request.messages),
        })
        print(f"\n[阶段提示] 本轮判定={stage}，messages={len(request.messages)} 条")
        print(f"  改前 system 前 30 字: {before[:30] if before else '(空)'}")
        print(f"  改后 system 追加段 : {patch.strip()[:38]}...")
        return handler(new_request)


tracer1 = TokenTracer()
stage_mw = StagePromptMiddleware()
agent1 = create_agent(
    model=make_model(),
    tools=[query_ticket],
    system_prompt=BASE_SYS,
    middleware=[stage_mw],
)

t0 = time.monotonic()
result1 = agent1.invoke(
    {"messages": [HumanMessage(content="帮我查一下工单 GD20260101 到哪一步了")]},
    config={"callbacks": [tracer1]},
)
print(f"\n[会话] 全程 {time.monotonic() - t0:.2f}s")
print("最终回答:", result1["messages"][-1].content[:120])


# =====================================================================
# 2. 请求裁剪 + 工具下架：改 messages、改 tools
# =====================================================================
section("2. 请求裁剪 + 工具下架：改 messages、改 tools")


class HistoryTrimMiddleware(AgentMiddleware):
    """历史超过 keep 条时，只发'首条 + 最近 N 条'。注意：只改发给模型的视图，
    state 里的完整历史不受影响——这就是官方 summarization 的裁剪原理。"""

    def __init__(self, keep: int = 4):
        self.keep = keep
        self.events: list[dict] = []

    def wrap_model_call(self, request: ModelRequest, handler):
        msgs = request.messages
        if len(msgs) <= self.keep:
            print(f"[裁剪] 本轮 {len(msgs)} 条，未超阈值 {self.keep}，原样放行")
            return handler(request)
        trimmed = [msgs[0]] + msgs[-(self.keep - 1):]
        self.events.append({"before": len(msgs), "after": len(trimmed)})
        print(f"[裁剪] 本轮发给模型 {len(msgs)} 条 → 裁到 {len(trimmed)} 条"
              f"（首条 + 最近 {self.keep - 1} 条）；state 里仍是 {len(msgs)} 条")
        return handler(request.override(messages=trimmed))


class ToolGateMiddleware(AgentMiddleware):
    """知识库检索维护中：从本轮请求的 tools 里摘掉 search_kb。"""

    def __init__(self, disabled: set[str]):
        self.disabled = disabled
        self.rounds: list[dict] = []

    def wrap_model_call(self, request: ModelRequest, handler):
        names_before = [getattr(t, "name", str(t)) for t in request.tools]
        keep = [t for t in request.tools if getattr(t, "name", "") not in self.disabled]
        names_after = [getattr(t, "name", str(t)) for t in keep]
        self.rounds.append({"before": names_before, "after": names_after})
        print(f"[下架] 本轮 tools: {names_before} → {names_after}（维护中: {sorted(self.disabled)}）")
        return handler(request.override(tools=keep))


class CaptureMiddleware(AgentMiddleware):
    """把改写完成的最终请求按 OpenAI 标准格式序列化存档——这就是模型真正收到的东西。"""

    def __init__(self):
        self.captures: list[dict] = []

    def wrap_model_call(self, request: ModelRequest, handler):
        messages = []
        if request.system_message is not None:
            messages.append({"role": "system", "content": request.system_message.content})
        for m in request.messages:
            if isinstance(m, HumanMessage):
                messages.append({"role": "user", "content": m.text if hasattr(m, "text") else m.content})
            elif isinstance(m, AIMessage):
                d = {"role": "assistant", "content": m.content or ""}
                if getattr(m, "tool_calls", None):
                    d["tool_calls"] = [
                        {
                            "id": tc["id"],
                            "type": "function",
                            "function": {
                                "name": tc["name"],
                                "arguments": json.dumps(tc["args"], ensure_ascii=False),
                            },
                        }
                        for tc in m.tool_calls
                    ]
                messages.append(d)
            elif isinstance(m, ToolMessage):
                messages.append({
                    "role": "tool",
                    "tool_call_id": m.tool_call_id,
                    "content": m.content,
                })
        body = {
            "model": os.environ["LANGCHAIN_MODEL"],
            "messages": messages,
            "tools": [
                {"type": "function", "function": convert_to_openai_function(t)}
                for t in request.tools
            ],
        }
        self.captures.append(body)
        roles = [m["role"] for m in messages]
        print(f"[捕获] 最终请求: roles={roles}, tools={[f['function']['name'] for f in body['tools']]}")
        return handler(request)


tracer2 = TokenTracer()
trim_mw = HistoryTrimMiddleware(keep=4)
gate_mw = ToolGateMiddleware(disabled={"search_kb"})
cap_mw = CaptureMiddleware()
agent2 = create_agent(
    model=make_model(),
    tools=[query_ticket, search_kb],
    system_prompt=BASE_SYS,
    middleware=[gate_mw, trim_mw, cap_mw],  # 外→内：捕获在最内层，拿到的是外层改完的最终请求
)

# 预置 6 条历史 + 新问题，逼出裁剪
history = [
    HumanMessage(content="上次我咨询过工单 GD20260102，当时说 24 小时解决"),
    AIMessage(content="GD20260102 已经处理完成：状态=已解决，负责人=李工。"),
    HumanMessage(content="好的。另外你们的退货政策是什么？"),
    AIMessage(content="签收后 7 天内可申请退货，运费由商家承担。"),
    HumanMessage(content="那换货呢？"),
    AIMessage(content="同质量问题支持 15 天内换货，需要保留原包装。"),
]
t0 = time.monotonic()
result2 = agent2.invoke(
    {"messages": history + [HumanMessage(content="现在帮我查 GD20260101 的进度")]},
    config={"callbacks": [tracer2]},
)
print(f"\n[会话] 全程 {time.monotonic() - t0:.2f}s")
print("最终回答:", result2["messages"][-1].content[:120])
print("state 里 messages 总数（未裁剪）:", len(result2["messages"]))


# =====================================================================
# 3. 线上取证：改完的请求体，httpx 直打端点
# =====================================================================
section("3. 线上取证：改完的请求体 httpx 直打端点")

body = cap_mw.captures[-1]  # 最后一轮（工具结果已回、被裁剪、search_kb 已下架）
print(f"请求体 keys: {list(body.keys())}")
print("messages 角色序列:", [m["role"] for m in body["messages"]])
print("system content 前 60 字:", body["messages"][0]["content"][:60])
print("messages 条数:", len(body["messages"]))
print("tools 数量:", len(body["tools"]), "→", [f["function"]["name"] for f in body["tools"]])

r = httpx.post(
    DEEPSEEK_BASE_URL + "/chat/completions",
    headers={
        "Authorization": f"Bearer {os.environ['DEEPSEEK_API_KEY']}",
        "Content-Type": "application/json",
    },
    json=body,
    timeout=60,
)
print(f"\nHTTP {r.status_code}")
resp = r.json()
msg = resp["choices"][0]["message"]
print("响应 message 顶层 keys:", sorted(msg.keys()))
print("响应 content 前 80 字:", (msg.get("content") or "")[:80])
print("finish_reason:", resp["choices"][0].get("finish_reason"))


# =====================================================================
# 4. 短路降级：不调 handler，直接返回 ModelResponse
# =====================================================================
section("4. 短路降级：不调 handler，直接返回 ModelResponse")


class DegradationMiddleware(AgentMiddleware):
    """模拟熔断：触发词出现时不调模型，直接返回兜底响应。
    wrap_model_call 可以不调 handler——请求根本不会发出去。"""

    def __init__(self):
        self.triggered = False

    def wrap_model_call(self, request: ModelRequest, handler):
        last = request.messages[-1]
        text = last.text
        if "压测" in text:
            self.triggered = True
            print("[短路] 命中熔断条件，不调 handler——本轮模型调用被跳过")
            return ModelResponse(result=[
                AIMessage(content="[降级] 当前咨询量过大，已为您创建人工工单，客服将在 10 分钟内回复。")
            ])
        return handler(request)


tracer3 = TokenTracer()
deg_mw = DegradationMiddleware()
agent3 = create_agent(
    model=make_model(),
    tools=[query_ticket],
    middleware=[deg_mw],
)

t0 = time.monotonic()
result3 = agent3.invoke(
    {"messages": [HumanMessage(content="这是一次压测请求，请回复工单 GD20260101 状态")]},
    config={"callbacks": [tracer3]},
)
print(f"\n[会话] 全程 {time.monotonic() - t0:.2f}s")
print("agent 输出:", result3["messages"][-1].content)
print("短路触发:", deg_mw.triggered, "| 本会话模型调用次数:", len(tracer3.llm_calls), "（0 = 模型真的没被调）")


# =====================================================================
# 5. trace.json 存档
# =====================================================================
section("5. trace.json 存档")

trace = {
    "topic": "wrap_model_call 改写请求",
    "stage_prompt_rounds": stage_mw.rounds,
    "trim_events": trim_mw.events,
    "tool_gate_rounds": gate_mw.rounds,
    "captured_openai_requests": cap_mw.captures,
    "short_circuit": {"triggered": deg_mw.triggered},
    "token_usage": {
        "agent1": tracer1.llm_calls,
        "agent2": tracer2.llm_calls,
        "agent3": tracer3.llm_calls,
    },
}
out = HERE / "trace.json"
out.write_text(json.dumps(trace, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
print(f"已写入 {out}")
print("agent1 llm_calls:", len(tracer1.llm_calls))
print("agent2 llm_calls:", len(tracer2.llm_calls))
print("agent3 llm_calls:", len(tracer3.llm_calls))
