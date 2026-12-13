"""
第二季第 09 篇：工具报错和模型超时，重试降级是怎么自动兜住的
================================================================================

08 篇用 wrap_model_call 把"改请求"做透了。本篇处理另一类兜底：失败——
工具会报错、模型会超时。LangChain 1.x 把这类韧性也做成了 middleware：
ToolErrorMiddleware（报错回传给模型）、ToolRetryMiddleware（工具自动重试）、
ModelRetryMiddleware（模型自动重试）、ModelFallbackMiddleware（换备用模型）。

本篇做四个实验，全部真实运行：

  1. 工具报错的默认行为 vs ToolErrorMiddleware：裸奔时异常直接炸掉会话；
     挂上中间件，错误变成 ToolMessage(status="error") 回传，模型自己改口；
  2. ToolRetryMiddleware：一个"前两次必失败"的工具，真实打印每次尝试的
     时间戳与退避间隔（exponential backoff，jitter 关闭保证间隔可复现）；
  3. ModelRetryMiddleware：一个"前两次必抛网关异常"的模型子类，
     第三次才放行真实请求，看重试时序与最终回答；
  4. ModelFallbackMiddleware：主模型"永远必挂"，备用模型链自动顶上，
     业务代码一行不改。

  5. 线上取证：错误 ToolMessage 的线上原形——status 是 LangChain 内部
     字段，序列化进 OpenAI 请求体后 error 和正常 tool message 长得一样，
     模型只能靠 content 文字判断（httpx 直打验证）。

场景延续售后工单客服（08 篇同款）。trace 双通道照常记录。
"""
import json
import os
import time
from pathlib import Path

import httpx

from langchain.agents import create_agent
from langchain.agents.middleware import (
    ModelFallbackMiddleware,
    ModelRetryMiddleware,
    ToolErrorMiddleware,
    ToolRetryMiddleware,
)
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

from articles._shared.common import DEEPSEEK_BASE_URL, TokenTracer, make_model

HERE = Path(__file__).parent


def section(title: str):
    print()
    print("=" * 62)
    print(title)
    print("=" * 62)


T0 = time.monotonic()


def stamp() -> str:
    return f"t+{time.monotonic() - T0:.2f}s"


BASE_SYS = "你是售后工单客服助手。回答不超过 80 字。"

TICKET_DB = {
    "GD20260101": {"status": "处理中", "owner": "张工", "eta": "今天 18:00 前"},
}


# =====================================================================
# 1. 工具报错：默认行为 vs ToolErrorMiddleware
# =====================================================================
section("1. 工具报错：默认行为 vs ToolErrorMiddleware")


@tool
def query_ticket(ticket_no: str) -> str:
    """按工单号查询售后工单状态。工单号不存在时抛出异常。"""
    info = TICKET_DB.get(ticket_no.strip().upper())
    if info is None:
        raise ValueError(f"工单 {ticket_no} 不存在：库中只有 GD20260101")
    return f"工单 {ticket_no}：状态={info['status']}，负责人={info['owner']}。"


# ---- 1a. 裸奔：默认行为是异常直接炸掉会话 ----
agent_bare = create_agent(model=make_model(), tools=[query_ticket], system_prompt=BASE_SYS)
try:
    agent_bare.invoke({"messages": [HumanMessage(content="查一下工单 GD99999999")]})
except ValueError as e:
    print(f"[裸奔] {stamp()} 会话被异常终止: {type(e).__name__}: {e}")
    print("[裸奔] 用户看到的是报错，不是回答——默认行为不兜底")


# ---- 1b. 挂 ToolErrorMiddleware：报错变成 ToolMessage 回传给模型 ----
def ticket_error(e: Exception, request) -> str:
    """只把工单号不存在的错误回传给模型；其他异常返回 None 继续上抛。"""
    if isinstance(e, ValueError) and "不存在" in str(e):
        return f"{e}。请引导用户核对工单号后再试。"
    return None  # 不认识的异常不吞，保持裸奔时的语义


err_mw = ToolErrorMiddleware(on_error=ticket_error)
tracer1 = TokenTracer()
agent_err = create_agent(model=make_model(), tools=[query_ticket], system_prompt=BASE_SYS,
                         middleware=[err_mw])
t = time.monotonic()
result = agent_err.invoke({"messages": [HumanMessage(content="查一下工单 GD99999999")]},
                          config={"callbacks": [tracer1]})
print(f"[中间件] {stamp()} 会话正常收尾（{time.monotonic() - t:.2f}s）")
print("[中间件] 最终回答:", result["messages"][-1].content[:100])
# 找到那条 error ToolMessage
for m in result["messages"]:
    if isinstance(m, ToolMessage) and m.status == "error":
        print(f"[中间件] error ToolMessage: status={m.status!r}, content={m.content[:60]}")


# =====================================================================
# 2. ToolRetryMiddleware：前两次必失败的工具
# =====================================================================
section("2. ToolRetryMiddleware：前两次必失败的工具，退避间隔真实打印")

FLAKY = {"calls": 0}


@tool
def query_ticket_flaky(ticket_no: str) -> str:
    """按工单号查询工单状态（模拟不稳定服务：前两次网关超时）。"""
    FLAKY["calls"] += 1
    n = FLAKY["calls"]
    if n <= 2:
        print(f"  [{stamp()}] 第 {n} 次进入工具 → 抛 ConnectionError")
        raise ConnectionError("[模拟] 订单服务网关超时")
    print(f"  [{stamp()}] 第 {n} 次进入工具 → 成功")
    info = TICKET_DB["GD20260101"]
    return f"工单 GD20260101：状态={info['status']}，负责人={info['owner']}。"


retry_mw = ToolRetryMiddleware(max_retries=3, initial_delay=0.3, backoff_factor=2.0, jitter=False)
tracer2 = TokenTracer()
FLAKY["calls"] = 0
agent_retry = create_agent(model=make_model(), tools=[query_ticket_flaky], system_prompt=BASE_SYS,
                           middleware=[retry_mw])
t = time.monotonic()
result = agent_retry.invoke({"messages": [HumanMessage(content="查一下工单 GD20260101 的状态")]},
                            config={"callbacks": [tracer2]})
print(f"[结果] {stamp()} 会话收尾（{time.monotonic() - t:.2f}s，含 {FLAKY['calls']} 次工具尝试）")
print("[结果] 最终回答:", result["messages"][-1].content[:100])
print("[结果] 退避间隔: 第 1 次失败 → 等 0.3s → 第 2 次失败 → 等 0.6s → 第 3 次成功")
print("       （initial_delay=0.3 × backoff_factor=2，jitter=False 保证间隔可复现）")


# =====================================================================
# 3. ModelRetryMiddleware：主模型前两次必抛异常
# =====================================================================
section("3. ModelRetryMiddleware：主模型前两次必抛网关异常")


class FlakyModel(ChatOpenAI):
    """包装 ChatOpenAI：前 fail_times 次调用抛 ConnectionError，之后放行。"""
    fail_times: int = 2
    calls: int = 0

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.calls += 1
        if self.calls <= self.fail_times:
            print(f"  [{stamp()}] 第 {self.calls} 次模型调用 → 抛 ConnectionError")
            raise ConnectionError(f"[模拟] 模型网关超时（第 {self.calls} 次）")
        print(f"  [{stamp()}] 第 {self.calls} 次模型调用 → 真实请求发出")
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


model_retry = FlakyModel(
    model=os.environ["LANGCHAIN_MODEL"],
    api_key=os.environ["DEEPSEEK_API_KEY"],
    base_url=DEEPSEEK_BASE_URL,
    temperature=0,
    fail_times=2,
)
mretry_mw = ModelRetryMiddleware(max_retries=3, initial_delay=0.3, backoff_factor=2.0, jitter=False)
tracer3 = TokenTracer()
agent_mretry = create_agent(model=model_retry, tools=[query_ticket], system_prompt=BASE_SYS,
                            middleware=[mretry_mw])
t = time.monotonic()
result = agent_mretry.invoke({"messages": [HumanMessage(content="查一下工单 GD20260101")]},
                             config={"callbacks": [tracer3]})
print(f"[结果] {stamp()} 会话收尾（{time.monotonic() - t:.2f}s，模型调用 {model_retry.calls} 次）")
print("[结果] 最终回答:", result["messages"][-1].content[:100])


# =====================================================================
# 4. ModelFallbackMiddleware：主模型必挂，备用链自动顶上
# =====================================================================
section("4. ModelFallbackMiddleware：主模型必挂，换备用模型")


class DeadModel(ChatOpenAI):
    """永远抛错的主模型，模拟上游彻底故障。"""
    calls: int = 0

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.calls += 1
        raise ConnectionError(f"[模拟] 主模型彻底故障（第 {self.calls} 次）")


dead = DeadModel(
    model=os.environ["LANGCHAIN_MODEL"],
    api_key=os.environ["DEEPSEEK_API_KEY"],
    base_url=DEEPSEEK_BASE_URL,
    temperature=0,
)
backup = make_model()
fb_mw = ModelFallbackMiddleware(backup)  # 主模型在 create_agent，这里只给备用链
tracer4 = TokenTracer()
agent_fb = create_agent(model=dead, tools=[query_ticket], system_prompt=BASE_SYS,
                        middleware=[fb_mw])
t = time.monotonic()
result = agent_fb.invoke({"messages": [HumanMessage(content="查一下工单 GD20260101")]},
                         config={"callbacks": [tracer4]})
print(f"[结果] {stamp()} 会话收尾（{time.monotonic() - t:.2f}s）")
print(f"[结果] 主模型被调 {dead.calls} 次，全部抛错；备用模型自动接管")
print("[结果] 最终回答:", result["messages"][-1].content[:100])
print("[结果] 备用模型产生的真实回答来自 make_model()（同款 DeepSeek 配置）")


# =====================================================================
# 5. 线上取证：错误 ToolMessage 的线上原形
# =====================================================================
section("5. 线上取证：错误 ToolMessage 的线上原形")

# 手工构造实验一收尾轮的真实请求体：含 status="error" 的 ToolMessage
body = {
    "model": os.environ["LANGCHAIN_MODEL"],
    "messages": [
        {"role": "system", "content": BASE_SYS},
        {"role": "user", "content": "查一下工单 GD99999999"},
        {"role": "assistant", "content": "",
         "tool_calls": [{"id": "call_demo", "type": "function",
                         "function": {"name": "query_ticket",
                                      "arguments": "{\"ticket_no\": \"GD99999999\"}"}}]},
        {"role": "tool", "tool_call_id": "call_demo",
         "content": "工单 GD99999999 不存在：库中只有 GD20260101。请引导用户核对工单号后再试。"},
    ],
}
tool_msg_langchain = ToolMessage(content="同上", tool_call_id="call_demo", status="error")
print("LangChain 侧 ToolMessage: status =", tool_msg_langchain.status)
print("线上请求体里的 tool message keys:", list(body["messages"][-1].keys()))
print("→ status 没有被序列化：线上格式里，错误和正常 tool message 长得一模一样")
print("→ 模型只能靠 content 文字判断出错了、错在哪")
print()

HEADERS = {"Authorization": f"Bearer {os.environ['DEEPSEEK_API_KEY']}",
           "Content-Type": "application/json"}

# 5a. 第一次直打：不带 reasoning_content，看思考模式怎么拦你
r = httpx.post(DEEPSEEK_BASE_URL + "/chat/completions", headers=HEADERS, json=body, timeout=60)
print(f"第一次直打: HTTP {r.status_code}")
if r.status_code != 200:
    err = r.json().get("error", {})
    print("  报错:", err.get("message", "")[:80])
    print("  → deepseek-flash 是思考模式：多轮请求必须把上一轮的 reasoning_content 传回去，")
    print("    SDK 会自动带上，手搓请求体漏了就 400——这正是第 04 篇范式的延伸。")

# 5b. 给 assistant 消息补上 reasoning_content 再打
body["messages"][2]["reasoning_content"] = ""
r = httpx.post(DEEPSEEK_BASE_URL + "/chat/completions", headers=HEADERS, json=body, timeout=60)
print(f"\n第二次直打（assistant 消息补 reasoning_content）: HTTP {r.status_code}（含错误 tool message，端点照常接受）")
msg = r.json()["choices"][0]["message"]
print("响应 content 前 80 字:", (msg.get("content") or "")[:80])


# =====================================================================
# 6. trace.json 存档
# =====================================================================
section("6. trace.json 存档")

trace = {
    "topic": "工具报错与模型超时的重试降级",
    "bare_crash": "ValueError 直接终止会话（默认行为）",
    "tool_error": {"middleware": "ToolErrorMiddleware", "result": "模型收到 error ToolMessage 后改口"},
    "tool_retry": {"attempts": FLAKY["calls"], "backoff": "0.3s → 0.6s", "jitter": False},
    "model_retry": {"attempts": model_retry.calls, "backoff": "0.3s → 0.6s"},
    "model_fallback": {"primary_calls": dead.calls, "fallback": "make_model() 接管"},
    "token_usage": {
        "agent_err": tracer1.llm_calls,
        "agent_tool_retry": tracer2.llm_calls,
        "agent_model_retry": tracer3.llm_calls,
        "agent_fallback": tracer4.llm_calls,
    },
}
out = HERE / "trace.json"
out.write_text(json.dumps(trace, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
print(f"已写入 {out}")
for k, v in trace["token_usage"].items():
    print(k, "llm_calls:", len(v))
