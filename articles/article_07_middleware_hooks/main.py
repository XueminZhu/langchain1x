"""
第二季第 07 篇：单元二 Middleware 开篇——六个钩子，一次会话的真实时序
================================================================================

06 篇的订单助手已经能查订单、按契约吐结果、边生成边推送。但那些能力都是
"长在 agent 身体里"的：契约靠 response_format、进度靠工具里的 stream_writer。
如果运营说"所有 agent 会话都要留审计日志"，你不想去改每个 agent——
把这件事做成一层 middleware，套在任何 agent 外面都生效。

本篇做三件事，全部真实运行：

  1. 一个审计中间件，把 AgentMiddleware 基类的 6 个钩子全部实现，
     每个钩子打一行相对时间戳，跑一次"带工具调用的会话"，看真实时序；
  2. 两个中间件同时挂，验证两类钩子的顺序规则：
     before/after 类按列表顺序执行，wrap 类是洋葱（先进后出）；
  3. 底层取证：注入型中间件改 system_prompt，用 trace 双通道确认
     发给大模型的最终消息真的变了。

场景：合规审计。这是生产里 middleware 最典型的横切关注点——
审计、限流、重试、脱敏，全是"不改变业务逻辑、套在外层"的事。

trace 双通道（第一季第 22 篇口径）照常记录。
"""
import json
import time
from pathlib import Path

from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware, ModelRequest
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool

from articles._shared.common import DEEPSEEK_BASE_URL, TraceModelCalls, make_model

HERE = Path(__file__).parent


def section(title: str):
    print()
    print("=" * 62)
    print(title)
    print("=" * 62)


# =====================================================================
# 1. 审计中间件：6 个钩子全部实现，每个钩子打一行时间戳
# =====================================================================
section("1. 审计中间件：6 个钩子，全部打点")


T0 = time.monotonic()


def stamp() -> str:
    """相对本进程启动的秒数，精确到毫秒。"""
    return f"t+{time.monotonic() - T0:6.3f}s"


@tool
def get_weather(city: str) -> str:
    """查询指定城市今天的天气。"""
    time.sleep(0.3)  # 模拟天气网关耗时，让时序看得清
    return f"{city} 今天晴，22 度，空气质量优"


class AuditMiddleware(AgentMiddleware):
    """合规审计中间件：把 6 个钩子全部接上，每个钩子打一行日志。"""

    def __init__(self, tag: str):
        self.tag = tag
        self.log: list[str] = []
        self._round = 0

    def _log(self, event: str, detail: str = "") -> None:
        line = f"[{stamp()}] [{self.tag}] {event}" + (f" | {detail}" if detail else "")
        self.log.append(line)
        print(line)

    # ---- 会话级：整个 agent 运行各触发一次 ----
    def before_agent(self, state, runtime):
        self._log("before_agent", "会话开始")
        return None

    def after_agent(self, state, runtime):
        self._log("after_agent", "会话结束")
        return None

    # ---- 轮次级：每轮模型请求前后各触发一次 ----
    def before_model(self, state, runtime):
        self._round += 1
        self._log("before_model", f"第 {self._round} 轮模型请求即将开始")
        return None

    def after_model(self, state, runtime):
        self._log("after_model", "本轮模型响应已回到图中")
        return None

    # ---- 调用级：包住模型调用 / 工具调用 ----
    def wrap_model_call(self, request: ModelRequest, handler):
        self._log("wrap_model_call 进入", f"messages={len(request.messages)} 条, tools={len(request.tools or [])} 个")
        resp = handler(request)  # 真正调用大模型在这里发生
        self._log("wrap_model_call 退出", "模型响应已拿到")
        return resp

    def wrap_tool_call(self, request, handler):
        self._log("wrap_tool_call 进入", f"工具={request.tool.name} args={request.tool_call['args']}")
        result = handler(request)  # 真正执行工具在这里发生
        self._log("wrap_tool_call 退出", f"结果={str(result)[:30]!r}")
        return result


# =====================================================================
# 2. 实验一：单中间件挂上 agent，跑一次会话，看真实时序
# =====================================================================
section("2. 实验一：单中间件的钩子时序（真实运行）")

audit = AuditMiddleware("审计")
agent = create_agent(
    model=make_model(),
    tools=[get_weather],
    middleware=[audit],
)

print("用户输入：北京今天天气怎么样，适合跑步吗？\n")
result = agent.invoke({"messages": [HumanMessage("北京今天天气怎么样，适合跑步吗？")]})

print()
print("--- 钩子时序（本次会话真实记录，共 %d 行）---" % len(audit.log))
for line in audit.log:
    print(line)
print()
print("--- agent 最终回答 ---")
print(result["messages"][-1].content)

# =====================================================================
# 3. 实验二：两个中间件，验证顺序规则
# =====================================================================
section("3. 实验二：两个中间件，before 按列表序，wrap 是洋葱")

class AuditA(AuditMiddleware):
    """实验二的 A 中间件（必须与 B 不同类：create_agent 按类名判重）。"""


class AuditB(AuditMiddleware):
    """实验二的 B 中间件。"""


a = AuditA("A")
b = AuditB("B")
agent2 = create_agent(
    model=make_model(),
    tools=[get_weather],
    middleware=[a, b],  # 注意顺序：A 在前，B 在后
)

print("middleware=[A, B]，同样的问题再跑一次（只看钩子行）\n")
agent2.invoke({"messages": [HumanMessage("上海今天天气怎么样？")]})

print()
print("--- A 的钩子行 ---")
for line in a.log:
    print(line)
print("--- B 的钩子行 ---")
for line in b.log:
    print(line)

# =====================================================================
# 4. 实验三：注入型中间件 + trace 双通道，看发给模型的最终消息
# =====================================================================
section("4. 实验三：middleware 改 system_prompt，trace 取证")


class ComplianceMiddleware(AgentMiddleware):
    """合规注入：每轮模型请求前，把合规要求拼进 system_prompt。

    注意写法：直接给 request.system_prompt 赋值已弃用（运行时会打
    DeprecationWarning），正确姿势是 override() 生成一份新请求。
    """

    def wrap_model_call(self, request: ModelRequest, handler):
        from langchain_core.messages import SystemMessage

        rule = (
            "[合规要求] 回答中不得出现具体温度以外的医疗建议；"
            "涉及健康判断时必须提示咨询专业机构。"
        )
        original = request.system_prompt or ""
        new_prompt = f"{original}\n{rule}" if original else rule
        request = request.override(system_message=SystemMessage(content=new_prompt))
        return handler(request)


tracer = TraceModelCalls(label="第 07 篇 · 中间件注入后的真实请求")
compliance = ComplianceMiddleware()
audit3 = AuditMiddleware("审计")
agent3 = create_agent(
    model=make_model(),
    tools=[get_weather],
    middleware=[compliance, audit3, tracer.as_middleware()],
)

print("同一问题第三次（middleware=[合规注入, 审计, trace记录]）\n")
agent3.invoke(
    {"messages": [HumanMessage("北京今天天气怎么样，适合跑步吗？")]},
    config={"callbacks": [tracer.as_callback()]},
)

tracer.print_report()

# =====================================================================
# 6. 回到线上格式：注入的合规要求，在请求体里的原形
# =====================================================================
section("5. 回到线上格式：注入内容进请求体后的原形（httpx 直打）")

# middleware 注入的 system_prompt，最终会变成请求体 messages 里
# 那条 role=system 的消息。按第 04 篇立的范式，httpx 直打端点取证。
import httpx
import os
from langchain_core.utils.function_calling import convert_to_openai_function

url = DEEPSEEK_BASE_URL + "/chat/completions"
headers = {
    "Authorization": f"Bearer {os.environ['DEEPSEEK_API_KEY']}",
    "Content-Type": "application/json",
}
sp = tracer.rounds[0]["sent"]["system_prompt"]   # 直接取 trace 里记录的注入后 system_prompt
wire_body = {
    "model": os.environ["LANGCHAIN_MODEL"],
    "messages": [
        {"role": "system", "content": sp},
        {"role": "user", "content": "北京今天天气怎么样，适合跑步吗？"},
    ],
    "tools": [{"type": "function", "function": convert_to_openai_function(get_weather)}],
    "tool_choice": "auto",
}
resp = httpx.post(url, headers=headers, json=wire_body, timeout=60).json()
print("请求体 messages[0]（role=system 的原形，middleware 注入的内容就在这）:")
print(json.dumps(wire_body["messages"][0], ensure_ascii=False, indent=2))
msg = resp["choices"][0]["message"]
print()
print("响应 message 顶层 keys:", sorted(msg.keys()))
print("tool_calls:", [
    {"name": t["function"]["name"], "args": t["function"]["arguments"]}
    for t in (msg.get("tool_calls") or [])
])
print("content 前 80 字:", (msg.get("content") or "")[:80])
print("finish_reason:", resp["choices"][0].get("finish_reason"))

# =====================================================================
# 5. 存档
# =====================================================================
section("6. trace.json 存档")
trace = {
    "hook_timeline_single": audit.log,          # 实验一：单中间件时序
    "hook_timeline_a": a.log,                   # 实验二：A 中间件
    "hook_timeline_b": b.log,                   # 实验二：B 中间件
    "rounds": tracer.rounds,                    # 实验三：发给模型的最终消息
    "token_usage": tracer.token_tracer.llm_calls,
}
(HERE / "trace.json").write_text(
    json.dumps(trace, ensure_ascii=False, indent=2), encoding="utf-8"
)
print("已写入 trace.json：")
print("  - hook_timeline_single：单中间件 6 钩子时序（%d 行）" % len(audit.log))
print("  - hook_timeline_a / _b：双中间件顺序取证")
print("  - rounds：中间件注入后每轮发给大模型的最终消息")
print("  - token_usage：BaseTracer 官方 trace 通道的 token 用量")
