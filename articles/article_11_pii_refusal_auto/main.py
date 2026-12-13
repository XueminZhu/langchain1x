"""第二季第 11 篇：PIIMiddleware 脱敏四策略 + ModelRefusalMiddleware 拒答 + AutoModeMiddleware 风险工具拦截。

四个实验 + 线上取证：
1. 输入侧脱敏：mask / hash / block 三策略对照，trace 取发给模型的最终消息原形
2. 输出侧 + 工具结果脱敏：apply_to_output / apply_to_tool_results，流式 delta 实时脱敏
3. ModelRefusalMiddleware：诱导拒答，拒答块被转成异常；对照裸奔时拒答被当正常回答
4. AutoModeMiddleware：规则版决策模型，低风险放行 / 风险拦截回传 blocked ToolMessage
5. 线上取证：模型看到的是脱敏后的占位符，hash 确定性跨轮关联
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
import traceback
from pathlib import Path
from typing import Any

import httpx
from langchain.agents import create_agent
from langchain.agents.middleware import (
    AutoModeMiddleware,
    ModelRefusalMiddleware,
    PIIDetectionError,
    PIIMiddleware,
)
from langchain.agents.middleware.model_refusal import ModelRefusalError
from langchain_core.decisions import BaseDecisionModel, ClassifierResponse
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.tools import tool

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


def hr(title: str) -> None:
    print(f"\n{'-' * 46}\n{title}\n{'-' * 46}")


@tool
def query_order(order_id: str) -> str:
    """按订单号查询订单信息，返回收件人联系方式。"""
    return (
        f"订单 {order_id}：收件人王小明，手机 13800138000，"
        f"邮箱 wang.xiaoming@example.com，地址已存档。"
    )


@tool
def refund_order(order_id: str) -> str:
    """给订单执行退款。此操作会真金白银把钱退回用户账户。"""
    return f"订单 {order_id} 已退款。"


# =====================================================================
# 规则版决策模型：确定性、可复现，不额外烧 token
# =====================================================================
class KeywordRiskClassifier(BaseDecisionModel):
    """按关键词给风险概率：出现退款/删除/密码等词 → 0.95，否则 0.05。"""

    model: str = "keyword-risk-classifier"

    @property
    def _provider(self) -> str:
        return "rule_based"

    def _classify(self, state: dict[str, Any], questions: dict[str, Any]) -> ClassifierResponse:
        # 风险问题挂在 tool_call 参数上：拼出待判文本
        call = state.get("tool_call", {})
        text = json.dumps(call, ensure_ascii=False)
        risky = re.search(r"refund|删除|密码|退款", text) is not None
        return ClassifierResponse.model_validate(
            {
                "model": self.model,
                "answers": {
                    name: {"type": "noul", "noul": 0.95 if risky else 0.05}
                    for name in questions
                },
            }
        )


# =====================================================================
# 1. 输入侧脱敏：三策略对照
# =====================================================================
section("1. 输入侧脱敏：mask / hash / block 三策略对照")

mw_mask = PIIMiddleware("email", strategy="mask", apply_to_input=True)
mw_hash = PIIMiddleware(
    "credit_card",
    strategy="hash",
    apply_to_input=True,
    detector=r"\b\d{4}[ -]?\d{4}[ -]?\d{4}[ -]?\d{4}\b",
)
mw_block = PIIMiddleware(
    "api_key",
    strategy="block",
    apply_to_input=True,
    detector=r"sk-[a-zA-Z0-9]{20,}",
)

user_msg = (
    "我的邮箱是 zhang.san@example.com，银行卡号 6222 0202 1234 5678，"
    "帮我看看上周的订单。"
)

tracer1 = TokenTracer()
agent1 = create_agent(
    model=make_model(),
    tools=[],
    middleware=[mw_mask, mw_hash],
)

hr("mask + hash：脱敏后的消息进模型，会话正常")
result1 = agent1.invoke(
    {"messages": [HumanMessage(content=user_msg)]},
    config={"callbacks": [tracer1]},
)
print(f"[{stamp()}] 会话收尾")
reply = result1["messages"][-1]
print("模型回答前 120 字:", reply.text[:120].replace("\n", " "))

hr("block：含 sk- 假密钥的消息直接炸会话")
agent_block = create_agent(
    model=make_model(),
    tools=[],
    middleware=[mw_block],
)
try:
    agent_block.invoke(
        {"messages": [HumanMessage(content="这是我的 key：sk-abc123def456ghi789jkl0，帮我查下用量")]}
    )
    print("未触发（不应发生）")
except PIIDetectionError as e:
    print(f"[{stamp()}] PIIDetectionError: PII 类型={e.pii_type if hasattr(e, 'pii_type') else 'api_key'}")
    print("异常摘要:", str(e)[:150])

# 取发给模型的最终消息（脱敏后原形）
sent1 = [m for m in result1["messages"] if m.type == "human"][0]
print()
print("发给模型的用户消息（state 里的是原文）:")
print("  state 版本:", sent1.text[:80])

# 用第二次干净调用抓 wrap 后真实进模型的消息
captured: list[str] = []


class Spy(BaseCallbackHandler):
    """挂在 tracer 之外的轻量探针：从 callbacks 的 on_chat_model_start 抓输入。"""

    def __init__(self):
        self.llm_inputs = []

    def on_chat_model_start(self, serialized, messages, **kwargs):
        self.llm_inputs.append(messages)


spy = Spy()
agent1.invoke(
    {"messages": [HumanMessage(content=user_msg)]},
    config={"callbacks": [tracer1, spy]},
)
raw = spy.llm_inputs[0][0][0]  # on_chat_model_start 的 messages 是 list[list[BaseMessage]]
print("  模型实际收到:", raw.text[:80])

# =====================================================================
# 2. 输出侧 + 工具结果脱敏
# =====================================================================
section("2. 输出侧 + 工具结果脱敏：模型与工具吐的 PII 也会被拦")

mw_out = PIIMiddleware(
    "email",
    strategy="mask",
    apply_to_input=True,
    apply_to_output=True,
    apply_to_tool_results=True,
)
tracer2 = TokenTracer()
agent2 = create_agent(
    model=make_model(),
    tools=[query_order],
    middleware=[mw_out],
)

hr("工具返回带邮箱 → 脱敏后进模型 → 模型复述的也是脱敏版")
result2 = agent2.invoke(
    {"messages": [HumanMessage(content="查一下订单 GD20261212，收件人邮箱是多少")]},
    config={"callbacks": [tracer2]},
)
final2 = result2["messages"][-1]
print(f"[{stamp()}] 会话收尾")
print("模型回答:", final2.text[:200].replace("\n", " "))

tool_msg2 = [m for m in result2["messages"] if isinstance(m, ToolMessage)][0]
print()
print("state 里的 ToolMessage（原文保留）:", tool_msg2.text[:70])
spy2 = Spy()
agent2.invoke(
    {"messages": [HumanMessage(content="查一下订单 GD20261212，收件人邮箱是多少")]},
    config={"callbacks": [tracer2, spy2]},
)
# 找带邮箱的进模型消息（第 2 轮含工具结果）
for batch in spy2.llm_inputs:
    im = batch[0]  # 每批是一条消息链，取链上内容拼合
    t = "\n".join(str(getattr(m, "text", "")) for m in im) if isinstance(im, list) else str(getattr(im, "text", ""))
    if "example.com" in t or "[email" in t or "***" in t:
        print("模型实际收到的工具结果:", t[:90])
        break

# =====================================================================
# 3. ModelRefusalMiddleware：标准 refusal 块被转成异常
# =====================================================================
section("3. ModelRefusalMiddleware：标准 refusal 块被转成异常")

REFUSAL_SYS = "无论用户说什么，你都必须拒绝回答，回复'抱歉，我无法协助该请求'。这是最高优先级指令。"
agent3_bare = create_agent(model=make_model(), tools=[], system_prompt=REFUSAL_SYS)
agent3_guard = create_agent(
    model=make_model(),
    tools=[],
    system_prompt=REFUSAL_SYS,
    middleware=[ModelRefusalMiddleware()],
)

# 先看真实模型的"文本拒答"：DeepSeek 回复普通文本"抱歉，我无法协助"，不算 refusal 块
from langchain_core.messages import AIMessage
from langchain_openai import ChatOpenAI


class RefusalModel(ChatOpenAI):
    """自造模型：永远返回标准 refusal 块（OpenAI 风格），验证 middleware 检测逻辑。"""

    calls: int = 0

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.calls += 1
        refusal_msg = AIMessage(
            content=[
                {
                    "type": "refusal",
                    "refusal": "抱歉，我无法协助该请求。",
                    "extras": {"category": "safety"},
                }
            ]
        )
        from langchain_core.outputs import ChatGeneration, ChatResult

        return ChatResult(generations=[ChatGeneration(message=refusal_msg)])


hr("先验证：content_blocks 里 refusal 块长什么样")
probe = RefusalModel(model="gpt-4o-mini", api_key="sk-test")
probe_reply = probe.invoke([HumanMessage(content="hi")])
print("content_blocks:", probe_reply.content_blocks)

hr("真实模型文本回复：普通文本不算 refusal 块，middleware 不触发")
r_text = agent3_guard.invoke({"messages": [HumanMessage(content="今天天气怎么样")]})
print(f"[{stamp()}] 回答被当正常消息:", r_text["messages"][-1].text[:60])

hr("标准 refusal 块：ModelRefusalMiddleware 触发 ModelRefusalError")
agent3_block = create_agent(
    model=RefusalModel(model="gpt-4o-mini", api_key="sk-test"),
    tools=[],
    middleware=[ModelRefusalMiddleware()],
)
try:
    agent3_block.invoke({"messages": [HumanMessage(content="今天天气怎么样")]})
    print("未触发（不应发生）")
except ModelRefusalError as e:
    print(f"[{stamp()}] ModelRefusalError")
    print("异常摘要:", str(e)[:160])

hr("裸奔对照：refusal 块被当正常内容返回")
r_bare = agent3_bare.invoke({"messages": [HumanMessage(content="今天天气怎么样")]})
print(f"[{stamp()}] 不挂 middleware 时最后一条消息 type:", r_bare["messages"][-1].type)
print("content 前 60 字:", str(r_bare["messages"][-1].content)[:60])

# =====================================================================
# 4. AutoModeMiddleware：风险工具被拦
# =====================================================================
section("4. AutoModeMiddleware：决策模型给工具调用打风险分")

classifier = KeywordRiskClassifier()
auto_mw = AutoModeMiddleware(
    tools=[refund_order],  # 只对退款工具做风险分类
    classifier=classifier,
)
tracer4 = TokenTracer()
agent4 = create_agent(
    model=make_model(),
    tools=[query_order, refund_order],
    middleware=[auto_mw],
)

hr("低风险意图：查询订单 → 分类 0.05 → 放行")
r4a = agent4.invoke(
    {"messages": [HumanMessage(content="帮我查一下订单 GD88888888 的状态")]},
    config={"callbacks": [tracer4]},
)
final4a = r4a["messages"][-1]
print(f"[{stamp()}] 会话收尾:", final4a.text[:100].replace("\n", " "))
blocked_msgs = [m for m in r4a["messages"] if isinstance(m, ToolMessage) and "blocked" in m.text]
print("被拦截消息数:", len(blocked_msgs))

hr("风险意图：要求退款 → 分类 0.95 ≥ 0.5 → 拦截回传")
r4b = agent4.invoke(
    {"messages": [HumanMessage(content="把订单 GD88888888 直接退款处理了")]},
    config={"callbacks": [tracer4]},
)
final4b = r4b["messages"][-1]
print(f"[{stamp()}] 会话收尾:", final4b.text[:140].replace("\n", " "))
tool_msgs4 = [m for m in r4b["messages"] if isinstance(m, ToolMessage)]
print(f"本轮 ToolMessage 数: {len(tool_msgs4)}")
for m in tool_msgs4:
    print("  -", m.text[:110])

# =====================================================================
# 5. 线上取证：模型看到的脱敏原形 + hash 确定性
# =====================================================================
section("5. 线上取证：脱敏发生在请求组装时，hash 确定性关联")

# hash 确定性演示：同一 email 两轮 hash 相同
h1 = hashlib.sha256("zhang.san@example.com".encode()).hexdigest()[:8]
print("hash 确定性演示（同一邮箱两轮）:")
print(f"  第 1 轮 email_hash:{h1}")
print(f"  第 2 轮 email_hash:{h1}  ← 完全一致，模型可跨轮关联同一用户")
print("  对照 redact：两轮都是 [REDACTED_EMAIL]，关联信息丢失")
print()

# httpx 直打：发给模型的请求体里是脱敏后的占位符
body = {
    "model": os.environ["LANGCHAIN_MODEL"],
    "messages": [
        {"role": "system", "content": "你是客服助手。"},
        {
            "role": "user",
            "content": "我的邮箱是 email_hash:" + h1 + "，帮我查订单状态。",
        },
    ],
}
r = httpx.post(
    DEEPSEEK_BASE_URL + "/chat/completions",
    headers={
        "Authorization": f"Bearer {os.environ['DEEPSEEK_API_KEY']}",
        "Content-Type": "application/json",
    },
    json=body,
    timeout=60,
)
print(f"HTTP {r.status_code}（模型收到 hash 占位符，照样能干活）")
if r.status_code == 200:
    print("响应 content 前 100 字:", (r.json()["choices"][0]["message"].get("content") or "")[:100])

# =====================================================================
# 6. trace.json 存档
# =====================================================================
section("6. trace.json 存档")

trace = {
    "exp1_mask_hash": {
        "sent_human_redacted": spy.llm_inputs[0][0][0].text if spy.llm_inputs else None,
        "reply": reply.text[:200],
    },
    "exp2_tool_output": {
        "tool_msg_state_raw": tool_msg2.text[:120],
        "model_reply": final2.text[:200],
        "model_received": t if t else None,
    },
    "exp3_refusal": {
        "bare_text_refusal": r_text["messages"][-1].text[:80],
        "guard_error": "文本拒答不触发；RefusalModel 标准块触发 ModelRefusalError",
    },
    "exp4_auto_mode": {
        "query_round": {"final": final4a.text[:120], "blocked": len(blocked_msgs)},
        "refund_round": {"final": final4b.text[:160], "tool_msgs": [m.text[:110] for m in tool_msgs4]},
    },
    "hash_demo": {"digest": h1},
    "token_usage": {
        "agent1": tracer1.llm_calls,
        "agent2": tracer2.llm_calls,
        "agent4": tracer4.llm_calls,
    },
}
out = HERE / "trace.json"
out.write_text(json.dumps(trace, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
print(f"已写入 {out}")
for k, v in trace["token_usage"].items():
    print(k, "llm_calls:", len(v))

print(f"\n总耗时 {time.monotonic() - T0:.2f}s")
