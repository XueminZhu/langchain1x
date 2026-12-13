"""
第二季第 04 篇：一条 assistant 消息里，同时装了思考、工具调用和正文
====================================================================

五个部分，每部分都真跑通：

  1. 一轮真实交互，逐条打印 content 与 content_blocks——
     看工具调用轮和正文轮的块怎么分布，text 和 tool_call 能不能同条共存；
  2. reasoning 块：deepseek-reasoner 的思考内容落在哪一块，
     以及为什么通用 ChatOpenAI 看不到它、ChatDeepSeek 能看到；
  3. ToolMessage 的 artifact：给程序用的大件数据放在消息的哪个位置，
     它进不进 content_blocks；
  4. OpenAI 标准 message 剖析：请求体三种角色的原始 JSON，
     真实 HTTP 响应体的 content / tool_calls / reasoning_content 三个字段，
     以及块与线上字段的完整对照；
  5. 方法论与生产场景总结。

trace 双通道（第一季第 22 篇口径）：
  - wrap_model_call：抓每一轮组装后发给模型的最终消息与工具清单；
  - BaseTracer：抓每次 LLM 调用的 token_usage。
"""
import json
from pathlib import Path

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.messages.utils import convert_to_openai_messages
from langchain_core.tools import tool

from articles._shared.common import (
    DEEPSEEK_BASE_URL,
    ROOT,
    TokenTracer,
    TraceModelCalls,
    make_model,
)

HERE = Path(__file__).parent


def section(title: str):
    print()
    print("=" * 62)
    print(title)
    print("=" * 62)


def show_blocks(m):
    """把一条消息的 content 与 content_blocks 打印出来。"""
    print(f"[{type(m).__name__}] content = {str(m.content)[:70]!r}")
    blocks = getattr(m, "content_blocks", None)
    if blocks is None:
        print("    (无 content_blocks 属性)")
        return
    if not blocks:
        print("    content_blocks = []")
        return
    for i, b in enumerate(blocks):
        brief = {k: str(v)[:56] for k, v in b.items()}
        print(f"    block[{i}] {brief}")


# ---------- 订单工具（贴近客服工单场景） ----------
@tool
def get_order_status(order_id: str) -> str:
    """按订单号查询物流状态。"""
    db = {
        "A1001": "订单 A1001：已发货，预计明天送达",
        "A1002": "订单 A1002：运输异常，滞留南昌转运中心",
    }
    return db.get(order_id, f"订单 {order_id}：查无此单")


# =====================================================================
# 1. 一轮真实交互：text 和 tool_call 可以同时装在一条 assistant 消息里
# =====================================================================
section("1. 一轮真实交互：逐条消息看 content 与 content_blocks")

tracer = TraceModelCalls(label="第04篇 trace：内容块拆解（工具轮）")
# system prompt 引导模型"边说边调"——这不是假数据，是真实一轮请求
agent = create_agent(
    model=make_model(),
    tools=[get_order_status],
    system_prompt="调用任何工具前，必须先用一句话向用户说明你要做什么。",
    middleware=[tracer.as_middleware()],
)
result = agent.invoke(
    {"messages": [HumanMessage(content="帮我查订单 A1001 到哪了，判断要不要转人工")]},
    config={"callbacks": [tracer.as_callback()]},
)
for m in result["messages"]:
    show_blocks(m)

ai1 = next(m for m in result["messages"] if isinstance(m, AIMessage) and m.tool_calls)
print()
print(f">>> 观察点：第 1 条 AIMessage 的块序列 = {[b['type'] for b in ai1.content_blocks]}")
print(">>> content 字段只是 text 块的镜像，tool_call 不在 content 里，")
print(">>> 要拿全量内容必须走 content_blocks。")

# =====================================================================
# 2. reasoning 块：思考与正文，一条消息里前后两块
# =====================================================================
section("2. reasoning 块：deepseek-reasoner 的思考落在哪")

from dotenv import load_dotenv
import os

load_dotenv(ROOT / ".env")

# 同一个 DeepSeek 端点，两种模型类，结果不同——先看通用类
from langchain_openai import ChatOpenAI
from langchain_deepseek import ChatDeepSeek

question = [HumanMessage(content="9.11 和 9.9 谁大？先想清楚再回答，最后一句话给结论")]

generic = ChatOpenAI(
    model="deepseek-reasoner",
    api_key=os.environ["DEEPSEEK_API_KEY"],
    base_url=DEEPSEEK_BASE_URL,
    temperature=0,
    timeout=120,
)
ai_generic = generic.invoke(question)
print("[ChatOpenAI + deepseek-reasoner]")
show_blocks(ai_generic)
print(f"    additional_kwargs keys = {list(ai_generic.additional_kwargs.keys())}")

reasoner = ChatDeepSeek(
    model="deepseek-reasoner",
    api_key=os.environ["DEEPSEEK_API_KEY"],
    temperature=0,
    timeout=120,
)
ai_ds = reasoner.invoke(question)
print()
print("[ChatDeepSeek + deepseek-reasoner]")
show_blocks(ai_ds)

block_types = [b["type"] for b in ai_ds.content_blocks]
print()
print(f">>> 观察点：ChatDeepSeek 的块序列 = {block_types}")
print(">>> reasoning 块在前、text 块在后——先思考后正文，块顺序即时间顺序。")
print(">>> 同一个端点、同一个响应，通用 ChatOpenAI 直接丢掉 reasoning_content，")
print(">>> provider 专属字段要 provider 专属模型类才能映射成块。")

# =====================================================================
# 3. ToolMessage 与 artifact：给模型读的短摘要，给程序用的原始大件
# =====================================================================
section("3. artifact：不进 content_blocks 的独立属性")

# 手工构造一条带 artifact 的 ToolMessage（场景：物流网关返回原始报文）
tool_msg = ToolMessage(
    content="订单 A1001：已发货，预计明天送达",
    tool_call_id=ai1.tool_calls[0]["id"],
    artifact={
        "raw_payload": {
            "order_id": "A1001",
            "status": "shipped",
            "eta": "2026-12-14",
            "carrier": "STO",
            "trace": [
                {"time": "2026-12-12 09:12", "event": "揽收"},
                {"time": "2026-12-12 21:40", "event": "到达杭州转运中心"},
            ],
        },
        "fetched_at": "2026-12-13T10:00:00+08:00",
    },
)
print("[ToolMessage]")
show_blocks(tool_msg)
print(f"    .artifact = {json.dumps(tool_msg.artifact, ensure_ascii=False)[:90]}...")
print()
print(">>> artifact 没有出现在 content_blocks 里——它是消息的独立字段。")
print(">>> content（'已发货，预计明天送达'）是给模型读的短摘要，")
print(">>> artifact（原始报文）是给下游程序用的，不占模型上下文窗口。")

# =====================================================================
# 4. OpenAI 标准 message 剖析：请求体三种角色 + 响应体原始 JSON
# =====================================================================
section("4. OpenAI 标准格式剖析：块 -> 请求体/响应体的原始 JSON")

print("--- 4.1 请求体：三种角色消息的 OpenAI 原始形状 ---")
# 把这一轮真实交互的三条消息转成 OpenAI 格式，就是发给端点的 messages 数组原样
openai_msgs = convert_to_openai_messages(
    [
        HumanMessage(content="帮我查订单 A1001 到哪了，判断要不要转人工"),
        ai1,
        tool_msg,
    ]
)
for om in openai_msgs:
    print(json.dumps(om, ensure_ascii=False)[:220])

print()
print(">>> 三种角色三种形状：")
print("    user:     {\"role\": \"user\", \"content\": \"字符串\"}")
print("    assistant: content 是字符串 + tool_calls 是数组，两个字段平级")
print("    tool:     {\"role\": \"tool\", \"content\": 字符串, \"tool_call_id\": 对应调用 id}")
print(">>> content_blocks 的块，在请求体里被拆回了这三个字段——块是 LangChain")
print(">>> 的统一视图，线上一旦出了进程，仍然是这份朴素的 JSON。")

print()
print("--- 4.2 响应体：真实 HTTP 返回的 choices[0].message ---")
# 直接打端点，绕开任何 SDK，看 wire format 原形
import httpx
from dotenv import load_dotenv as _ld

_ld(ROOT / ".env")

_tools_def = [{
    "type": "function",
    "function": {
        "name": "get_order_status",
        "description": "按订单号查询物流状态。",
        "parameters": {
            "type": "object",
            "properties": {"order_id": {"type": "string", "description": "订单编号"}},
            "required": ["order_id"],
        },
    },
}]
_r = httpx.post(
    f"{DEEPSEEK_BASE_URL}/chat/completions",
    headers={"Authorization": "Bearer " + os.environ["DEEPSEEK_API_KEY"]},
    json={
        "model": "deepseek-chat",
        "messages": [
            {"role": "system", "content": "调用任何工具前，必须先用一句话向用户说明你要做什么。"},
            {"role": "user", "content": "帮我查订单 A1001 到哪了，判断要不要转人工"},
        ],
        "tools": _tools_def,
        "temperature": 0,
    },
    timeout=120,
)
_msg = _r.json()["choices"][0]["message"]
print("message keys =", list(_msg.keys()))
print(json.dumps(_msg, ensure_ascii=False, indent=1)[:520])
print()
print(">>> tool_calls[].function.arguments 是 JSON 字符串，不是对象——")
print(">>> '{\"order_id\": \"A1001\"}' 外面那层引号就是证据。客户端必须自己")
print(">>> json.loads 才能拿到参数；第 05 篇会看到流式下它按分片逐段到达。")
print(">>> content（'我先帮你查询…'）和 tool_calls 平级共存，")
print(">>> 对应上一节块序列里的 [text, tool_call]。")

print()
print("--- 4.3 响应体：reasoner 的 reasoning_content 在哪 ---")
_r2 = httpx.post(
    f"{DEEPSEEK_BASE_URL}/chat/completions",
    headers={"Authorization": "Bearer " + os.environ["DEEPSEEK_API_KEY"]},
    json={
        "model": "deepseek-reasoner",
        "messages": [{"role": "user", "content": "9.11 和 9.9 谁大？先想清楚再回答，最后一句话给结论"}],
        "temperature": 0,
        "max_tokens": 600,
    },
    timeout=120,
)
_msg2 = _r2.json()["choices"][0]["message"]
print("message keys =", list(_msg2.keys()))
print("reasoning_content =", repr((_msg2.get("reasoning_content") or "")[:64]) + "...")
print("content           =", repr((_msg2.get("content") or "")[:64]) + "...")
print()
print(">>> reasoning_content 是和 content 平级的顶层字段——它不在 content")
print(">>> 里，也不在什么 choices[0].reasoning 里。OpenAI 标准格式里没有")
print(">>> 这个字段，是 DeepSeek 的扩展；SDK 转换层漏接它，思考就静默丢失。")

print()
print(">>> 汇总对照表（块 -> 线上字段）：")
print("    text 块        -> assistant.content / tool.content（字符串）")
print("    tool_call 块   -> assistant.tool_calls[]（function.name + arguments 字符串）")
print("    reasoning 块   -> assistant.reasoning_content（DeepSeek 扩展，标准里没有）")
print("    artifact       -> 不在 message JSON 里。它是 LangChain 在本地")
print("                      进程内挂在 ToolMessage 上的附加字段，")
print("                      根本不会发给大模型。")

# =====================================================================
# 5. 方法论与生产场景
# =====================================================================
section("5. 方法论与生产场景")

print("""判断线：拿到一条 AIMessage，别直接读 content，先按块分发——
  要渲染思考过程（折叠面板）  -> 找 type == "reasoning" 的块；
  要画工具调用时间线          -> 找 type == "tool_call" 的块（name + args + id）；
  要展示正文                  -> 找 type == "text" 的块；
  要落库 / 给下游系统用       -> 别翻块，直接读 ToolMessage.artifact。

三个容易踩的坑：
  1. content 是字符串镜像，只反映 text 块——只读 content 会漏掉
     tool_call 和 reasoning，这正是很多人调试 agent 时"看不见思考"的原因；
  2. 通用 ChatOpenAI 会静默丢掉 reasoning_content，不报错、不警告，
     换 provider 专属模型类（ChatDeepSeek）才有 reasoning 块；
  3. artifact 不发大模型——想让它进上下文，必须显式写进 content，
     这是"上下文窗口是稀缺资源"的自觉设计。

生产场景：客服工作台前端按块渲染——reasoning 折叠成"思考中…"面板，
tool_call 进操作时间线供审计，text 走打字机正文；物流网关的原始报文
放 artifact，落库系统直接取，不给模型看。这一次请求里，模型只看到
短摘要，程序拿到全量数据，两边各取所需。""")

# ---------- trace 双通道存档 ----------
tracer.print_report()
trace_path = HERE / "trace.json"
tracer.to_json(trace_path)
print(f"\ntrace 已存档: {trace_path.name}")
