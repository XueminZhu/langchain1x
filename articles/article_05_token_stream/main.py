"""
第二季第 05 篇：那个「一个字一个字冒出来」，是 token 流不是动画
====================================================================

五个部分，每部分都真跑通：

  1. invoke：一次给全——记下总耗时，作为对比基准；
  2. stream_mode="messages"：逐块到达——首块什么时候来、
     文本怎么分片、工具调用的参数怎么一片一片拼出来；
  3. stream_mode="updates"：节点级更新——agent 图的每一步各报一次；
  4. stream_mode="custom"：工具里用 get_stream_writer 写自定义进度，
     长任务"正在做什么"不必等工具返回；
  5. OpenAI 流式格式剖析：httpx 直打端点看 SSE chunk 原形——
     delta 分片、tool_calls 按 index 归并、finish_reason 判断线、
     reasoning_content 独立分片流；
  6. 方法论与生产场景总结。

trace 双通道（第一季第 22 篇口径）：
  - wrap_model_call：抓每一轮组装后发给模型的最终消息与工具清单；
  - BaseTracer：抓每次 LLM 调用的 token_usage。
"""
import json
import os
import time
from pathlib import Path

from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langgraph.config import get_stream_writer

from articles._shared.common import DEEPSEEK_BASE_URL, ROOT, TraceModelCalls, make_model

HERE = Path(__file__).parent


def section(title: str):
    print()
    print("=" * 62)
    print(title)
    print("=" * 62)


@tool
def get_order_status(order_id: str) -> str:
    """按订单号查询物流状态。"""
    writer = get_stream_writer()          # 工具内写自定义进度（第 4 部分用）
    writer({"progress": f"已收到查询请求 {order_id}"})
    time.sleep(0.5)                       # 模拟物流网关耗时
    writer({"progress": "物流网关已返回"})
    return "订单 A1001：已发货，预计明天送达"


# =====================================================================
# 1. invoke：一次给全
# =====================================================================
section("1. invoke：等模型把话说完，一次给全")

tracer = TraceModelCalls(label="第05篇 trace：token 流（工具轮 + 正文轮）")
agent = create_agent(
    model=make_model(),
    tools=[get_order_status],
    middleware=[tracer.as_middleware()],
)
question = {"messages": [HumanMessage(content="帮我查订单 A1001 到哪了，判断要不要转人工")]}

t0 = time.time()
result = agent.invoke(question, config={"callbacks": [tracer.as_callback()]})
invoke_cost = time.time() - t0
print(f"invoke 总耗时: {invoke_cost:.2f}s（期间前端一片空白，只能转圈）")
print(f"最终回答: {result['messages'][-1].content[:60]!r}")

# =====================================================================
# 2. stream_mode="messages"：逐块到达
# =====================================================================
section("2. stream_mode='messages'：一个 token 一块，首块来得比你想的早")

t0 = time.time()
first_text_at = None
first_tool_at = None
text_parts = []
tool_arg_parts = []
n_text = n_tool = 0
sample_lines = []

for chunk, meta in agent.stream(question, stream_mode="messages",
                                config={"callbacks": [tracer.as_callback()]}):
    now = time.time() - t0
    tcc = getattr(chunk, "tool_call_chunks", None)
    if tcc:
        n_tool += 1
        if first_tool_at is None:
            first_tool_at = now
        arg = tcc[0].get("args") or ""
        name = tcc[0].get("name")
        tool_arg_parts.append(arg)
        if name:
            sample_lines.append(f"{now:.2f}s [tool_call 块] name={name}")
        elif arg:
            sample_lines.append(f"{now:.2f}s [tool_call 块] args 分片: {arg!r}")
    elif chunk.content:
        n_text += 1
        if first_text_at is None:
            first_text_at = now
        text_parts.append(chunk.content)
        if n_text <= 5:
            sample_lines.append(f"{now:.2f}s [text 块] {chunk.content!r}")

print(f"首块(text): {first_text_at:.2f}s | 首块(tool_call): {first_tool_at:.2f}s")
print(f"共 {n_text} 个文本块, {n_tool} 个工具调用分片")
print(f"完整回答: {''.join(text_parts)[:70]!r}")
print(f"工具参数拼接结果: {''.join(tool_arg_parts)!r}")
print()
print("--- 分片到达时序（节选）---")
for ln in sample_lines[:14]:
    print(" ", ln)

# =====================================================================
# 3. stream_mode="updates"：节点级更新
# =====================================================================
section("3. stream_mode='updates'：agent 图每走一步报一次")

for update in agent.stream(question, stream_mode="updates"):
    for node, payload in update.items():
        msgs = payload.get("messages", []) if isinstance(payload, dict) else []
        kinds = [type(m).__name__ for m in msgs]
        extra = ""
        if msgs and getattr(msgs[-1], "tool_calls", None):
            extra = f" -> 调用 {[t['name'] for t in msgs[-1].tool_calls]}"
        print(f"[updates] 节点 {node}: 新增 {kinds}{extra}")
print(">>> model 节点发起工具调用，tools 节点执行并回灌，model 再总结——图的三步，各报一次。")

# =====================================================================
# 4. stream_mode="custom"：工具里的自定义进度
# =====================================================================
section("4. stream_mode='custom'：工具运行中也能发进度")

for event in agent.stream(question, stream_mode="custom"):
    print("[custom]", event)
print(">>> get_stream_writer() 在工具执行过程中写事件，前端进度条有了数据源，")
print(">>> 不用等工具跑完才知道它在干嘛。")

# =====================================================================
# 5. OpenAI 流式格式剖析：delta 分片的原形
# =====================================================================
section("5. OpenAI 流式格式剖析：delta 分片的原形")

print("--- 5.1 工具轮：SSE chunk 的真实演进 ---")
# 直打端点、绕开 SDK，看 wire format 上 chunk 长什么样
import httpx
from dotenv import load_dotenv as _ld

_ld(ROOT / ".env")

_chunk_log = []

with httpx.stream(
    "POST",
    f"{DEEPSEEK_BASE_URL}/chat/completions",
    headers={"Authorization": "Bearer " + os.environ["DEEPSEEK_API_KEY"]},
    json={
        "model": "deepseek-chat",
        "messages": [{"role": "user", "content": "帮我查订单 A1001 到哪了"}],
        "tools": [{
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
        }],
        "stream": True,
        "temperature": 0,
    },
    timeout=120,
) as r:
    _n = 0
    for line in r.iter_lines():
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if payload == "[DONE]":
            print(f"chunk{_n}: data: [DONE]")
            break
        d = json.loads(payload)
        ch = d["choices"][0]
        delta = ch.get("delta") or {}
        tc = delta.get("tool_calls")
        row = {
            "n": _n,
            "keys": list(delta.keys()),
            "tool": None,
            "finish": ch.get("finish_reason"),
        }
        if tc:
            t0 = tc[0]
            fn = t0.get("function") or {}
            row["tool"] = (t0.get("index"), t0.get("id"), fn.get("name"), fn.get("arguments"))
        _chunk_log.append(row)
        tool_str = ""
        if row["tool"]:
            idx, cid, name, frag = row["tool"]
            tool_str = f" | tool_call index={idx} id={cid} name={name} args={frag!r}"
        print(f"chunk{_n}: delta keys={row['keys']}{tool_str} | finish_reason={row['finish']}")
        _n += 1
        if _n > 14:
            print("...(后续分片同理，略)")
            break

print()
print(">>> 三个关键事实：")
print("    1. role 只在 chunk0 出现一次，之后每块 delta 只带增量内容；")
print("    2. id 和 name 只在分片首块出现，后续块 id=None、name=None，")
print("       客户端必须按 index 归并——LangChain 的 tool_call_chunks")
print("       就是这个归并过程的 Python 化；")
print("    3. finish_reason='tool_calls' 是轮次判断线：看到它就知道")
print("       该执行工具了，对应非流式响应里 message.tool_calls 非空。")

print()
print("--- 5.2 reasoner 轮：reasoning_content 也在流里 ---")
_kinds = []
with httpx.stream(
    "POST",
    f"{DEEPSEEK_BASE_URL}/chat/completions",
    headers={"Authorization": "Bearer " + os.environ["DEEPSEEK_API_KEY"]},
    json={
        "model": "deepseek-reasoner",
        "messages": [{"role": "user", "content": "1+1等于几？直接答"}],
        "stream": True,
        "max_tokens": 400,
    },
    timeout=120,
) as r:
    for line in r.iter_lines():
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if payload == "[DONE]":
            break
        d = json.loads(payload)
        ch = d["choices"][0]
        delta = ch.get("delta") or {}
        if ch.get("finish_reason"):
            print("finish_reason =", ch["finish_reason"])
        k = ("reasoning" if delta.get("reasoning_content")
             else "content" if delta.get("content")
             else str(list(delta.keys())))
        if not _kinds or _kinds[-1] != k:
            _kinds.append(k)

print("delta 内容类型演进:", " -> ".join(_kinds))
print()
print(">>> 思考内容以 delta.reasoning_content 独立分片，先于正文到达；")
print(">>> 首块 delta 三个键占位（值都是 None），末块带 finish_reason=stop。")
print(">>> 对照第 04 篇：非流式里 reasoning_content 与 content 平级，")
print(">>> 流式里两者也是两条独立分片流——统一视图的块，线上始终是字段。")

# =====================================================================
# 6. 方法论与生产场景
# =====================================================================
section("6. 方法论与生产场景")

print(f"""对照（本机 DeepSeek 实测）：invoke 总耗时 {invoke_cost:.2f}s，期间用户面对空白；
stream 模式首块 {first_text_at:.2f}s 就到——用户感知的等待时间从"全程"缩到"首块"。

判断线：前端那个"一个字一个字冒出来"，就是 stream_mode='messages' 的
text 块按到达顺序拼接，没有任何动画魔法。三种模式各管一层：
  messages -> token 级：打字机正文、工具参数分片（前端逐片拼 arguments）；
  updates  -> 节点级：画 agent 执行时间线（model -> tools -> model）；
  custom   -> 业务级：工具运行中的自定义进度事件。

两个容易踩的坑：
  1. stream 的块是 AIMessageChunk 不是 AIMessage，tool_calls 要用
     tool_call_chunks 分片拼，拼完的 arguments 才是完整 JSON；
  2. 工具执行期间 messages 流是静默的——网关查询这种秒级耗时
     必须靠 custom 事件补进度，否则前端又是一片空白。

生产场景：客服工作台的打字机正文用 messages；右侧"执行轨迹"面板
用 updates（模型发起调用、工具执行、模型总结各一格）；查物流、
查库存这类慢工具，用 custom 推"正在联系网关"的中间进度。三个流
可以一次订阅（stream_mode=['messages','updates','custom']），
第 06 篇的订单助手就是这么装的。""")

# ---------- trace 双通道存档 ----------
tracer.print_report()
trace_path = HERE / "trace.json"
tracer.to_json(trace_path)
print(f"\ntrace 已存档: {trace_path.name}")
