"""
第二季第 06 篇：能查订单、按契约吐结果、边生成边推送的订单助手（单元一综合实战）
================================================================================

把 01–05 五篇装起来，真跑一遍完整会话：

  - 01/02 篇的工具调用：get_order_status 注册、绑定、被模型认出来；
  - 03 篇的契约：response_format=ToolStrategy(OrderReply)，落库字段不再靠猜；
  - 04 篇的块结构：流里到达的就是 text / tool_call / reasoning 那些块；
  - 05 篇的 token 流：三个 stream_mode 一起订阅，模拟前端边生成边消费。

场景：客服工作台的订单助手。用户问"查订单 A1001 到哪了，判断要不要转人工"，
前端打字机显示正文、右侧面板画执行轨迹、慢工具推中间进度，最后按契约
落库（status / need_human 直接进 if 分支）。

trace 双通道（第一季第 22 篇口径）照常记录。
"""
import json
import time
from pathlib import Path
from typing import Literal

from langchain.agents import create_agent
from langchain.agents.structured_output import ToolStrategy
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langgraph.config import get_stream_writer
from pydantic import BaseModel, Field

from articles._shared.common import TraceModelCalls, make_model

HERE = Path(__file__).parent


def section(title: str):
    print()
    print("=" * 62)
    print(title)
    print("=" * 62)


# =====================================================================
# 1. 组装：工具（01/02）+ 契约（03）
# =====================================================================
section("1. 组装：三样东西，各来自前面某一篇")


class OrderReply(BaseModel):
    """03 篇的契约：落库字段由它锁住。"""
    order_id: str = Field(description="订单编号")
    status: Literal["已下单", "已发货", "已签收", "运输异常", "unknown"] = Field(
        description="订单状态，查不到订单时只能填 unknown")
    need_human: bool = Field(description="是否需要转人工")
    remark: str = Field(description="一句话备注")


@tool
def get_order_status(order_id: str) -> str:
    """按订单号查询物流状态。"""
    writer = get_stream_writer()          # 05 篇：工具内推业务进度
    writer({"progress": f"已收到查询请求 {order_id}"})
    time.sleep(0.4)                       # 模拟物流网关耗时
    writer({"progress": "物流网关已返回"})
    return "订单 A1001：已发货，预计明天送达"


tracer = TraceModelCalls(label="第06篇 trace：订单助手完整会话")
agent = create_agent(
    model=make_model(),
    tools=[get_order_status],
    system_prompt="调用任何工具前，先用一句话告诉用户你要做什么。",
    response_format=ToolStrategy(OrderReply),   # 03 篇：答题工具策略
    middleware=[tracer.as_middleware()],
)
print("组件清单：")
print("  - 工具 get_order_status        <- 01/02 篇（注册、绑定、被认出来）")
print("  - 契约 OrderReply + ToolStrategy <- 03 篇（格式锁在绑定层）")
print("  - 块结构 content_blocks        <- 04 篇（流里到达的就是那些块）")
print("  - 三个 stream_mode             <- 05 篇（token / 节点 / 业务进度）")

# =====================================================================
# 2. 完整跑一遍：三个流一起订阅，模拟前端消费
# =====================================================================
section("2. 完整会话：三个流一起订阅，前端这样消费")

question = {"messages": [HumanMessage(content="查订单 A1001 到哪了，判断要不要转人工")]}
t0 = time.time()

typewriter = []          # 打字机正文（messages 的 text 块，仅 model 节点）
timeline = []            # 执行轨迹（updates 的节点）
progress = []            # 进度条（custom 事件）
tool_arg = []            # 工具参数分片（tool_call_chunks）
contract_receipt = None  # 契约回执（"Returning structured response..."）
final_state = None

for mode, payload in agent.stream(
        question,
        stream_mode=["messages", "updates", "custom", "values"],
        config={"callbacks": [tracer.as_callback()]},
):
    now = time.time() - t0
    if mode == "messages":
        chunk, meta = payload
        node = meta.get("langgraph_node")
        tcc = getattr(chunk, "tool_call_chunks", None)
        if tcc and tcc[0].get("args"):
            tool_arg.append(tcc[0]["args"])
            print(f"{now:.2f}s [流·messages] 工具参数分片: {tcc[0]['args']!r}")
        elif chunk.content and str(chunk.content).startswith("Returning structured response"):
            # 实战才会暴露：契约轮的 ToolMessage 回执也流出来了，
            # 不认出来就会混进打字机正文（04 篇讲过这条消息的作用）
            contract_receipt = str(chunk.content)
            print(f"{now:.2f}s [流·messages] 契约回执: {contract_receipt[:60]!r}…")
        elif node == "model" and chunk.content:
            typewriter.append(chunk.content)
            print(f"{now:.2f}s [流·messages] 正文: {chunk.content!r}")
    elif mode == "updates":
        for node_name, _ in (payload or {}).items():
            timeline.append(node_name)
            print(f"{now:.2f}s [流·updates ] 节点完成: {node_name}")
    elif mode == "custom":
        progress.append(payload)
        print(f"{now:.2f}s [流·custom  ] 进度: {payload}")
    elif mode == "values":
        final_state = payload

# =====================================================================
# 3. 前端拿到的东西 & 契约落库
# =====================================================================
section("3. 会话结束：前端各面板的内容与契约落库")

print(f"总耗时 {time.time() - t0:.2f}s，四个流全部消费完毕。")
print()
print("--- 打字机正文（messages·text 块拼接，已滤掉契约回执）---")
print("".join(typewriter)[:100])
print()
print("--- 契约回执（04 篇那条 Returning structured response）---")
print((contract_receipt or "(无)")[:100])
print()
print("--- 执行轨迹（updates 节点序列）---")
print(" -> ".join(timeline) if timeline else "(无)")
print()
print("--- 进度条（custom 事件）---")
for p in progress:
    print(" ", p)
print()
print("--- 工具参数分片拼接（tool_call_chunks）---")
print(''.join(tool_arg))
print()
sr = (final_state or {}).get("structured_response")
print("--- 契约落库（structured_response，03 篇的 OrderReply）---")
print(f"类型: {type(sr).__name__}")
print(f"order_id={sr.order_id}  status={sr.status!r}  need_human={sr.need_human}")
print(f"remark: {sr.remark[:60]}")
print()
print(">>> 下游分支直接写：")
if sr.status == "unknown":
    print("    status == 'unknown' -> 走\"查无此单，人工核实\"分支（本单未命中）")
else:
    print(f"    status == {sr.status!r} -> 正常物流分支；need_human={sr.need_human} -> 不转人工")
print(">>> 落库不用正则抠字段：类型、枚举都是契约保证的。")

# =====================================================================
# 4. 全链路复盘
# =====================================================================
section("4. 全链路复盘：一次请求从输入到流式输出")

print("""用户输入 "查订单 A1001 到哪了，判断要不要转人工"
  │
  ├─ ① create_agent 把消息组装好（system_prompt + HumanMessage）
  ├─ ② model 节点请求大模型 —— text + tool_call 分片流式到达（05 篇）
  │      前端：打字机开始走，工具参数按 index 逐片拼
  ├─ ③ tools 节点执行 get_order_status —— custom 进度事件到达（05 篇）
  │      前端：进度条从"转圈"变"已联系网关"
  ├─ ④ model 节点总结 —— updates 报节点完成（05 篇）
  ├─ ⑤ 契约轮：模型调用 OrderReply 答题工具 —— 参数分片拼出 JSON（03 篇）
  │      框架截下调用，解析成 OrderReply 实例（04 篇：ToolMessage 回执）
  └─ ⑥ values 末态：structured_response 就绪 —— 下游按契约落库

一层没多的：01/02 管工具认得出来，03 管结果形状，04 管块在消息哪块，
05 管这些块什么时候到。单元一五篇正好是一张图。""")

# =====================================================================
# 5. 方法论与单元收官
# =====================================================================
section("5. 方法论与单元收官")

print("""把单元一收成一条装配线：
  工具契约（01/02）让模型会用你的函数；
  回答契约（03）让结果有固定形状；
  块结构（04）让程序拿到全量动作；
  token 流（05）让用户第一时间看到进展；
  本篇把它们拧成一个能上线的订单助手。

三个值得带走的经验：
  1. 前端订阅要分层：正文、轨迹、进度三个流各管一层，别用一个
     stream_mode 硬扛所有展示需求；
  2. 契约轮也走流：OrderReply 的参数照样一片片到，前端识别 name
     是契约类名的 tool_call_chunks，就能在结构化应答时也画进度；
  3. values 末态拿结构化结果：stream 里最后取一次 state，
     structured_response 就在里面，不必再 invoke 一遍。

生产场景：这就是一个客服工单系统 agent 的骨架——落库字段由契约
保证、报表口径由枚举保证、慢工具有进度、前端有打字机。下一单元
讲 1.x 真正的精华：middleware。同一个 agent 循环里，七个钩子按什么
顺序跑、怎么改写一次请求，从 07 篇开始。""")

# ---------- trace 双通道存档 ----------
tracer.print_report()
trace_path = HERE / "trace.json"
tracer.to_json(trace_path)
print(f"\ntrace 已存档: {trace_path.name}")
