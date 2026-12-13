"""
第 02 篇：工具是怎么绑上去的
============================================
对应文章：langchain1.x实战系列-手撕Agent，create_agent和工具调用深入跟踪

第 01 篇看清了"一次工具调用 = 两轮模型请求"。这一篇回答下一个问题：
你写的那个普通 Python 函数，凭什么大模型就知道它叫什么、干什么、要什么参数？
答完它之后，本地又是怎么在大模型说"调 get_order_status"时准确找到并执行的？

四件事，全部真跑出来：
  1. @tool 把一个带 docstring + 类型注解的函数变成什么 —— 打印它的 schema
  2. 这份 schema 怎么进到发给大模型的请求体 tools 字段 —— trace 抓真实交互
  3. ToolNode 怎么按 call 的 name 找到函数并执行 —— 源码+现场验证
  4. 工具多了怎么办 —— LLMToolSelectorMiddleware 先筛一轮

运行（在任意目录都行）：
  cd /Users/zhuxuemin/langchain1x
  .venv/bin/python articles/article_02_tool_binding/main.py
"""
import sys
import json
import inspect
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "_shared"))

from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from langchain_core.utils.function_calling import convert_to_openai_function
from langgraph.prebuilt import ToolNode
from langchain.agents import create_agent
from langchain.agents.middleware import LLMToolSelectorMiddleware

from common import make_model, TraceModelCalls

HERE = Path(__file__).resolve().parent


def sep(title):
    print("\n" + "=" * 64)
    print(title)
    print("=" * 64)


# ---- 1. 三个普通 Python 函数，用 @tool 变成工具 ----
@tool
def get_order_status(order_id: str, include_history: bool = False) -> str:
    """根据订单号查询订单状态。

    Args:
        order_id: 订单编号，例如 A1001。
        include_history: 是否附带物流历史。
    """
    return f"订单 {order_id}：已发货，预计明天送达"


@tool
def get_weather(city: str) -> str:
    """查询某个城市今天的天气。"""
    return f"{city}：晴，26°C"


@tool
def cancel_order(order_id: str) -> str:
    """取消指定订单。这个操作有副作用，需谨慎。"""
    return f"订单 {order_id} 已取消"


ALL_TOOLS = [get_order_status, get_weather, cancel_order]


def part1_schema():
    sep("一、@tool 把 Python 函数变成了什么")
    t = get_order_status
    print("函数名 -> name:", t.name)
    print("docstring -> description:")
    print("  ", repr(t.description))
    print("类型注解 -> args:")
    print("  ", json.dumps(t.args, ensure_ascii=False))
    print("\n转成 OpenAI function schema（这就是模型真正看到的）：")
    print(json.dumps(convert_to_openai_function(t), ensure_ascii=False, indent=2))


def part2_request():
    sep("二、这份 schema 怎么进请求体：真实 trace 抓 tools 字段")
    tracer = TraceModelCalls(label="第02篇 · 工具 schema 进请求体", record_full_schema=True)
    agent = create_agent(
        model=make_model(),
        tools=[get_order_status],
        middleware=[tracer.as_middleware()],
    )
    agent.invoke(
        {"messages": [HumanMessage(content="帮我查一下订单 A1001 到哪了")]},
        config={"callbacks": [tracer.as_callback()]},
    )
    # 只看第 1 轮发给模型的 tools 字段
    tools_field = tracer.rounds[0]["sent"]["tools"]
    print("第 1 轮请求体里的 tools 字段（OpenAI 标准 function 格式）：")
    print(json.dumps(tools_field, ensure_ascii=False, indent=2))
    print("\n消息数:", tracer.rounds[0]["sent"]["message_count"])
    print("模型返回 tool_calls:", tracer.rounds[0]["received"]["tool_calls"])
    # 存完整交互供文章引用
    payload = {
        "tools_field": tools_field,
        "round1_messages": tracer.rounds[0]["sent"]["messages"],
        "round1_response": tracer.rounds[0]["received"],
        "round2_messages": tracer.rounds[1]["sent"]["messages"],
        "round2_response": tracer.rounds[1]["received"],
        "token_usage": tracer.token_tracer.llm_calls,
    }
    (HERE / "trace.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return tracer


def part3_toolnode():
    sep("三、ToolNode 怎么按 name 找到函数并执行")

    # 现场验证：造一条模型返回的 tool_calls，放进最小图里让 ToolNode 执行
    node = ToolNode([get_order_status, get_weather, cancel_order])
    print("ToolNode 内部的按名索引 tools_by_name:")
    print("  ", list(node.tools_by_name.keys()))

    # ToolNode 是图节点，要装进图里跑（单独 invoke 缺图运行时的 config）
    from typing import Annotated
    import operator
    from langgraph.graph import StateGraph, START, END

    class State(dict):
        messages: Annotated[list, operator.add]

    def emit_call(_):
        return {"messages": [AIMessage(
            content="",
            tool_calls=[{"name": "get_weather", "args": {"city": "上海"}, "id": "call_test_weather"}],
        )]}

    graph = StateGraph(State)
    graph.add_node("emit", emit_call)
    graph.add_node("tools", node)
    graph.add_edge(START, "emit")
    graph.add_edge("emit", "tools")
    graph.add_edge("tools", END)
    result = graph.compile().invoke({"messages": []})
    tool_msg = result["messages"][-1]
    print("\n喂给它一个 call：name=get_weather, args={city: 上海}")
    print(" ToolNode 返回:", type(tool_msg).__name__, repr(tool_msg.content))
    print(" tool_call_id:", tool_msg.tool_call_id)

    # 源码佐证
    src = inspect.getsource(ToolNode.__init__)
    line = [l.strip() for l in src.split("\n") if "self._tools_by_name[tool_.name]" in l]
    print("\n源码（ToolNode.__init__）按工具 name 建索引：")
    print("   ", line[0] if line else "(未找到)")
    src2 = inspect.getsource(ToolNode._run_one)
    line2 = [l.strip() for l in src2.split("\n") if "tools_by_name.get" in l]
    print("源码（ToolNode._run_one）按 call 的 name 取工具：")
    print("   ", line2[0] if line2 else "(未找到)")
    return list(node._tools_by_name.keys()), tool_msg.content


def part4_selector():
    sep("四、工具多了怎么办：LLMToolSelectorMiddleware 先筛一轮")
    tracer = TraceModelCalls(label="第02篇 · 工具选择器", record_full_schema=True)
    selector = LLMToolSelectorMiddleware(model=make_model(), max_tools=1)
    agent = create_agent(
        model=make_model(),
        tools=ALL_TOOLS,
        middleware=[selector, tracer.as_middleware()],
    )
    result = agent.invoke(
        {"messages": [HumanMessage(content="上海今天天气怎么样")]},
        config={"callbacks": [tracer.as_callback()]},
    )
    # 选择器会把候选工具收窄，看主模型实际拿到几个工具
    print("原本给 agent 的工具:", [t.name for t in ALL_TOOLS])
    for i, r in enumerate(tracer.rounds, 1):
        names = [t.get("name") or t.get("function", {}).get("name") for t in r["sent"]["tools"]]
        print(f"第 {i} 轮主模型实际拿到的工具:", names)
    print("\n最终回答:", result["messages"][-1].content[:80])
    print("主模型轮次:", len(tracer.rounds), "  全部 LLM 调用(含选择器):", len(tracer.token_tracer.llm_calls))
    return [
        {"round": r["round"], "tools": [t.get("name") or t.get("function", {}).get("name") for t in r["sent"]["tools"]]}
        for r in tracer.rounds
    ]


if __name__ == "__main__":
    part1_schema()
    tracer = part2_request()
    keys, tool_result = part3_toolnode()
    selector_rounds = part4_selector()

    sep("汇总")
    print("三工具按名索引:", keys)
    print("ToolNode 现场执行结果:", tool_result)
    print("主模型 token:", [(c["prompt_tokens"], c["completion_tokens"]) for c in tracer.token_tracer.llm_calls])
