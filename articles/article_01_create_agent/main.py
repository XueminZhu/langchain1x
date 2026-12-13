"""
第 01 篇：create_agent 到底创建了什么
============================================
对应文章：《create_agent 到底创建了什么》

这篇文章要回答三件事，全部由下面这段代码真跑出来：
  1. "问一句 → 调工具 → 答结果"到底经过哪些消息？
  2. create_agent 返回的到底是什么？（打印图结构）
  3. agent 每一轮真正发给大模型什么、大模型回了什么？

运行（在任意目录都行）：
  cd /Users/zhuxuemin/langchain1x
  .venv/bin/python articles/article_01_create_agent/main.py
"""
import sys
from pathlib import Path

# 把公共模块目录纳入导入路径，这样从任意位置运行都能找到 common。
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "_shared"))

from langchain_core.tools import tool
from langchain_core.messages import HumanMessage
from langchain.agents import create_agent

from common import make_model, TraceModelCalls


# ---- 1. 定义一个最普通的 Python 函数，用 @tool 变成工具 ----
@tool
def get_order_status(order_id: str) -> str:
    """根据订单号查询订单状态。"""
    fake_db = {
        "A1001": "已发货，预计明天送达",
        "A1002": "已签收",
    }
    return fake_db.get(order_id, "未找到该订单")


def main():
    # ---- 2. 交互记录器：抓 agent 与大模型每一轮的真实交互 ----
    tracer = TraceModelCalls(label="第01篇 · create_agent 一次工具调用")

    # ---- 3. 创建 agent ----
    agent = create_agent(
        model=make_model(),
        tools=[get_order_status],
        middleware=[tracer.as_middleware()],
    )

    # ---- 4. create_agent 返回的到底是什么？把图打出来 ----
    print("=" * 60)
    print("一、create_agent 返回的对象")
    print("=" * 60)
    print("类型:", type(agent))
    graph = agent.get_graph()
    print("节点:", list(graph.nodes.keys()))
    print("边:")
    for edge in graph.edges:
        print(f"  {edge.source} -> {edge.target}")

    # ---- 5. 真正跑一次 ----
    print("\n" + "=" * 60)
    print("二、跑一次：问一句 → 调工具 → 答结果")
    print("=" * 60)
    result = agent.invoke(
        {"messages": [HumanMessage(content="帮我查一下订单 A1001 到哪了")]},
        # 官方 trace callback：抓每次 LLM 调用的 token 用量
        config={"callbacks": [tracer.as_callback()]},
    )
    print("\n最终消息序列:")
    for i, m in enumerate(result["messages"]):
        tc = getattr(m, "tool_calls", None)
        extra = f"  tool_calls={[t['name'] for t in tc]}" if tc else ""
        print(f"  [{i}] {type(m).__name__}: {str(m.content)[:70]!r}{extra}")

    # ---- 6. 打印底层与大模型的真实交互 ----
    print("\n")
    tracer.print_report()
    # 交互记录写进本篇文件夹，供文章引用。
    tracer.to_json(Path(__file__).resolve().parent / "trace.json")


if __name__ == "__main__":
    main()
