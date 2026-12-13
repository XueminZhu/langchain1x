"""
第 01 篇配套：把真实交互摊成 OpenAI 标准 message 格式
==========================================================
同一个查订单例子，底层和大模型之间来来回回两条消息序列。
这里用 LangChain 官方的 convert_to_openai_messages，把 trace.json 里
真实记录的两轮交互转成 OpenAI Chat Completions 的标准 message 格式，
看清楚两类返回的区别：
  - tools 调用：assistant 消息带 tool_calls，content 常为空
  - answer 调用：assistant 消息只有 content，没有 tool_calls

数据来源：同目录 trace.json（由 main.py 真跑 trace 拦截得到）
运行：
  cd /Users/zhuxuemin/langchain1x
  .venv/bin/python articles/article_01_create_agent/openai_messages.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "_shared"))

from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from langchain_core.messages.utils import convert_to_openai_messages
from langchain_core.utils.function_calling import convert_to_openai_function
from langchain_core.tools import tool

HERE = Path(__file__).resolve().parent
trace = json.loads((HERE / "trace.json").read_text(encoding="utf-8"))


# 用真实的工具定义生成 tools schema（和 create_agent 交给模型的一致）
@tool
def get_order_status(order_id: str) -> str:
    """根据订单号查询订单状态。"""
    return ""


TOOLS_SCHEMA = [{"type": "function", "function": convert_to_openai_function(get_order_status)}]


def rebuild(round_data):
    """把 trace.json 里记录的消息，还原成 LangChain 消息对象。"""
    out = []
    for m in round_data["sent"]["messages"]:
        if m["type"] == "HumanMessage":
            out.append(HumanMessage(content=m["content"]))
        elif m["type"] == "AIMessage":
            tc = [
                {"name": t["name"], "args": t["args"], "id": t["id"], "type": "tool_call"}
                for t in m.get("tool_calls", [])
            ]
            out.append(AIMessage(content=m["content"], tool_calls=tc))
        elif m["type"] == "ToolMessage":
            out.append(ToolMessage(content=m["content"], tool_call_id=m["tool_call_id"]))
    return out


def section(title):
    print("\n" + "=" * 64)
    print(title)
    print("=" * 64)


r1, r2 = trace["rounds"][0], trace["rounds"][1]

section("本例共用的 tools 定义（两轮都带上）")
print(json.dumps(TOOLS_SCHEMA, ensure_ascii=False, indent=2))

section("第 1 轮 请求 messages —— 用户问题（此时还没答案）")
print(json.dumps(convert_to_openai_messages(rebuild(r1)), ensure_ascii=False, indent=2))

section("第 1 轮 返回 message —— tools 调用（模型请求执行函数）")
rec1 = r1["received"]
resp1 = {
    "role": "assistant",
    "content": rec1["content"] or None,
    "tool_calls": [
        {
            "id": t["id"],
            "type": "function",
            "function": {"name": t["name"], "arguments": json.dumps(t["args"], ensure_ascii=False)},
        }
        for t in rec1["tool_calls"]
    ],
}
print(json.dumps(resp1, ensure_ascii=False, indent=2))

section("第 2 轮 请求 messages —— 带上工具结果，共 3 条")
print(json.dumps(convert_to_openai_messages(rebuild(r2)), ensure_ascii=False, indent=2))

section("第 2 轮 返回 message —— answer 调用（模型给出最终答案）")
rec2 = r2["received"]
resp2 = {"role": "assistant", "content": rec2["content"]}
print(json.dumps(resp2, ensure_ascii=False, indent=2))

section("两类返回的区别")
print("tools 调用：assistant 消息里有 tool_calls，content 常为空 —— 模型要你先去执行函数")
print("answer 调用：assistant 消息里只有 content，没有 tool_calls —— 这就是最终答案")
print("agent 的循环判断：看返回的 assistant 消息有没有 tool_calls，有就执行工具再回来，没有就结束。")

# 存档
payload = {
    "tools": TOOLS_SCHEMA,
    "round1_request": convert_to_openai_messages(rebuild(r1)),
    "round1_response": resp1,
    "round2_request": convert_to_openai_messages(rebuild(r2)),
    "round2_response": resp2,
}
(HERE / "openai_messages.json").write_text(
    json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
)
