"""
第 03 篇：结构化输出 —— 一份 Pydantic 契约，把模型的回答锁成你要的形状
====================================================================
跑通四件事，全部是真实运行：

1. 定义契约：一个 Pydantic 模型，Field 的 description 和 Literal 枚举怎么写；
2. ToolStrategy 路线：契约被包装成一个「答题工具」，模型调它来交卷；
3. ProviderStrategy 路线：契约塞进请求体的 response_format，模型原生吐 JSON；
4. 语义边界：同样的「查无此单」，锁了枚举的契约填 unknown，
   不锁的契约让模型自由发挥成「查无此单」——下游 if 判断直接漏掉。

trace 双通道（复用 _shared/common.py）记录每一轮真实交互：
wrap_model_call 抓发给模型的 messages/tools，BaseTracer 抓 token_usage。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Literal

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # 工程根目录

from pydantic import BaseModel, Field

from langchain.agents import create_agent
from langchain.agents.structured_output import ProviderStrategy, ToolStrategy
from langchain_core.tools import tool

from articles._shared.common import TraceModelCalls, make_model

HERE = Path(__file__).resolve().parent

QUESTION = "帮我查订单 A1001 到哪了，判断要不要转人工"
QUESTION_LOST = "帮我查订单 A9999 到哪了，状态请如实判断"

# ---------- 契约 ----------
# 模型回答的"形状"就写在这里：字段、类型、每个字段的含义、状态的可选值。
# Literal 是语义锁——status 只能是这五个值之一，模型没有自由发挥的空间。

STATUS_VALUES = Literal["已下单", "已发货", "已签收", "运输异常", "unknown"]


class OrderReply(BaseModel):
    """客服回复订单查询时的结构化结果。"""

    order_id: str = Field(description="订单编号")
    status: STATUS_VALUES = Field(
        description="订单状态，查不到订单时只能填 unknown"
    )
    eta: str = Field(description="预计送达时间，查不到填 unknown")
    need_human: bool = Field(description="是否需要转人工")
    remark: str = Field(description="一句话备注")


class OrderReplyLoose(BaseModel):
    """对照契约：status 不锁枚举，其他字段与 OrderReply 完全一致。"""

    order_id: str = Field(description="订单编号")
    status: str = Field(description="订单状态")
    eta: str = Field(description="预计送达时间")
    need_human: bool = Field(description="是否需要转人工")
    remark: str = Field(description="一句话备注")


@tool
def get_order_status(order_id: str) -> str:
    """根据订单号查询订单状态。"""
    db = {
        "A1001": "已发货，预计明天送达，物流正常",
        "A9999": "查无此单",
    }
    return db.get(order_id, "查无此单")


# ---------- Part 1：契约本身就是一份 JSON Schema ----------

def part1_contract() -> dict:
    print("【第 1 部分】契约：一个 Pydantic 模型就是一份 JSON Schema")
    print("-" * 60)
    schema = OrderReply.model_json_schema()
    print(json.dumps(schema, ensure_ascii=False, indent=2))
    print()
    print("三个要素：字段类型（str/bool）锁住值的形式，")
    print("Field(description=...) 会原样进请求体给模型读，")
    print("Literal 锁住 status 只能取五个枚举值之一。")
    print()
    return schema


# ---------- Part 2：ToolStrategy —— 契约变成一个「答题工具」 ----------

def part2_tool_strategy() -> tuple[TraceModelCalls, object]:
    print("【第 2 部分】ToolStrategy：把契约包装成一个答题工具")
    print("-" * 60)
    tracer = TraceModelCalls(label="ToolStrategy 的真实交互")
    agent = create_agent(
        model=make_model(),
        tools=[get_order_status],
        response_format=ToolStrategy(OrderReply),
        middleware=[tracer.as_middleware()],
    )
    result = agent.invoke(
        {"messages": [{"role": "user", "content": QUESTION}]},
        config={"callbacks": [tracer.as_callback()]},
    )
    tracer.print_report()

    sr = result["structured_response"]
    print("最终 structured_response（OrderReply 实例）:")
    print(f"  {sr}")
    last = result["messages"][-1]
    print("最后一条消息类型:", type(last).__name__)
    print("最后一条消息 content:", repr(str(last.content))[:120])
    print("content_blocks 类型:", [b.get("type") for b in last.content_blocks])
    print()
    return tracer, sr


# ---------- Part 3：ProviderStrategy —— 契约进请求体的 response_format ----------

def part3_provider_strategy() -> tuple[TraceModelCalls, object]:
    print("【第 3 部分】ProviderStrategy：把契约塞进请求体的 response_format")
    print("-" * 60)
    tracer = TraceModelCalls(label="ProviderStrategy 的真实交互")
    agent = create_agent(
        model=make_model(),
        tools=[get_order_status],
        response_format=ProviderStrategy(OrderReply),
        middleware=[tracer.as_middleware()],
    )
    result = agent.invoke(
        {"messages": [{"role": "user", "content": QUESTION}]},
        config={"callbacks": [tracer.as_callback()]},
    )
    tracer.print_report()

    sr = result["structured_response"]
    print("最终 structured_response（OrderReply 实例）:")
    print(f"  {sr}")
    last = result["messages"][-1]
    print("最后一条消息类型:", type(last).__name__)
    print("最后一条消息 content（模型原生吐的 JSON）:")
    print(" ", repr(str(last.content))[:200])
    print()
    return tracer, sr


# ---------- Part 4：底层差异 —— 契约注入在哪一层 ----------

def part4_compare(tr_tool: TraceModelCalls, tr_provider: TraceModelCalls) -> dict:
    print("【第 4 部分】底层差异：契约注入在模型绑定层，middleware 看不见")
    print("-" * 60)
    report = {}
    for name, tr in (("ToolStrategy", tr_tool), ("ProviderStrategy", tr_provider)):
        rounds = []
        for e in tr.rounds:
            rounds.append(
                {
                    "round": e["round"],
                    "tools_visible_to_middleware": [
                        t["name"] for t in e["sent"]["tools"]
                    ],
                    "message_count": e["sent"]["message_count"],
                    "received_tool_calls": [
                        t["name"] for t in e["received"]["tool_calls"]
                    ],
                }
            )
        tokens = tr.token_tracer.llm_calls
        report[name] = {
            "rounds": rounds,
            "tokens": tokens,
            "total_tokens": sum(c["total_tokens"] or 0 for c in tokens),
        }
        print(f"{name}: 共 {len(tr.rounds)} 轮模型调用")
        for r in rounds:
            print(
                f"  第{r['round']}轮 middleware 可见的 tools={r['tools_visible_to_middleware']}"
                f"  msgs={r['message_count']}  返回tool_calls={r['received_tool_calls']}"
            )
        print(f"  token: {[(c['prompt_tokens'], c['completion_tokens']) for c in tokens]}"
              f"  合计 {report[name]['total_tokens']}")
    print()
    print("关键事实：两份 trace 里 tools 始终只有 get_order_status，")
    print("看不到 OrderReply——契约不是 middleware 层的功能，是 bind 层注入的。")
    print()
    return report


# ---------- Part 5：语义边界 —— 格式对 ≠ 语义对 ----------

def part5_semantics() -> dict:
    print("【第 5 部分】语义边界：锁了枚举，模型才不会自由发挥")
    print("-" * 60)
    print("同一个问题（订单 A9999 查无此单），两份契约对比：")
    print()

    agent_locked = create_agent(
        model=make_model(), tools=[get_order_status],
        response_format=ToolStrategy(OrderReply),
    )
    r_locked = agent_locked.invoke({"messages": [{"role": "user", "content": QUESTION_LOST}]})
    sr_locked = r_locked["structured_response"]
    print("Literal 锁枚举的 OrderReply:")
    print(f"  status={sr_locked.status!r}  eta={sr_locked.eta!r}  need_human={sr_locked.need_human}")
    print(f"  remark={sr_locked.remark!r}")
    print()

    agent_loose = create_agent(
        model=make_model(), tools=[get_order_status],
        response_format=ToolStrategy(OrderReplyLoose),
    )
    r_loose = agent_loose.invoke({"messages": [{"role": "user", "content": QUESTION_LOST}]})
    sr_loose = r_loose["structured_response"]
    print("status 用裸 str 的 OrderReplyLoose:")
    print(f"  status={sr_loose.status!r}  eta={sr_loose.eta!r}  need_human={sr_loose.need_human}")
    print(f"  remark={sr_loose.remark!r}")
    print()

    print("两份都通过了 Pydantic 校验——格式都是对的。但语义上：")
    print("  锁枚举版 status='unknown'，下游 if status == 'unknown' 能接住；")
    print("  裸 str 版模型自由发挥成 '查无此单'，同一个分支判断直接漏掉。")
    print("格式由契约锁住，语义靠 Literal 枚举 + description 锁住——缺一不可。")
    print()
    return {
        "locked": sr_locked.model_dump(),
        "loose": sr_loose.model_dump(),
    }


def main() -> None:
    schema = part1_contract()
    tr_tool, sr_tool = part2_tool_strategy()
    tr_provider, sr_provider = part3_provider_strategy()
    compare = part4_compare(tr_tool, tr_provider)
    contrast = part5_semantics()

    payload = {
        "question": QUESTION,
        "question_lost": QUESTION_LOST,
        "contract_schema": schema,
        "structured_response_tool": sr_tool.model_dump() if hasattr(sr_tool, "model_dump") else str(sr_tool),
        "structured_response_provider": sr_provider.model_dump() if hasattr(sr_provider, "model_dump") else str(sr_provider),
        "strategy_compare": compare,
        "semantics_contrast": contrast,
        "trace_tool_strategy": {"rounds": tr_tool.rounds, "token_usage": tr_tool.token_tracer.llm_calls},
        "trace_provider_strategy": {"rounds": tr_provider.rounds, "token_usage": tr_provider.token_tracer.llm_calls},
    }
    out = HERE / "trace.json"
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"trace 已存档 -> {out}")


if __name__ == "__main__":
    main()
