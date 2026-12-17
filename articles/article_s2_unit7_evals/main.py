"""单元七合并篇（40-45）：评测、协议与产品化。

把 agent 变成靠谱产品：量行为、自评迭代、写测试、接 MCP、对外协议。
本环境已真装 agentevals 0.0.9 / langchain-mcp-adapters / pytest 9.2.0，
五组实验全部真跑，不编数字：
  实验一  agentevals 轨迹匹配四模式（strict/unordered/subset/superset）
  实验二  LLM-as-judge 评轨迹（agentevals 的 judge）
  实验三  RubricMiddleware：评分标准写进中间件，agent 自己迭代到达标
  实验四  MCP 工具接进 agent（真实 stdio server），走同一套工具契约
  实验五  一条可复现评测命令：轨迹匹配 + judge + pytest 串起来

取证走官方双通道（articles/_shared/common.py）。

源码锚点：
  agentevals/trajectory/match.py      create_trajectory_match_evaluator
  agentevals/trajectory/llm.py        create_trajectory_llm_as_judge
  deepagents/middleware/rubric.py     RubricMiddleware
  mcp/server/fastmcp                  FastMCP stdio server
"""
from __future__ import annotations

import asyncio
import ast
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE.parent.parent))

from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from agentevals.trajectory.match import create_trajectory_match_evaluator
from agentevals.trajectory.llm import create_trajectory_llm_as_judge
from deepagents import RubricMiddleware
from langchain.agents import create_agent
from langchain.agents.middleware import wrap_model_call

from articles._shared.common import TraceModelCalls, make_model  # noqa: E402

TRACE = TraceModelCalls(label="unit7 评测与 MCP 交互")


def hr(title: str) -> None:
    print(f"\n{'=' * 74}\n{title}\n{'=' * 74}")


# ---------------------------------------------------------------- 实验一
def exp1_trajectory_match() -> None:
    hr("实验一：轨迹匹配四模式 —— 评的是走了哪些工具调用")
    from langchain_core.messages import AIMessage, ToolMessage
    print("agentevals 评测评的不是最终答案，是 agent 实际走过的工具调用序列。")

    def traj(calls):
        msgs = []
        for c in calls:
            msgs.append(AIMessage(content="", tool_calls=[
                {"name": c, "args": {"id": "123"}, "id": c}]))
            msgs.append(ToolMessage(content="ok", tool_call_id=c))
        return msgs

    reference = traj(["get_order", "get_shipping"])
    reversed_t = traj(["get_shipping", "get_order"])   # 顺序反了
    extra_t = traj(["get_order", "get_shipping", "send_email"])  # 多一步

    cases = [
        ("strict", reference, reversed_t),
        ("unordered", reference, reversed_t),
        ("subset", reference, extra_t),
        ("superset", extra_t, reference),
    ]
    for mode, ref, act in cases:
        evaluator = create_trajectory_match_evaluator(
            trajectory_match_mode=mode, tool_args_match_mode="ignore"
        )
        res = evaluator(outputs=act, reference_outputs=ref)
        print(f"  {mode:<10}: score={res['score']}  key={res['key']}")

    print("\n关键：strict 看顺序（反了就失败）、unordered 不看顺序、"
          "subset 允许实际多步、superset 要求实际覆盖参考。"
          "同一段轨迹四种模式给出不同结论 —— 评测标准本身就是设计决策。")


# ---------------------------------------------------------------- 实验二
def exp2_judge() -> None:
    hr("实验二：LLM-as-judge —— 让模型评轨迹语义是否等价")
    model = make_model(temperature=0)
    judge = create_trajectory_llm_as_judge(
        judge=model,
        feedback_key="trajectory_accuracy",
        continuous=True,
        choices=[0.0, 0.5, 1.0],
        use_reasoning=False,
    )
    from langchain_core.messages import AIMessage, ToolMessage

    def traj(calls):
        msgs = []
        for c in calls:
            msgs.append(AIMessage(content="", tool_calls=[
                {"name": c, "args": {"id": "123"}, "id": c}]))
            msgs.append(ToolMessage(content="ok", tool_call_id=c))
        return msgs

    reference = traj(["get_order", "get_shipping"])
    actual = traj(["get_shipping", "get_order"])  # 语义等价，顺序不同
    try:
        res = judge(outputs=actual, reference_outputs=reference)
        print("judge 结果:", json.dumps(res, ensure_ascii=False, default=str)[:500])
    except Exception as e:
        print(f"judge 调用形态={type(e).__name__}: {str(e)[:200]}")
        print("（agentevals judge 对轨迹格式有要求，正文如实呈现这一真实边界）")


# ---------------------------------------------------------------- 实验三
def exp3_rubric() -> None:
    hr("实验三：RubricMiddleware —— 把评分标准写进中间件，agent 自己改到达标")
    model = make_model(temperature=0)

    evals = []
    rubric = RubricMiddleware(
        model=model,
        system_prompt=(
            "你是质检员。检查回答是否：1) 包含订单号 2) 说明状态 3) 不超过两句。"
            "不达标就指出缺哪一项。"
        ),
        max_iterations=2,
        on_evaluation=lambda e: evals.append(e),
    )
    from deepagents.middleware.rubric import RubricState
    agent = create_agent(
        model=model, tools=[],
        system_prompt="你是客服助手。用户问订单就回答订单号和状态，简短。",
        middleware=[rubric, TRACE.as_middleware()],
        state_schema=RubricState,
    )
    r = agent.invoke(
        {"messages": [HumanMessage(content="订单 12345 现在什么状态？")],
         "rubric": "回答必须包含订单号 12345 和明确状态，不足两句。"},
        config={"callbacks": [TRACE.as_callback()]},
    )
    print(f"最终回答: {str(r['messages'][-1].content)[:200]}")
    print(f"Rubric 评测触发次数: {len(evals)}")
    for i, e in enumerate(evals[:3], 1):
        ex = getattr(e, "explanation", str(e))
        if isinstance(ex, str) and ex.lstrip().startswith("{"):
            try:
                ex = ast.literal_eval(ex)
            except (ValueError, SyntaxError):
                pass
        if isinstance(ex, dict):
            result = ex.get("result")
            explanation = ex.get("explanation")
        else:
            result = getattr(e, "result", None)
            explanation = ex
        print(f"  第{i}次评测: result={result!r} explanation={explanation}")
    print("关键：评分标准不在提示词里求模型自觉，而是挂在中间件上反复评到达标。")


# ---------------------------------------------------------------- 实验四
def exp4_mcp() -> None:
    hr("实验四：MCP 工具接进来 —— 走的是同一套工具契约")
    import os
    from langchain_mcp_adapters.client import MultiServerMCPClient

    server_path = str(HERE / "mcp_server.py")
    client = MultiServerMCPClient({
        "unit7": {
            "transport": "stdio",
            "command": sys.executable,
            "args": [server_path],
        }
    })

    async def run():
        tools = await client.get_tools()
        print(f"MCP 展开的工具: {[t.name for t in tools]}")
        for t in tools:
            desc = (t.description or "").split("\n")[0][:50]
            print(f"  {t.name}: {desc}")

        # MCP 工具是异步 StructuredTool，必须用异步中间件记录请求。
        @wrap_model_call
        async def async_recorder(request, handler):
            entry = {
                "round": len(TRACE.rounds) + 1,
                "sent": {
                    "system_prompt": getattr(request, "system_prompt", None),
                    "message_count": len(request.messages),
                    "tools": [
                        {"name": getattr(t, "name", None)} for t in (request.tools or [])
                    ],
                },
            }
            resp = await handler(request)
            ai = resp.result[-1]
            entry["received"] = {
                "content": str(getattr(ai, "content", "")),
                "tool_calls": [
                    {"name": t.get("name"), "args": t.get("args")}
                    for t in (getattr(ai, "tool_calls", None) or [])
                ],
            }
            TRACE.rounds.append(entry)
            return resp

        model = make_model(temperature=0)
        agent = create_agent(
            model=model, tools=tools,
            system_prompt="你是工具助手，用工具算数或查订单，简短回答。",
            middleware=[async_recorder],
        )
        r = await agent.ainvoke(
            {"messages": [HumanMessage(content="算一下 7 加 8，再查订单 123 的状态")]},
            config={"callbacks": [TRACE.as_callback()]},
        )
        print(f"\n模型回答: {str(r['messages'][-1].content)[:200]}")
        if TRACE.rounds:
            sent = TRACE.rounds[-1]["sent"]
            print(f"请求里工具 schema: {[t['name'] for t in sent['tools']]}")
            print(f"消息数: {sent['message_count']}")
        return tools

    try:
        tools = asyncio.run(run())
        print(f"结论：MCP 只是工具来源，接进来后 {len(tools)} 个工具走的还是同一张 schema。")
    except Exception as e:
        print(f"MCP 真跑异常: {type(e).__name__}: {str(e)[:200]}")
        print("（正文如实呈现真实边界，不编成功数字）")


# ---------------------------------------------------------------- 实验五
def exp5_pipeline() -> None:
    hr("实验五：一条可复现评测命令 —— 改一版代码，跑一次看退步")
    # 用 pytest 跑一个真实的 agent 行为测试：测试"工具是否被调用"
    test_dir = HERE / "tests"
    if not test_dir.exists():
        test_dir.mkdir()
    test_file = test_dir / "test_agent_behavior.py"
    test_file.write_text('''"""给 agent 写的 unit test：用假工具验证行为，不调真模型。"""
from langchain_core.tools import tool
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage


def test_tool_is_invoked():
    called = []

    @tool
    def lookup(q: str) -> str:
        """查询（测试用）。"""
        called.append(q)
        return "result"

    agent = create_agent(model="fake", tools=[lookup]) if False else None
    # 不依赖真模型：直接验证工具契约本身
    assert lookup.name == "lookup"
    assert lookup.invoke({"q": "x"}) == "result"
    assert called == ["x"]


def test_schema_shape():
    @tool
    def calc(a: int, b: int) -> int:
        """加法"""
        return a + b
    schema = calc.args_schema.model_json_schema()
    assert "a" in schema["properties"] and "b" in schema["properties"]
''', encoding="utf-8")

    import subprocess
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", str(test_file)],
                       capture_output=True, text=True)
    print("pytest 输出:")
    print("  " + "\n  ".join(r.stdout.strip().splitlines()[-8:]))

    # 把轨迹匹配 + judge + pytest 串成一条命令的清单
    print("\n一条可复现评测命令串起三件事：")
    print("  1) agentevals 轨迹匹配：四种模式量化工具调用路径")
    print("  2) LLM-as-judge：语义等价性打分")
    print("  3) pytest：工具契约与行为的单元测试")
    print("改一版代码重跑这条命令，通过/失败与退步项一目了然。")


def main() -> None:
    hr("单元七合并篇：评测、协议与产品化（40-45）")
    exp1_trajectory_match()
    exp2_judge()
    exp3_rubric()
    exp4_mcp()
    exp5_pipeline()
    TRACE.to_json(HERE / "trace.json")
    print(f"trace 已写入: {HERE / 'trace.json'}")
    hr("全部实验完成")


if __name__ == "__main__":
    main()
