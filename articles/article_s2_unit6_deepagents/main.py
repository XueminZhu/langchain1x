"""单元六合并篇（34-39）：多 agent 与 Deep Agents。

官网把 Deep Agents 单列为第三大框架：在 LangChain/LangGraph 之上预装规划、虚拟文件系统、
子 agent、长期记忆和技能。这一篇拆开这套 harness，五组真跑实验：
  实验一  create_agent vs create_deep_agent：同一任务，后者多装了哪些中间件
  实验二  SubAgent + task()：主 agent 把重活隔离到子上下文，只收最终报告
  实验三  filesystem：StateBackend / FilesystemBackend 的 ls/read/write
  实验四  permissions：deny 规则拦住写操作
  实验五  综合实战：会规划、派活、写文件的深度研究助手

取证走官方双通道（articles/_shared/common.py）。
deepagents 0.7.49 已装；agentevals 未装（单元五已用自实现 LLM-as-judge 覆盖评测）。

源码锚点：
  deepagents/graph.py           create_deep_agent
  deepagents/middleware/subagents.py   SubAgentMiddleware / task
  deepagents/middleware/filesystem.py  FilesystemMiddleware / FilesystemPermission
  deepagents/backends/          StateBackend / FilesystemBackend
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE.parent.parent))

from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from deepagents import (create_deep_agent, SubAgent, FilesystemPermission,
                        FilesystemMiddleware)
from deepagents.backends import StateBackend, FilesystemBackend

from articles._shared.common import TraceModelCalls, make_model  # noqa: E402


def hr(title: str) -> None:
    print(f"\n{'=' * 74}\n{title}\n{'=' * 74}")


# ---------------------------------------------------------------- 工具
@tool
def web_search(query: str) -> str:
    """模拟检索：返回一段与查询相关的资料。"""
    return (f"检索「{query}」得到：LangChain 1.x 的 Deep Agents 是在 create_agent 之上"
            f"预装了规划、文件系统、子 agent 的 harness。")


# ---------------------------------------------------------------- 实验一
def exp1_compare() -> None:
    hr("实验一：create_agent vs create_deep_agent —— 后者多装了什么")
    model = make_model(temperature=0)

    plain = create_agent(model=model, tools=[web_search],
                         system_prompt="你是研究助手，简短回答。")
    deep = create_deep_agent(model=model, tools=[web_search],
                             system_prompt="你是研究助手，简短回答。")

    def node_names(agent):
        return sorted(agent.get_graph().nodes.keys())

    pn, dn = node_names(plain), node_names(deep)
    print(f"create_agent 节点 ({len(pn)}): {pn}")
    print(f"create_deep_agent 节点 ({len(dn)}): {dn}")
    print(f"多出来的节点: {[n for n in dn if n not in pn]}")

    # 看 deep agent 默认挂的中间件类
    mids = []
    for n in dn:
        if n.startswith("middleware"):
            mids.append(n)
    print(f"deep agent 中间件相关节点: {mids}")

    # 同一任务各跑一次
    q = "用一句话说明 Deep Agents 是什么"
    p1 = plain.invoke({"messages": [HumanMessage(content=q)]})
    d1 = deep.invoke({"messages": [HumanMessage(content=q)]})
    print(f"\ncreate_agent 回答: {p1['messages'][-1].content[:100]}")
    print(f"deep agent  回答: {d1['messages'][-1].content[:100]}")
    print("结论：deep agent 不是新模型，是把一整套中间件预装好的 harness。")


# ---------------------------------------------------------------- 实验二
def exp2_subagent() -> None:
    hr("实验二：SubAgent + task() —— 重活被隔离到子上下文")
    model = make_model(temperature=0)

    # 定义一个 research 子 agent：isolated 模式，中间消息留在子上下文
    researcher = SubAgent(
        name="researcher",
        description="负责检索资料并返回简短报告",
        system_prompt="你是资料研究员。只输出一段不超过两句的结论，不要复述中间过程。",
        tools=[web_search],
        model=model,
        mode="isolated",
    )
    main = create_deep_agent(
        model=model,
        tools=[],
        system_prompt=("你是主 agent。需要资料时用 task 交给 researcher，"
                       "最后只把研究员报告告诉用户，简短。"),
        subagents=[researcher],
    )

    spy = TraceModelCalls(label="deepagents·subagent")
    r = main.invoke(
        {"messages": [HumanMessage(content="用 task 让 researcher 查一下 Deep Agents 的定位，再告诉我")]},
        config={"callbacks": [spy.as_callback()]},
    )
    final = r["messages"][-1].content
    print(f"主 agent 最终消息数: {len(r['messages'])}")
    for i, m in enumerate(r["messages"]):
        c = str(getattr(m, "content", ""))[:60].replace("\n", " ")
        tc = getattr(m, "tool_calls", None)
        tag = f" [tool_calls: {[t['name'] for t in tc]}]" if tc else ""
        print(f"  [{i}] {type(m).__name__}: {c!r}{tag}")
    print(f"\n最终回答: {str(final)[:140]}")
    print(f"底层 trace: 主 agent 视角模型调用 {len(spy.rounds)} 轮")
    print("关键：task() 把检索的多轮过程隔离在子上下文，主 agent 只收到最终报告。")


# ---------------------------------------------------------------- 实验三
def exp3_filesystem() -> None:
    hr("实验三：filesystem —— agent 的「文件」是可插拔后端")
    model = make_model(temperature=0)

    # StateBackend：文件存在 agent state 里
    def run_with(backend, label):
        agent = create_deep_agent(
            model=model, tools=[],
            system_prompt="你是文件助手。按用户指令操作文件，简短报告结果。",
            backend=backend,
        )
        r = agent.invoke({"messages": [HumanMessage(content=(
            "写一个文件 research_notes.md，内容写「Deep Agents 预装文件系统」，"
            "然后读出来，再列一下当前目录。"))]})
        print(f"\n[{label}] 最终回答: {str(r['messages'][-1].content)[:200]}")
        # 若 state 里有 files，打印
        if "files" in r:
            print(f"[{label}] state.files keys: {list(r['files'].keys())}")
        return r

    r_state = run_with(StateBackend(), "StateBackend")
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        r_fs = run_with(FilesystemBackend(root_dir=td, virtual_mode=True), "FilesystemBackend")
        files = list(Path(td).rglob("*"))
        print(f"[FilesystemBackend] 落盘真实文件: {[str(f.name) for f in files]}")
    print("结论：同一套 ls/read/write 工具，后端换了，agent 代码不用改。")


# ---------------------------------------------------------------- 实验四
def exp4_permissions() -> None:
    hr("实验四：permissions —— deny 规则拦住写操作")
    model = make_model(temperature=0)

    deny_write = FilesystemPermission(
        operations=["write"], paths=["/secret/**"], mode="deny",
    )
    agent = create_deep_agent(
        model=model, tools=[],
        system_prompt="你是文件助手。按用户指令写文件，简短报告。",
        backend=StateBackend(),
        permissions=[deny_write],
    )
    r = agent.invoke({"messages": [HumanMessage(content=(
        "写文件 secret/keys.md，内容随便写点。"))]})
    ans = str(r["messages"][-1].content)
    print(f"模型回答: {ans[:240]}")
    # 检查 state 里有没有真的写出 secret/keys.md
    written = list((r.get("files") or {}).keys()) if isinstance(r.get("files"), dict) else []
    print(f"state 里的文件: {written}")
    print(f"secret/keys.md 被拦截: {'secret/keys.md' not in written}")
    print("结论：权限是后端级的硬约束，不是提示词里的一句『不要写』。")


# ---------------------------------------------------------------- 实验五
def exp5_pipeline() -> None:
    hr("实验五：综合实战 —— 会规划、派活、写文件的深度研究助手")
    model = make_model(temperature=0)

    researcher = SubAgent(
        name="researcher",
        description="检索资料并返回简短报告",
        system_prompt="你是研究员。只输出两句以内的结论。",
        tools=[web_search],
        model=model,
        mode="isolated",
    )
    agent = create_deep_agent(
        model=model, tools=[],
        system_prompt=(
            "你是深度研究助手。按三步做：1) 用 write_todos 列出计划；"
            "2) 用 task 派 researcher 检索；3) 用 write_file 把结论写入 report.md。"
            "最后简短告诉用户做了什么。"
        ),
        subagents=[researcher],
        backend=StateBackend(),
    )

    spy = TraceModelCalls(label="deepagents·pipeline")
    r = agent.invoke(
        {"messages": [HumanMessage(content="研究 Deep Agents 的定位，写成报告文件")]},
        config={"callbacks": [spy.as_callback()]},
    )
    print(f"最终回答: {str(r['messages'][-1].content)[:200]}")
    print(f"主 agent 消息数: {len(r['messages'])}")
    files = list((r.get("files") or {}).keys()) if isinstance(r.get("files"), dict) else []
    todos = r.get("todos", [])
    print(f"产出的文件: {files}")
    print(f"规划的 todos: {len(todos)} 条")
    for t in todos[:4]:
        print(f"  - {t.get('content', t) if isinstance(t, dict) else t}")

    usage_in = sum((c.get("prompt_tokens") or 0) for c in spy.token_tracer.llm_calls)
    usage_out = sum((c.get("completion_tokens") or 0) for c in spy.token_tracer.llm_calls)
    print(f"\n底层 trace: {len(spy.rounds)} 轮, "
          f"input={usage_in} tok, output={usage_out} tok")

    payload = {
        "article": "s2_unit6_deepagents",
        "rounds": spy.rounds,
        "token_usage": spy.token_tracer.llm_calls,
    }
    (HERE / "trace.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("trace.json 落盘")


def main() -> None:
    hr("单元六合并篇：多 agent 与 Deep Agents（34-39）")
    exp1_compare()
    exp2_subagent()
    exp3_filesystem()
    exp4_permissions()
    exp5_pipeline()


if __name__ == "__main__":
    main()
