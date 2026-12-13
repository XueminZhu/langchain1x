"""第 19 篇：A 项目存的记忆 B 项目读不到，秘密在 namespace。

场景：一个跨项目开发助手，要分别记住 pay-service（TypeScript / pnpm）和
data-platform（Python / uv）两个项目的技术栈偏好。

四个实验全部真跑通，模型走 DeepSeek：

  实验一：checkpointer 是 thread 级的——同一句话，换个 thread 就答不出；
  实验二：InMemoryStore 跨 thread——A thread 写入，全新 B thread 还能读回；
  实验三：namespace 隔离——pay-service 存的东西，data-platform 读不到，
         list_namespaces() 只有 pay 那一条（不串项目靠 namespace，不是模型分得清）；
  实验四：三段式 namespace ("memory", project, scope) 的前缀搜索——
         search(("memory",)) 找出全部项目，search(("memory", project)) 只看某项目。

工具里通过 runtime.store 拿 Store（官方 ToolRuntime 注入），不是全局引用。
trace 复用公共模块的官方双通道：wrap_model_call 抓请求，BaseTracer 抓 token。
"""
from __future__ import annotations

import json
from pathlib import Path

from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langchain.tools import ToolRuntime
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore

from articles._shared.common import TraceModelCalls, make_model

OUT = Path(__file__).parent
STORE = InMemoryStore()
SYSTEM = ("你是跨项目开发助手。用工具把每个项目的偏好存进长期记忆，"
          "查询时按项目名读取。回答简短，两三句话。")


def hr(title: str) -> None:
    print(f"\n{'=' * 68}\n{title}\n{'=' * 68}")


# ---------------------------------------------------------------------
# 工具：通过 runtime.store 注入访问 Store，namespace 三段式 ("memory", 项目, 作用域)
# ---------------------------------------------------------------------
@tool
def remember(project: str, scope: str, fact: str, runtime: ToolRuntime) -> str:
    """把一条项目偏好存进长期记忆：project 项目名，scope 作用域（prefs/decisions），fact 内容。"""
    ns = ("memory", project, scope)
    existing = runtime.store.search(ns)
    key = f"item-{len(existing) + 1}"
    runtime.store.put(ns, key, {"project": project, "scope": scope, "fact": fact})
    return f"已记住 [{project}/{scope}] item-{len(existing) + 1}: {fact}"


@tool
def recall(project: str, scope: str, runtime: ToolRuntime) -> str:
    """按项目名与作用域读取长期记忆里的事实。"""
    ns = ("memory", project, scope)
    items = runtime.store.search(ns)
    if not items:
        return f"[{project}/{scope}] 没有任何记忆"
    return f"[{project}/{scope}] " + "；".join(i.value["fact"] for i in items)


def make_agent(tracer: TraceModelCalls, with_store: bool, tools=None):
    return create_agent(
        model=make_model(),
        tools=tools if tools is not None else [remember, recall],
        checkpointer=InMemorySaver(),
        store=STORE if with_store else None,
        system_prompt=SYSTEM,
        middleware=[tracer.as_middleware()],
    )


def ask(agent, tracer, thread_id: str, question: str) -> str:
    r = agent.invoke(
        {"messages": [HumanMessage(content=question)]},
        config={"configurable": {"thread_id": thread_id},
                "callbacks": [tracer.as_callback()]},
    )
    return r["messages"][-1].content


trace_full = {}

# ---------------------------------------------------------------------
# 实验一：checkpointer 是 thread 级的——换 thread 就断片
# ---------------------------------------------------------------------
hr("实验一：只有 checkpointer 时，换个 thread 就不记得了")
t1 = TraceModelCalls(label="实验一：thread 级 checkpointer")
# 这一实验的 agent 不带 store，也不给记忆工具——只能靠 checkpointer 里的 messages
agent1 = make_agent(t1, with_store=False, tools=[])
ask(agent1, t1, "chat-A",
    "我们 pay-service 项目用 TypeScript，包管理器是 pnpm，测试用 vitest，请记住")
a1 = ask(agent1, t1, "chat-A", "pay-service 用什么语言和包管理器？")
a2 = ask(agent1, t1, "chat-B", "pay-service 用什么语言和包管理器？")
print(f"同一 thread（chat-A）问：{a1}")
print(f"换个 thread（chat-B）问：{a2}")
print("checkpointer 把记忆锁在 thread 里：A 记得、B 断片。")
trace_full["exp1"] = {"thread_a": a1, "thread_b": a2}

# ---------------------------------------------------------------------
# 实验二：InMemoryStore 跨 thread——换 thread 还能读回
# ---------------------------------------------------------------------
hr("实验二：InMemoryStore 跨 thread——写入和读取不在同一个 thread")
t2 = TraceModelCalls(label="实验二：Store 跨 thread")
agent2 = make_agent(t2, with_store=True)
w = ask(agent2, t2, "write-thread",
        "记住：pay-service 用 TypeScript，包管理器 pnpm，测试框架 vitest。scope 填 prefs")
print(f"写入 thread 回答：{w}")
r2 = ask(agent2, t2, "brand-new-thread", "pay-service 的 prefs 里记了什么？")
print(f"全新 thread（brand-new-thread）读回：{r2}")
# 直接看 store 原文（不经过模型），确认这条确实跨 thread 存在
ns_pay = ("memory", "pay-service", "prefs")
items_pay = STORE.search(ns_pay)
print(f"直接读 Store {ns_pay}：{len(items_pay)} 条 → {[i.value['fact'] for i in items_pay]}")
print(f"写入用 write-thread、读取用 brand-new-thread，两个 thread 毫无关系，照样读到——"
      f"这就是 Store 和 checkpointer 的根本差别。")
trace_full["exp2"] = {
    "write_thread_answer": w, "read_thread_answer": r2,
    "namespace": ns_pay, "items": [i.value for i in items_pay],
    "write_thread": "write-thread", "read_thread": "brand-new-thread",
}

# ---------------------------------------------------------------------
# 实验三：namespace 隔离——A 项目存的 B 项目读不到
# ---------------------------------------------------------------------
hr("实验三：namespace 隔离——pay-service 存的，data-platform 读不到")
t3 = TraceModelCalls(label="实验三：namespace 隔离")
agent3 = make_agent(t3, with_store=True)
r3 = ask(agent3, t3, "read-data", "data-platform 的 prefs 里记了什么？")
print(f"读 data-platform：{r3}")
# 直接看 store 里到底有几个 namespace、各有几条
nss = STORE.list_namespaces()
print(f"\nStore 里所有 namespace：{nss}")
for ns in nss:
    print(f"  {ns}: {len(STORE.search(ns))} 条 → {[i.value['fact'] for i in STORE.search(ns)]}")
ns_data = ("memory", "data-platform", "prefs")
print(f"\n直接读 data-platform 的 namespace {ns_data}：{len(STORE.search(ns_data))} 条")
print("不串项目靠的是 namespace 这个三元组，不是模型自己分得清——"
      "它连一条 data-platform 的记录都没拿到。")
trace_full["exp3"] = {
    "data_answer": r3, "namespaces": [list(ns) for ns in nss],
    "ns_details": {str(ns): [i.value for i in STORE.search(ns)] for ns in nss},
    "data_direct_count": len(STORE.search(ns_data)),
}

# ---------------------------------------------------------------------
# 实验四：三段式 namespace 的前缀搜索——找得到全部项目，也只看得见某项目
# ---------------------------------------------------------------------
hr("实验四：三段式 namespace 的前缀搜索")
# 再写两条：data-platform 的 prefs 与 pay-service 的 decisions，展示三段结构
STORE.put(("memory", "data-platform", "prefs"), "item-1",
          {"project": "data-platform", "scope": "prefs", "fact": "用 Python 3.12 和 uv，lint 用 ruff"})
STORE.put(("memory", "pay-service", "decisions"), "item-1",
          {"project": "pay-service", "scope": "decisions", "fact": "2026-12-13 决定迁移到 pnpm workspace"})

all_projects = STORE.search(("memory",))          # 一段前缀：跨所有项目
pay_all = STORE.search(("memory", "pay-service"))  # 两段前缀：某项目所有作用域
pay_prefs = STORE.search(("memory", "pay-service", "prefs"))  # 三段全匹配
print(f"search(('memory',))          → {len(all_projects)} 条：")
for i in all_projects:
    print(f"    ns={i.namespace}  fact={i.value['fact']}")
print(f"search(('memory','pay-service')) → {len(pay_all)} 条：")
for i in pay_all:
    print(f"    ns={i.namespace}  fact={i.value['fact']}")
print(f"search(('memory','pay-service','prefs')) → {len(pay_prefs)} 条")
print(f"\nlist_namespaces() → {STORE.list_namespaces()}")
print("namespace 是 ('memory', 项目, 作用域) 三段元组："
      "给一段前缀搜全部项目，给两段搜某项目的所有作用域，给三段精确命中。"
      "项目隔离不是靠约定字符串，是 Store 在 key 空间上物理分开的。")
trace_full["exp4"] = {
    "search_memory": [{"namespace": list(i.namespace), "key": i.key, "value": i.value} for i in all_projects],
    "search_pay": [{"namespace": list(i.namespace), "key": i.key, "value": i.value} for i in pay_all],
    "search_pay_prefs_count": len(pay_prefs),
    "namespaces": [list(ns) for ns in STORE.list_namespaces()],
}

# ---------------------------------------------------------------------
# 附：tool 调用记录（wrap_model_call 抓的真实请求里带哪些工具）
# ---------------------------------------------------------------------
for t, label in [(t1, "exp1"), (t2, "exp2"), (t3, "exp3")]:
    trace_full[f"{label}_tool_calls"] = [
        {"round": e["round"],
         "tool_calls": e["received"]["tool_calls"],
         "sent_count": e["sent"]["message_count"]}
        for e in t.rounds
    ]

payload = {
    "trace_full": trace_full,
    "token_usage": {"exp1": t1.token_tracer.llm_calls,
                    "exp2": t2.token_tracer.llm_calls,
                    "exp3": t3.token_tracer.llm_calls},
}
(OUT / "trace.json").write_text(
    json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
)
print(f"\n\ntrace 已写入 {OUT / 'trace.json'}；四组实验全部真跑完成。")
