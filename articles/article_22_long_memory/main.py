"""第 22 篇：聊一百轮也不失忆，四层上下文是怎么配合的。

单元三收官实战。把前五篇拆开讲过的四层装进同一个 Deep Agent，
跑一段 10 轮的长对话，看它们怎么分工、怎么互相兜底：

  层① 摘要压缩  SummarizationMiddleware  —— before_model 物理改写 state
  层② 上下文编辑 ContextEditingMiddleware —— 只改发给模型的视图，state 原文不动
  层③ 长期记忆   InMemoryStore + runtime.store —— 跨 thread 记住偏好
  层④ 技能披露   SkillsMiddleware + AGENTS.md —— 目录常驻、正文按需展开

四个实验全部真跑（DeepSeek 驱动）：
  实验一：长对话逐轮取证——state 条数、发模型条数、token、压缩触发点、占位符；
  实验二：摘要层——压缩瞬间 state 12→8、摘要正文、字段保不保得住；
  实验三：长期记忆层——同一 thread 记得、换 thread 断片、Store 跨 thread 读回；
  实验四：技能层 + 冲突——目录注入 vs AGENTS.md 全文，以及编辑层把技能正文
          清成占位符的真实冲突（四层不是简单叠加）。

取证走官方双通道（common.py）：wrap_model_call 抓组装后发给模型的最终消息，
BaseTracer 抓每次 LLM 调用的 token_usage。skills/memory 的注入在最内层，
外层 wrap 看不到，用继承中间件覆盖 modify_request 记录 super() 之后的 system_message。

所有输出与数字来自本次真实运行，不写死。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))

from deepagents import create_deep_agent
from deepagents.backends import StateBackend
from deepagents.backends.utils import create_file_data
from deepagents.middleware.skills import SkillsMiddleware
from deepagents.middleware.memory import MemoryMiddleware
from langchain.agents import create_agent
from langchain.agents.middleware import (
    SummarizationMiddleware,
    ContextEditingMiddleware,
    ClearToolUsesEdit,
)
from langchain.tools import ToolRuntime
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore

from articles._shared.common import TraceModelCalls, make_model  # noqa: E402

STORE = InMemoryStore()

# ---------------------------------------------------------------------
# 被四层共同处理的"素材"：工单输出里埋 CHG-08842，技能正文埋独有句，
# AGENTS.md 埋项目约定。四层各自对不同片段动手，才好取证谁动了什么。
# ---------------------------------------------------------------------
SKILL = """---
name: release-check
description: Use when asked to prepare a production release or run a pre-deploy checklist.
---
# Release Check
1. Confirm git tag matches CHANGELOG.
2. Verify CI green on the release commit.
Never skip step 3 (migration compatibility). Report READY only after all checks.
"""
AGENTS = """# Project Conventions
- prod cluster is prod-cn-2; never deploy to staging-prod by mistake.
- every release requires two reviewers from the platform team.
"""

CHG = "CHG-08842"
SKILL_FINGERPRINT = "Never skip step 3"
AGENTS_FINGERPRINT = "staging-prod"

SYSTEM = (
    "You are a release on-call assistant. Answer in one or two sentences. "
    "Use query_ticket when asked about an incident, and remember when asked to note a preference. "
    "Use recall to read long-term memory when asked what you remember from before. "
    "Use the release-check skill when the user asks for a release check."
)

QUESTIONS = [
    "查工单 INC-001 的进展",
    "查工单 INC-002 的进展",
    "查工单 INC-003 的进展",
    "查工单 INC-004 的进展",
    "记住：变更单 CHG-08842 要在发布会上同步给王工",
    "查工单 INC-005 的进展",
    "查工单 INC-006 的进展",
    "按 release-check skill 做发布检查",
    "别查工具，凭你记得的信息说：CHG-08842 要在哪同步？",
    "我们生产集群叫什么？",
]


def hr(title: str) -> None:
    print(f"\n{'=' * 68}\n{title}\n{'=' * 68}")


@tool
def query_ticket(ticket_id: str) -> str:
    """按工单号查询排查记录：根因、指标、处置动作与变更单号。"""
    return (f"工单 {ticket_id}：P99 延迟 4.8s，根因 ERR-7741，磁盘 93.7%，"
            f"变更单号 {CHG}，审批人王工；已扩容 200G，延迟回落 320ms，告警解除。")


@tool
def remember(fact: str, runtime: ToolRuntime) -> str:
    """把一条偏好存进跨 thread 的长期记忆。"""
    ns = ("memory", "u1", "prefs")
    existing = runtime.store.search(ns)
    key = f"item-{len(existing) + 1}"
    runtime.store.put(ns, key, {"fact": fact})
    return f"已记住 {key}: {fact}"


@tool
def recall(runtime: ToolRuntime) -> str:
    """从跨 thread 的长期记忆里读回已存的偏好。"""
    items = runtime.store.search(("memory", "u1", "prefs"))
    if not items:
        return "长期记忆里没有任何偏好"
    return "；".join(i.value["fact"] for i in items)


def block_text(system_message) -> str:
    """system_message.content 可能是 str，也可能是 content block 列表。"""
    if system_message is None:
        return ""
    content = getattr(system_message, "content", "")
    if isinstance(content, list):
        return "".join(
            b.get("text", "") if isinstance(b, dict) else str(b) for b in content
        )
    return str(content)


class ObservedSkills(SkillsMiddleware):
    """继承官方 SkillsMiddleware，记录 modify_request 注入之后的 system_message。

    name 必须返回 'SkillsMiddleware'，create_deep_agent 才会 in-place 替换默认实例。
    """

    @property
    def name(self):
        return "SkillsMiddleware"

    def __init__(self, *args, records=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.records = records if records is not None else []

    def modify_request(self, request):
        modified = super().modify_request(request)
        self.records.append(block_text(modified.system_message))
        return modified


class ObservedMemory(MemoryMiddleware):
    """同法记录 MemoryMiddleware 注入之后的 system_message。"""

    @property
    def name(self):
        return "MemoryMiddleware"

    def __init__(self, *args, records=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.records = records if records is not None else []

    def modify_request(self, request):
        modified = super().modify_request(request)
        self.records.append(block_text(modified.system_message))
        return modified


def make_files() -> dict:
    return {
        "/skills/release-check/SKILL.md": create_file_data(SKILL),
        "/AGENTS.md": create_file_data(AGENTS),
    }


def build_long_agent(skill_records, mem_records, tracer):
    """四层全装的助手：摘要 + 编辑 + Store + Skills/Memory + 双通道 trace。"""
    model = make_model(callbacks=[tracer.as_callback()])
    return create_deep_agent(
        model=model,
        tools=[query_ticket, remember, recall],
        backend=StateBackend(),
        checkpointer=InMemorySaver(),
        store=STORE,
        system_prompt=SYSTEM,
        middleware=[
            SummarizationMiddleware(
                model=make_model(), trigger=("messages", 12), keep=("messages", 6)
            ),
            ContextEditingMiddleware(edits=[
                ClearToolUsesEdit(trigger=8, keep=1, placeholder="[已清理]"),
            ]),
            ObservedSkills(backend=StateBackend(), sources=["/skills/"], records=skill_records),
            ObservedMemory(backend=StateBackend(), sources=["/AGENTS.md"], records=mem_records),
            tracer.as_middleware(),
        ],
    )


def summary_text(messages) -> str:
    """取 state 里由 SummarizationMiddleware 回填的摘要正文。"""
    for m in messages:
        c = str(getattr(m, "content", "") or "")
        if "SESSION INTENT" in c or "summary of the conversation" in c:
            return c
    return ""


def placeholder_count(messages) -> int:
    """数 state 消息里 [已清理] 占位符出现了几次。"""
    return sum(
        str(getattr(m, "content", "") or "").count("[已清理]") for m in messages
    )


def ask(agent, tracer, thread_id: str, question: str, files=None) -> dict:
    """跑一轮，返回本轮 state / 发模型 / token / 摘要 / 占位符取证。"""
    cfg = {"configurable": {"thread_id": thread_id}}
    st = agent.get_state(cfg)
    before = len(st.values.get("messages", [])) if st.values else 0
    n0 = len(tracer.token_tracer.llm_calls)
    r0 = len(tracer.rounds)
    payload = {"messages": [HumanMessage(content=question)]}
    if files is not None:
        payload["files"] = files
    r = agent.invoke(payload, config=cfg)
    calls = tracer.token_tracer.llm_calls[n0:]
    prompt = sum(c["prompt_tokens"] or 0 for c in calls)
    completion = sum(c["completion_tokens"] or 0 for c in calls)
    msgs = r["messages"]
    sent = tracer.rounds[-1]["sent"] if len(tracer.rounds) > r0 else {}
    return {
        "state_before": before,
        "state_after": len(msgs),
        "sent_count": sent.get("message_count"),
        "model_calls": len(calls),
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "has_summary": bool(summary_text(msgs)),
        "summary_len": len(summary_text(msgs)),
        "placeholders": placeholder_count(msgs),
        "answer": str(r["messages"][-1].content),
        "rounds_in_trace": len(tracer.rounds) - r0,
    }


trace_full: dict = {"questions": QUESTIONS}

# =====================================================================
# 实验一：四层全装，跑 10 轮长对话，逐轮取证
# =====================================================================
hr("实验一：四层全装跑长对话——逐轮看 state、发模型条数、token 与压缩触发点")
skill_records, mem_records = [], []
t1 = TraceModelCalls(label="实验一：四层全装")
agent1 = build_long_agent(skill_records, mem_records, t1)
trace_full["exp1_rounds"] = []
for i, q in enumerate(QUESTIONS, 1):
    row = ask(agent1, t1, "long-chat", q, files=make_files() if i == 1 else None)
    row["question"] = q
    trace_full["exp1_rounds"].append(row)
    mark = ""
    if row["state_after"] < row["state_before"]:
        mark = "  <== 压缩触发"
    print(f"第 {i:>2} 轮 | state {row['state_before']:>2}→{row['state_after']:<2} 条 | "
          f"发模型 {row['sent_count']} 条 | prompt {row['prompt_tokens']:>5} tok | "
          f"模型调用 {row['model_calls']} 次 | 占位符 {row['placeholders']} 个{mark}")

# 启动注入取证：system prompt 只有技能目录，AGENTS.md 却是全文
l1_skill = skill_records[0] if skill_records else ""
l1_mem = mem_records[0] if mem_records else ""
trace_full["exp1_injection"] = {
    "skill_system_len": len(l1_skill),
    "skill_dir_has_name": "release-check" in l1_skill,
    "skill_dir_has_body": SKILL_FINGERPRINT in l1_skill,
    "memory_has_agents": AGENTS_FINGERPRINT in l1_mem,
}
print(f"\n启动注入：SkillsMiddleware 段 {len(l1_skill)} 字符，"
      f"含技能名 {'是' if 'release-check' in l1_skill else '否'}、"
      f"含正文独有句 {'是' if SKILL_FINGERPRINT in l1_skill else '否'}")
print(f"MemoryMiddleware 段 {len(l1_mem)} 字符，"
      f"含 AGENTS.md 约定 {'是' if AGENTS_FINGERPRINT in l1_mem else '否'}")

# =====================================================================
# 实验二：摘要层——压缩瞬间的 state 与摘要正文
# =====================================================================
hr("实验二：摘要层——压缩瞬间 state 被物理改写，摘要正文记了什么")
st2 = agent1.get_state({"configurable": {"thread_id": "long-chat"}})
msgs2 = st2.values.get("messages", [])
summ2 = summary_text(msgs2)
first_compress = next((r for r in trace_full["exp1_rounds"]
                       if r["state_after"] < r["state_before"]), None)
print(f"首次压缩：state {first_compress['state_before']}→{first_compress['state_after']} 条"
      if first_compress else "本轮未观测到压缩")
print(f"末态摘要正文长度：{len(summ2)} 字符；摘要里含 {CHG}: "
      f"{'是' if CHG in summ2 else '否'}；含 prod-cn-2: "
      f"{'是' if 'prod-cn-2' in summ2 else '否'}")
print("\n--- state 首位摘要正文（原文，截 1200 字）---")
print(summ2[:1200])
# 压缩当轮的 token 代价：对比压缩轮与它上一轮
if first_compress:
    idx = trace_full["exp1_rounds"].index(first_compress)
    if idx > 0:
        prev = trace_full["exp1_rounds"][idx - 1]
        print(f"\n压缩当轮 prompt {first_compress['prompt_tokens']} tok / "
              f"模型调用 {first_compress['model_calls']} 次 vs 上一轮 "
              f"{prev['prompt_tokens']} tok / {prev['model_calls']} 次。"
              "摘要轮多一次摘要模型的活，但发给主模型的消息被压到 10 条；"
              "当轮总 token 高低看当次数据，不写死方向。")
trace_full["exp2_summary"] = {
    "summary": summ2,
    "summary_len": len(summ2),
    "has_chg": CHG in summ2,
    "has_prod": "prod-cn-2" in summ2,
}

# =====================================================================
# 实验三：长期记忆层——跨 thread 记住的偏好
# =====================================================================
hr("实验三：长期记忆层——写入 thread 与读取 thread 毫无关系，偏好照样读回")
# 写：第 5 轮已经在 long-chat 里让助手记住了偏好；换全新 thread 直接问
t3 = TraceModelCalls(label="实验三：新 thread 读回")
a3 = ask(agent1, t3, "brand-new-thread",
         "我不告诉你任何上下文：我之前让你记的 CHG-08842 要在哪同步？")
print(f"全新 thread 回答：{a3['answer'][:220]}")
items = STORE.search(("memory", "u1", "prefs"))
print(f"\n直接读 Store ('memory','u1','prefs')：{len(items)} 条 → "
      f"{[i.value['fact'] for i in items]}")
print("写入发生在 long-chat，读取发生在 brand-new-thread；"
      "checkpointer 按 thread 隔离，Store 跨 thread——这是第三层与第二层的分工。")
trace_full["exp3_cross_thread"] = {
    "write_thread": "long-chat",
    "read_thread": "brand-new-thread",
    "answer": a3["answer"],
    "store_items": [i.value for i in items],
}

# =====================================================================
# 实验四：技能层 + 四层冲突——目录常驻、正文按需读，但编辑层会清掉它
# =====================================================================
hr("实验四：技能层与编辑层的冲突——技能正文也会被当成旧工具输出清掉")
r9 = trace_full["exp1_rounds"][7]  # 第 8 轮：按 release-check skill 做发布检查
print(f"第 8 轮（要求按 skill 检查）回答（截 400 字）：\n{r9['answer'][:400]}")
# 在 wrap_model_call 抓到的消息里找：技能正文 vs 占位符
joined = ""
for rd in t1.rounds:
    joined += " " + " ".join(m["content"] for m in rd["sent"]["messages"])
print(f"\n发给模型的最终消息里，技能正文独有句出现: "
      f"{'是' if SKILL_FINGERPRINT in joined else '否'}")
print(f"发给模型的最终消息里，[已清理] 占位符出现: "
      f"{'是' if '[已清理]' in joined else '否'}")
print(f"state 里累计占位符: {sum(r['placeholders'] for r in trace_full['exp1_rounds'])} 个"
      "（编辑层换的是请求视图，state 原文仍在；被清的也可能是刚读进来的技能正文）")
trace_full["exp4_skill_conflict"] = {
    "skill_body_sent_to_model": SKILL_FINGERPRINT in joined,
    "placeholder_sent_to_model": "[已清理]" in joined,
    "skill_dir_has_body": SKILL_FINGERPRINT in l1_skill,
    "answer": r9["answer"],
}

# =====================================================================
# token 总账（官方 BaseTracer 通道）
# =====================================================================
hr("token 总账（BaseTracer 官方通道）")
calls = t1.token_tracer.llm_calls
tp = sum(c["prompt_tokens"] or 0 for c in calls)
tc = sum(c["completion_tokens"] or 0 for c in calls)
print(f"实验一全程 {len(calls)} 次 LLM 调用：prompt {tp} tok + completion {tc} tok")
trace_full["token_total"] = {
    "llm_calls": len(calls), "prompt_tokens": tp, "completion_tokens": tc,
}

with open(HERE / "trace.json", "w", encoding="utf-8") as f:
    json.dump(trace_full, f, ensure_ascii=False, indent=2)
print(f"\n[trace.json 已写入 {HERE / 'trace.json'}]")
