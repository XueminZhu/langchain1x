"""
第 20 篇：SKILL.md 不是全塞进上下文，是用到才展开

用 deepagents 的 SkillsMiddleware + MemoryMiddleware 跑一个"发布助手"，
把渐进式披露（progressive disclosure）的三层在真实请求里挖出来：

  实验一（L1 目录）：启动注入的 system_message 里只有每个 skill 的
        name + description + 读取路径，完整 SKILL.md 正文不在里面。
  实验二（L2 展开）：模型判断任务相关时主动 read_file 读完整 SKILL.md，
        正文这才第一次进入发给模型的消息。
  实验三（Memory 对照）：AGENTS.md 属于 memory，启动时全文注入，
        和 skill 的"只给目录"形成对照。
  实验四（token 差额）：把两个 SKILL.md 全文塞进 system prompt 的朴素做法，
        对比渐进式目录，量出 progressive disclosure 省下的 token。

取证手段：
  - ObservedSkills / ObservedMemory 继承官方中间件，覆盖 modify_request
    记录"注入之后"的 system_message（这是 tracer 所在外层看不到的）。
  - common.py 的 TraceModelCalls（wrap_model_call）记录每轮发往模型的
    完整消息与工具调用；BaseTracer 记录官方 token_usage。
  - 数字全部来自真实运行，不写死。

依赖：deepagents==0.7.49（uv pip install 进当前 venv；它不强依赖某家模型，
这里沿用 DeepSeek 的 ChatOpenAI 实例）。
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from deepagents import create_deep_agent
from deepagents.backends import StateBackend
from deepagents.backends.utils import create_file_data
from deepagents.middleware.skills import SkillsMiddleware
from deepagents.middleware.memory import MemoryMiddleware
from langgraph.checkpoint.memory import InMemorySaver
from langchain_core.messages import SystemMessage

from articles._shared.common import make_model, TraceModelCalls

HERE = Path(__file__).resolve().parent


def hr(title=""):
    print("\n" + "=" * 60)
    if title:
        print(title)
        print("=" * 60)

# ---------------------------------------------------------------------
# 两个最小 skill：frontmatter(name/description) + 完整 instructions 正文
# ---------------------------------------------------------------------
SKILL_RELEASE = """---
name: release-check
description: Use this skill when the user asks to prepare a production release, run a pre-deploy checklist, verify a release candidate, or explain what must be checked before shipping code to production.
---

# Release Check

## Overview
This skill defines the mandatory pre-deploy checklist for production releases.

## Instructions
1. Confirm the git tag matches the release version in CHANGELOG.md.
2. Verify all CI pipelines are green on the release commit.
3. Check that database migrations are backward compatible.
4. Confirm the rollback plan and the on-call owner are documented.
5. Verify feature flags for incomplete features are OFF in production config.
6. Only after all five items pass, report "READY TO SHIP" with the checklist.

## Severity
Never skip step 3 (migration compatibility). A forward-only migration has
caused two production incidents; a release that fails this check is blocked.

## Escalation
If any check cannot be verified in the current environment, report BLOCKED
and list exactly which evidence is missing. Do not guess or claim READY.
"""

SKILL_LOG = """---
name: log-triage
description: Use this skill when the user asks to classify, triage, or summarize application logs, diagnose an error from log lines, or explain what a stack trace means.
---

# Log Triage

## Overview
Classify log entries by severity and root cause.

## Instructions
1. Extract timestamp, log level, and error code from every line.
2. Group repeated errors by code and count occurrences.
3. Map codes to severity: 5xx critical, 4xx warning, timeout warning.
4. Report the top 3 root causes with affected endpoints.

## Output format
A markdown table: code | count | severity | endpoint. Nothing else.
"""

# AGENTS.md 属于 memory，启动时整体注入，不是 skill
AGENTS = """# Project Conventions

- The production cluster is `prod-cn-2`. Never deploy to `staging-prod`.
- Every release requires two reviewers from the platform team.
- Database migrations must stay backward compatible for at least one release.
- The on-call rotation is recorded in `ONCALL.md` at the repo root.
"""


def block_text(system_message):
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

    name 必须返回 'SkillsMiddleware'，create_deep_agent 才会用它 in-place
    替换核心栈里的默认实例，而不是新增第二个（新增会导致 state 冲突）。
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

    def __init__(self, *args, mem_records=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.mem_records = mem_records if mem_records is not None else []

    def modify_request(self, request):
        modified = super().modify_request(request)
        self.mem_records.append(block_text(modified.system_message))
        return modified


def make_files():
    return {
        "/skills/release-check/SKILL.md": create_file_data(SKILL_RELEASE),
        "/skills/log-triage/SKILL.md": create_file_data(SKILL_LOG),
        "/AGENTS.md": create_file_data(AGENTS),
    }


def build_agent(skill_records, memory_records, tracer):
    """DeepSeek 驱动的 deep agent：Skills + Memory + trace 观察器。"""
    # BaseTracer 挂到 model 实例本身：deepagents 内部调用不会传播 invoke 的 callbacks，
    # 挂在 model 上才能保证每次 LLM 调用都被记到官方 token_usage。
    model = make_model(callbacks=[tracer.as_callback()])
    return create_deep_agent(
        model=model,
        backend=StateBackend(),
        checkpointer=InMemorySaver(),
        system_prompt="You are a release and operations assistant. Use a skill when its description matches the task.",
        middleware=[
            tracer.as_middleware(),
            ObservedSkills(backend=StateBackend(), sources=["/skills/"], records=skill_records),
            ObservedMemory(backend=StateBackend(), sources=["/AGENTS.md"], mem_records=memory_records),
        ],
    )


trace_full = {}
token_by_exp = {}

# =====================================================================
# 实验一：L1 启动注入，只有目录，没有正文
# =====================================================================
hr("实验一：启动时注入的是目录（name + description），不是完整 SKILL.md")
skill_records, mem_records = [], []
t1 = TraceModelCalls(label="实验一：渐进式目录")
agent1 = build_agent(skill_records, mem_records, t1)
cfg1 = {"configurable": {"thread_id": "exp1"}}
r1 = agent1.invoke(
    {"messages": [{"role": "user", "content": "你好，你是谁，能帮我做什么？"}], "files": make_files()},
    config=cfg1,
)

l1 = skill_records[0] if skill_records else ""
l1_mem = mem_records[0] if mem_records else ""
print(f"启动注入的 system_message 共 {len(l1)} 字符")
print(f"  含 skill 名 'release-check': {'是' if 'release-check' in l1 else '否'}")
print(f"  含 skill 名 'log-triage': {'是' if 'log-triage' in l1 else '否'}")
print(f"  含 release 的 description（pre-deploy checklist）: {'是' if 'pre-deploy checklist' in l1 else '否'}")
print(f"  含完整正文的独有句 'Never skip step 3': {'是' if 'Never skip step 3' in l1 else '否'}")
print(f"  含 log 正文独有句 'top 3 root causes': {'是' if 'top 3 root causes' in l1 else '否'}")
print(f"\n  Available Skills 目录段（原文）:")
a = l1.find("**Available Skills:**")
b = l1.find("**How to Use Skills")
print(l1[a:b].strip() if a != -1 and b != -1 else l1[:600])
# 目录段本身：从 **Available Skills:** 到 **How to Use Skills**
a0, b0 = l1.find("**Available Skills:**"), l1.find("**How to Use Skills")
dir_section = l1[a0:b0].strip() if a0 != -1 and b0 != -1 else ""
print(f"\n  两个 SKILL.md 正文合计 {len(SKILL_RELEASE) + len(SKILL_LOG)} 字符；"
      f"而注入的目录段只有 {len(dir_section)} 字符")
print(f"  完整 system_message {len(l1)} 字符里，大头是 SkillsMiddleware 自带的"
      f"使用说明模板，不是 skill 内容本身")

trace_full["exp1"] = {"l1_system": l1, "l1_len": len(l1),
                      "dir_section": dir_section, "dir_len": len(dir_section),
                      "body_total_len": len(SKILL_RELEASE) + len(SKILL_LOG)}
t1.to_json(str(HERE / "trace_exp1.json"))
token_by_exp["exp1"] = t1.token_tracer.llm_calls

# =====================================================================
# 实验二：L2 按需展开，模型主动 read_file，正文第一次进上下文
# =====================================================================
hr("实验二：任务命中 description 时，模型才 read_file 读完整 SKILL.md")
skill_records2, mem_records2 = [], []
t2 = TraceModelCalls(label="实验二：按需展开")
agent2 = build_agent(skill_records2, mem_records2, t2)
cfg2 = {"configurable": {"thread_id": "exp2"}}
r2 = agent2.invoke(
    {"messages": [{"role": "user", "content": "帮我做一次上线前的发布检查，生产环境。"}], "files": make_files()},
    config=cfg2,
)

# 找模型主动读 skill 的那次工具调用
read_calls = []
for rd in t2.rounds:
    for call in rd["received"]["tool_calls"]:
        if call["name"] == "read_file":
            path = str(call["args"].get("file_path", ""))
            if "release-check" in path:
                read_calls.append({"round": rd["round"], "path": path})

print(f"模型共 {len(t2.rounds)} 轮；主动读 release-check/SKILL.md {len(read_calls)} 次")
for rc in read_calls:
    print(f"  第 {rc['round']} 轮 read_file(file_path={rc['path']!r})")

# 完整正文第一次出现在发给模型的消息里，是第几轮
first_body_round = None
for rd in t2.rounds:
    joined = " ".join(m["content"] for m in rd["sent"]["messages"])
    if "Never skip step 3" in joined:
        first_body_round = rd["round"]
        break
print(f"完整正文（'Never skip step 3'）第一次进入请求：第 {first_body_round} 轮"
      f"（读文件动作在第 {read_calls[0]['round'] if read_calls else '?'} 轮）")

print(f"\n最终回答:")
print(r2["messages"][-1].content[:400])

trace_full["exp2"] = {
    "rounds": len(t2.rounds), "read_calls": read_calls,
    "first_body_round": first_body_round,
    "answer": str(r2["messages"][-1].content),
}
t2.to_json(str(HERE / "trace_exp2.json"))
token_by_exp["exp2"] = t2.token_tracer.llm_calls

# =====================================================================
# 实验三：AGENTS.md 属于 memory，启动时全文注入（对照 skill 的目录）
# =====================================================================
hr("实验三：AGENTS.md 是 memory，启动时全文进上下文，不像 skill 只给目录")
print(f"Memory 注入段共 {len(l1_mem)} 字符")
for key in ["prod-cn-2", "two reviewers", "ONCALL.md"]:
    print(f"  含 AGENTS.md 原文 '{key}': {'是' if key in l1_mem else '否'}")
print(f"  skill 的正文独有句 'Never skip step 3' 在 memory 段里: "
      f"{'是' if 'Never skip step 3' in l1_mem else '否'}（两者是不同注入通道）")
print("\nMemory 注入段（原文，截断至 500 字）:")
print(l1_mem[:500])

trace_full["exp3"] = {"memory_system": l1_mem, "memory_len": len(l1_mem)}

# =====================================================================
# 实验四：token 差额——渐进式目录 vs 把全文塞进 system prompt
# =====================================================================
hr("实验四：量 token——渐进式目录 vs 全文塞进 system prompt")
# 用官方 tokenizer 口径：直接数 Characters 近似不可靠，改用一次真实调用量 system prompt
from langchain_openai import ChatOpenAI

def count_tokens(text):
    """用同一端点的一次真实调用拿 prompt_tokens；system 单条消息。"""
    probe = ChatOpenAI(
        model=os.environ["LANGCHAIN_MODEL"], api_key=os.environ["DEEPSEEK_API_KEY"],
        base_url="https://api.deepseek.com", temperature=0, max_tokens=1,
    )
    tr = TraceModelCalls(label="token 探针")
    # 直接调模型，用 BaseTracer 回调拿 token
    from langchain_core.callbacks import CallbackManager
    resp = probe.invoke(
        [SystemMessage(content=text), {"role": "user", "content": "hi"}],
        config={"callbacks": [tr.as_callback()]},
    )
    usages = tr.token_tracer.llm_calls
    return usages[-1]["prompt_tokens"] if usages else None

# 公平对比：同一个基底 + 同一段目录，唯一差别是"朴素做法"把两个 SKILL 全文
# 也并进了 system prompt。这样 token 差就是渐进式披露真正省下的部分。
base = "You are a release and operations assistant.\n\n" + dir_section
naive_system = base + "\n\n------ full skill instructions ------\n" + SKILL_RELEASE + "\n\n" + SKILL_LOG

tok_l1 = count_tokens(base)          # 渐进式：只有目录
tok_naive = count_tokens(naive_system)  # 朴素：目录 + 两个全文

print(f"基底相同（同一句 system prompt + 同一段目录）")
print(f"渐进式做法（目录，全文按需读）: {tok_l1} prompt tokens")
print(f"朴素做法（把两个 SKILL.md 全文也塞进来）: {tok_naive} prompt tokens")
print(f"启动省下: {tok_naive - tok_l1} tokens（两个 skill 全文那部分）")
print("（注：全文仍会在 L2 被真正用到时进入上下文；省的是没用到的那个 skill 的全文。）")

# 各实验真实 token 汇总
print("\n--- 各实验 token 用量（BaseTracer 官方通道）---")
for name, calls in token_by_exp.items():
    total = sum((c.get("prompt_tokens") or 0) for c in calls)
    print(f"  {name}: {len(calls)} 次模型调用 / {total} prompt tokens")

trace_full["exp4"] = {
    "naive_prompt_tokens": tok_naive, "l1_prompt_tokens": tok_l1,
    "saved": (tok_naive - tok_l1) if (tok_naive and tok_l1) else None,
}
trace_full["token_by_exp"] = token_by_exp

# =====================================================================
# 写产物（output.txt 由运行时重定向 stdout 生成，这里只写 trace）
# =====================================================================
with open(HERE / "trace.json", "w", encoding="utf-8") as f:
    json.dump(trace_full, f, ensure_ascii=False, indent=2)

print(f"\ntrace 已写入 {HERE / 'trace.json'}")
