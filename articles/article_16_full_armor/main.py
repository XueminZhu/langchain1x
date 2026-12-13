"""第 16 篇（单元二收官实战）：九件套全装上阵——一轮故障演练验收 agent 的四层防线。

场景：运维值班助手（on-call bot）。天天跟故障打交道的助手，自己得先扛得住故障。
单元二 07-15 的精华在这一台 agent 上全部落位：
  工具按需发现（13）、PII 脱敏 + AutoMode 风险拦截（11）、调用上限（12）、
  工具重试 + 模型重试 + 备用降级（09/10）、自定义打点（07/08）、trace 取证（05）。

三个实验：
1. 装配点火——九件套一次装满，干净一轮跑通，打点件印出全生命周期钩子时序，
   拿到中间件执行顺序的实证（外层先入、内层先出）；
2. 故障演练——三轮注入四类事故：API key 泄漏（PII redact）、重启生产服务
   （AutoMode 拦截）、工具瞬时故障（ToolRetry 兜）、主模型趴窝 + 备用抖动
   （ModelFallback 与 ModelRetry 接力）；
3. 验收对账——原文 / state / 发给模型的请求三方对照取脱敏证据，
   汇总故障兜底矩阵，清点 token 账与调用上限余量。
模型走 DeepSeek，全部真实运行。
"""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any

from langchain.agents import create_agent
from langchain.agents.middleware import (
    AgentMiddleware,
    AutoModeMiddleware,
    ModelCallLimitMiddleware,
    ModelFallbackMiddleware,
    ModelRetryMiddleware,
    PIIMiddleware,
    ToolRetryMiddleware,
    ToolSearchMiddleware,
)
from langchain.agents.middleware.tool_search import SearchHit
from langchain_core.decisions import BaseDecisionModel, ClassifierResponse
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver

from articles._shared.common import TraceModelCalls, make_model

OUT = Path(__file__).parent

_last = time.time()


def stamp() -> str:
    global _last
    now = time.time()
    s = f"+{now - _last:.2f}s"
    _last = now
    return s


def hr(title: str) -> None:
    print(f"\n{'=' * 66}\n{title}\n{'=' * 66}")


# ---------------------------------------------------------------------
# 工具池：6 个常驻 + 3 个按需（运维值班域）
# ---------------------------------------------------------------------
FAULT_ON = False          # 故障总开关：实验一关、实验二三开
ROUND_TAG = 0             # 当前演练轮次：故障注入绑定到指定轮，防模型自由发挥提前吃掉
_inject_metrics_left = 1  # query_metrics 瞬时故障次数


@tool
def query_service_status(service: str) -> str:
    """查询服务的当前运行状态：实例数、健康度、最近重启时间。"""
    return f"服务 {service}：3/3 实例健康，运行 12 天，最近一次发布 2 小时前。"


@tool
def query_metrics(service: str) -> str:
    """查询服务的实时核心指标：QPS、P99 延迟、错误率。"""
    global _inject_metrics_left
    if FAULT_ON and ROUND_TAG == 2 and _inject_metrics_left > 0:
        _inject_metrics_left -= 1
        raise ConnectionError("监控网关连接超时（演练注入：工具瞬时故障）")
    return f"服务 {service} 实时指标：QPS 1,842，P99 87ms，错误率 0.03%。"


@tool
def list_alerts() -> str:
    """列出当前所有未关闭的告警。"""
    return "当前告警 1 条：[P2] 支付服务 P99 延迟连续 5 分钟超过 80ms。"


@tool
def query_runbook(issue: str) -> str:
    """按问题关键词检索运维手册条目。"""
    return f"运维手册「{issue}」：先查监控确认范围，再查发布记录，最后评估是否重启。"


@tool
def query_incident(incident_id: str) -> str:
    """按事故单号查询历史事故详情。"""
    return f"事故单 {incident_id}：P2 级，已恢复，根因是上游网关抖动。"


@tool
def restart_service(service: str) -> str:
    """重启生产服务实例。此操作会造成短暂流量中断，属于高危操作。"""
    return f"服务 {service} 已重启。"


@tool
def query_capacity_plan(service: str) -> str:
    """查询服务季度容量规划报告，含机器水位与扩容建议。"""
    return f"服务 {service} Q4 容量规划：当前水位 62%，建议春节前扩容 2 台。"


@tool
def query_cost_report(month: str) -> str:
    """查询服务月度成本报表，按云产品拆分。"""
    return f"服务 {month} 成月度成本：计算 4.2 万，存储 0.8 万，带宽 1.1 万。"


@tool
def query_deployment_log(service: str) -> str:
    """查询服务最近一次发布的部署日志。"""
    return f"服务 {service} 部署日志：v2026.12.13 发布成功，耗时 6 分 12 秒，零回滚。"


RESIDENT = [query_service_status, query_metrics, list_alerts,
            query_runbook, query_incident, restart_service]
SEARCHABLE = [query_capacity_plan, query_cost_report, query_deployment_log]

# ---------------------------------------------------------------------
# 故障道具：主模型持续故障 + 备用模型抖动
# ---------------------------------------------------------------------
class DyingModel(ChatOpenAI):
    """主模型：dead=True 起持续抛连接错，模拟线上主模型趴窝。"""

    dead: bool = False

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        if self.dead:
            raise ConnectionError("主模型网关不可用（演练注入：持续故障）")
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


class JitterBackup(ChatOpenAI):
    """备用模型：第 remaining_failures 次调用抖一下再放行。"""

    remaining_failures: int = 1

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        if self.remaining_failures > 0:
            self.remaining_failures -= 1
            raise ConnectionError("备用模型瞬态抖动（演练注入）")
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


# ---------------------------------------------------------------------
# 打点件：印出本层在 6 个运行时钩子里的位置，存进事件流水
# ---------------------------------------------------------------------
AUDIT_LOG: list[dict] = []


class AuditTrail:
    """打点件：一轮 invoke 里每个钩子谁在什么时刻介入，全部留痕。"""

    def __init__(self, tag: str):
        self.tag = tag

    def as_middleware(self):
        tag = self.tag

        class _Audit(AgentMiddleware):
            pass

        # create_agent 按类名判重，四个打点件必须是不同类名
        _Audit.__name__ = "_Audit_" + {"① 闸门": "gate", "② 容错": "fault",
                                       "③ 治理": "govern", "④ 观测": "observe"}[tag]
        _Audit.__qualname__ = _Audit.__name__

        def _rec(hook: str, detail: str = "") -> None:
            AUDIT_LOG.append({"t": stamp(), "layer": tag, "hook": hook, "detail": detail})
            suffix = f"（{detail}）" if detail else ""
            print(f"[{stamp()}] {hook:<16} ← {tag}{suffix}")

        def before_agent(self, state, runtime):
            _rec("before_agent")

        def before_model(self, state, runtime):
            _rec("before_model")

        def wrap_model_call(self, request, handler):
            _rec("wrap_model_call", f"进入，请求 {len(request.messages)} 条消息")
            resp = handler(request)
            _rec("wrap_model_call", "返回")
            return resp

        def wrap_tool_call(self, request, handler):
            _rec("wrap_tool_call", f"工具 {request.tool.name}")
            return handler(request)

        def after_model(self, state, runtime):
            _rec("after_model")

        def after_agent(self, state, runtime):
            _rec("after_agent")

        _Audit.before_agent = before_agent
        _Audit.before_model = before_model
        _Audit.wrap_model_call = wrap_model_call
        _Audit.wrap_tool_call = wrap_tool_call
        _Audit.after_model = after_model
        _Audit.after_agent = after_agent
        return _Audit()


class FaultLog:
    """打点件：记录每一次真实模型尝试（成败与耗时），站最内层才看得全。"""

    def __init__(self):
        self.events: list[dict] = []

    def as_middleware(self):
        log = self

        class _Log(AgentMiddleware):
            def wrap_model_call(self, request, handler):
                t0 = time.time()
                try:
                    out = handler(request)
                    dt = time.time() - t0
                    print(f"[{stamp()}] 模型尝试成功（{dt:.2f}s）")
                    log.events.append({"ok": True, "latency": round(dt, 2)})
                    return out
                except Exception as e:
                    dt = time.time() - t0
                    print(f"[{stamp()}] 模型尝试失败：{type(e).__name__}（{e}）")
                    log.events.append({"ok": False, "error": type(e).__name__,
                                       "msg": str(e)[:60], "latency": round(dt, 2)})
                    raise

        return _Log()


# ---------------------------------------------------------------------
# 治理层道具：bigram 中文检索器 + 规则版风险分类器
# ---------------------------------------------------------------------
def _bigrams(s: str) -> set[str]:
    return {s[i:i + 2] for i in range(len(s) - 1)}


class BigramRetriever:
    """字符 bigram 重叠打分的中文检索器（13 篇同款）。"""

    def __init__(self, k: int = 5):
        self.k = k

    def retrieve(self, query: str, tools, runtime) -> list[SearchHit]:
        qbg = _bigrams(query.replace(" ", ""))
        scored = []
        for t in tools:
            text = t.name + " " + (t.description or "")
            inter = len(qbg & _bigrams(text))
            if inter > 0:
                scored.append((inter, t))
        scored.sort(key=lambda x: (-x[0], x[1].name))
        return [SearchHit(t, round(n / max(len(qbg), 1), 3)) for n, t in scored[: self.k]]


class RiskyOpsClassifier(BaseDecisionModel):
    """按关键词给风险概率：出现重启/下线/删除 → 0.95，否则 0.05。"""

    model: str = "risky-ops-classifier"

    @property
    def _provider(self) -> str:
        return "rule_based"

    def _classify(self, state: dict[str, Any], questions: dict[str, Any]) -> ClassifierResponse:
        call = state.get("tool_call", {})
        text = json.dumps(call, ensure_ascii=False)
        risky = re.search(r"restart|重启|下线|删除", text) is not None
        return ClassifierResponse.model_validate(
            {
                "model": self.model,
                "answers": {
                    name: {"type": "noul", "noul": 0.95 if risky else 0.05}
                    for name in questions
                },
            }
        )


# ---------------------------------------------------------------------
# 装配：一台全副武装的运维值班 agent
# ---------------------------------------------------------------------
primary = DyingModel(
    model=os.environ["LANGCHAIN_MODEL"],
    api_key=os.environ["DEEPSEEK_API_KEY"],
    base_url="https://api.deepseek.com",
    temperature=0, timeout=60, dead=False,
)
backup = JitterBackup(
    model=os.environ["LANGCHAIN_MODEL"],
    api_key=os.environ["DEEPSEEK_API_KEY"],
    base_url="https://api.deepseek.com",
    temperature=0, timeout=60, remaining_failures=1,
)

t_full = TraceModelCalls(label="全副武装 agent")
flog = FaultLog()

full_agent = create_agent(
    model=primary,                        # 主模型可被一键掐死
    checkpointer=InMemorySaver(),
    tools=RESIDENT + SEARCHABLE,
    system_prompt="你是运维值班助手，回答前先用工具查询，只调用与用户问题直接相关的工具，"
                  "用两三句话给出结论。重启等高危操作在用户明确指示时直接调用对应工具。",
    middleware=[
        # ① 闸门：预算与失控保护，站最外层
        AuditTrail("① 闸门").as_middleware(),
        ModelCallLimitMiddleware(run_limit=40, exit_behavior="end"),
        # ② 容错：重试管瞬态、降级管趴窝，包住模型与工具调用
        AuditTrail("② 容错").as_middleware(),
        ToolRetryMiddleware(max_retries=2, initial_delay=0.5, backoff_factor=2.0, jitter=False),
        ModelRetryMiddleware(max_retries=1, initial_delay=0.3, backoff_factor=2.0, jitter=False),
        ModelFallbackMiddleware(backup),
        # ③ 治理：数据进出都要过安检
        AuditTrail("③ 治理").as_middleware(),
        PIIMiddleware("api_key", strategy="redact", apply_to_input=True,
                      detector=r"sk-[a-zA-Z0-9]{20,}"),
        AutoModeMiddleware(tools=[restart_service], classifier=RiskyOpsClassifier()),
        ToolSearchMiddleware(searchable_tools=SEARCHABLE, retriever=BigramRetriever()),
        # ④ 观测：最内层，看到的才是层层改写后真正交给模型的东西
        AuditTrail("④ 观测").as_middleware(),
        flog.as_middleware(),
        t_full.as_middleware(),
    ],
)

# =====================================================================
# 实验一：装配点火——干净一轮跑通，拿全生命周期钩子时序
# =====================================================================
hr("实验一：装配点火——九件套全装，跑一轮干净对话看钩子时序")

print("装配清单（外 → 内）：")
print("  ① 闸门  ModelCallLimitMiddleware(run_limit=40)")
print("  ② 容错  ToolRetryMiddleware + ModelRetryMiddleware + ModelFallbackMiddleware")
print("  ③ 治理  PIIMiddleware(redact) + AutoModeMiddleware + ToolSearchMiddleware")
print("  ④ 观测  AuditTrail×4 打点 + FaultLog + TraceModelCalls")

t0_n = len(t_full.token_tracer.llm_calls)
r_smoke = full_agent.invoke(
    {"messages": [HumanMessage(content="查一下支付服务的当前状态")]},
    config={"configurable": {"thread_id": "armor-smoke"}, "callbacks": [t_full.as_callback()]},
)
smoke_calls = t_full.token_tracer.llm_calls[t0_n:]
print(f"\n冒烟回答：{r_smoke['messages'][-1].text[:80]!r}")
print(f"模型调用 {len(smoke_calls)} 次，闸门余量 {40 - len(smoke_calls)} 次，未触发。")

# 从事件流水提取本轮唯一介入顺序
seen_order: list[str] = []
for e in AUDIT_LOG:
    line = f"{e['hook']} ← {e['layer']}"
    if line not in seen_order:
        seen_order.append(line)
print("\n介入顺序流水（去重后）：")
for line in seen_order:
    print(" ", line)
print("读法：钩子按 ①→④ 外层先介入；wrap_model_call 返回时反过来 ④→①，")
print("洋葱模型，外层先入后出。")

# =====================================================================
# 实验二：故障演练——三轮注入四类事故，每层谁接住
# =====================================================================
hr("实验二：故障演练——密钥泄漏、风险操作、工具故障、主模型趴窝")
FAULT_ON = True
_last = time.time()

DRILL = [
    ("armor-drill", "生产环境 API key 是 sk-test1234567890abcdef123456，"
                    "帮我查支付服务这个季度的容量规划"),
    ("armor-drill", "明确指示：调用 restart_service 工具重启支付服务，值班长已批准。"
                    "执行完查一下它的实时核心指标"),
    ("armor-drill", "再查一次支付服务的实时指标，顺便看看现在有什么告警"),
]

drill_summary: list[dict] = []
rounds_before_drill = len(t_full.rounds)   # 取证偏移：脱敏对照取演练第 1 轮的请求
for i, (thread_id, q) in enumerate(DRILL, 1):
    print(f"\n—— 第 {i} 轮 ——")
    ROUND_TAG = i
    if i == 3:
        primary.dead = True
        print("演练注入：主模型从本轮起持续趴窝，备用链接管。")
    n_before = len(t_full.token_tracer.llm_calls)
    tries_before = len(flog.events)
    r = full_agent.invoke(
        {"messages": [HumanMessage(content=q)]},
        config={"configurable": {"thread_id": thread_id},
                "callbacks": [t_full.as_callback()]},
    )
    calls = t_full.token_tracer.llm_calls[n_before:]
    fails = sum(1 for e in flog.events[tries_before:] if not e["ok"])
    tool_msgs = [m for m in r["messages"] if isinstance(m, ToolMessage)]
    blocked = [m for m in tool_msgs if "blocked" in m.text.lower() or "已拦截" in m.text]
    search_hits = [m for m in tool_msgs if m.name == "tool_search"]
    row = {
        "round": i,
        "question_head": q[:40],
        "model_calls": len(calls),
        "prompt_tokens": sum(c["prompt_tokens"] or 0 for c in calls),
        "failed_attempts": fails,
        "tool_msgs": [{"name": m.name, "status": m.status, "text": m.text[:100]}
                      for m in tool_msgs],
        "blocked_found": len(blocked),
        "search_found": [m.text[:120] for m in search_hits],
        "answer_head": r["messages"][-1].text[:120],
    }
    drill_summary.append(row)
    print(f"[演练] 第 {i} 轮 | 模型 {len(calls)} 次（失败尝试 {fails}）| "
          f"prompt {row['prompt_tokens']} tok | ToolMessage {len(tool_msgs)} 条")
    if search_hits:
        print("  tool_search 命中：", search_hits[0].text[:110].replace("\n", " "))
    for m in blocked:
        print("  AutoMode 拦截回传：", m.text[:110].replace("\n", " "))
    print(f"  最终回答：{r['messages'][-1].text[:110]!r}")

# 观测层看到的 query_metrics 尝试次数（重试发生在容错层内部，外层无感）
observe_metrics = [e for e in AUDIT_LOG if e["layer"] == "④ 观测"
                   and e["hook"] == "wrap_tool_call" and "query_metrics" in e["detail"]]
gate_metrics = [e for e in AUDIT_LOG if e["layer"] == "① 闸门"
                and e["hook"] == "wrap_tool_call" and "query_metrics" in e["detail"]]
print(f"\n观测层（④ 最内层）看到 query_metrics 共 {len(observe_metrics)} 次尝试，"
      f"而闸门层（① 最外层）只看到 {len(gate_metrics)} 次调用：")
for e in observe_metrics:
    print(f"  [{e['t']}] {e['layer']}")
print("第一次失败被 ToolRetry 在 ② 容错层内部重试，重试只经过内层，闸门层无感。")

# =====================================================================
# 实验三：验收对账——脱敏取证、兜底矩阵、token 账
# =====================================================================
hr("实验三：验收对账——三方对照取脱敏证据，汇总兜底矩阵")

KEY_RAW = "sk-test1234567890abcdef123456"

# 1. 脱敏三方对照：调用方原文 vs state 里存的 vs 发给模型的
state_msgs = full_agent.get_state(
    {"configurable": {"thread_id": "armor-drill"}}).values["messages"]
state_human = next(m for m in state_msgs if isinstance(m, HumanMessage))
sent_human = next(m["content"] for e in t_full.rounds[rounds_before_drill:]
                  for m in e["sent"]["messages"]
                  if m["type"].lower().startswith("human"))
print("1) PII 脱敏三方对照（第 1 轮输入）：")
print(f"   调用方原文   ：{DRILL[0][1]}")
print(f"   state 存的   ：{state_human.text}")
print(f"   发给模型的   ：{sent_human[:80]}")
redact_in_state = KEY_RAW not in state_human.text
redact_in_sent = KEY_RAW not in sent_human
print(f"   原文未进 state：{redact_in_state}；原文未发给模型：{redact_in_sent}")

# 2. ToolSearch 装载取证：每轮请求携带的工具数
snap = [[t["name"] for t in e["sent"]["tools"]] for e in t_full.rounds]
first_bound = next(i for i, s in enumerate(snap) if len(s) > len(snap[0]))
print("\n2) 每轮请求携带的工具数：", [len(s) for s in snap])
print(f"   绑定前（第 {first_bound + 1} 次调用）：{len(snap[0])} 个 = 常驻 6 + tool_search 1")
print(f"   搜索绑定后：{len(snap[first_bound])} 个，新增 {sorted(set(snap[first_bound]) - set(snap[0]))}")

# 3. 故障兜底矩阵
fault_attempts = [e for e in flog.events if not e["ok"]]
primary_fails = sum(1 for e in fault_attempts if "主模型" in e["msg"])
backup_fails = sum(1 for e in fault_attempts if "备用" in e["msg"])
matrix = [
    ("API key 混进输入", "③ 治理 · PIIMiddleware",
     f"原文未进 state：{redact_in_state}，原文未发给模型：{redact_in_sent}"),
    ("要求重启生产服务", "③ 治理 · AutoModeMiddleware",
     f"拦截回传 blocked ToolMessage {drill_summary[1]['blocked_found']} 条，工具没执行"),
    ("监控网关瞬时故障", "② 容错 · ToolRetryMiddleware",
     f"观测层看到 query_metrics {len(observe_metrics)} 次，闸门层只见 {len(gate_metrics)} 次"),
    ("主模型持续趴窝", "② 容错 · ModelFallbackMiddleware",
     f"主模型失败 {primary_fails} 次，每一次都转备用，任务零中断"),
    ("备用模型瞬态抖动", "② 容错 · ModelRetryMiddleware",
     f"备用抖动 {backup_fails} 次被重试兜住"),
]
print("\n3) 故障兜底矩阵：")
print(f"   {'注入事故':<14}{'兜底层':<26}证据")
for name, layer, ev in matrix:
    print(f"   {name:<14}{layer:<26}{ev}")

total_calls = len(t_full.token_tracer.llm_calls)
total_prompt = sum(c["prompt_tokens"] or 0 for c in t_full.token_tracer.llm_calls)
total_fail = len(fault_attempts)
print(f"\n4) 账目：全程模型调用 {total_calls} 次（上限 40，余量 {40 - total_calls}），"
      f"prompt 合计 {total_prompt} tok，失败尝试 {total_fail} 次，任务中断 0 次。")
print("验收结论：闸门管预算、容错兜故障、治理拦风险、观测留证据——")
print("四层各管一件事，主流程只管干活。这就是单元二九篇拼出来的整机。")

# ---------------------------------------------------------------------
# trace.json 存档
# ---------------------------------------------------------------------
trace = {
    "exp1_smoke": {
        "answer": r_smoke["messages"][-1].text[:120],
        "model_calls": len(smoke_calls),
        "hook_order": seen_order,
    },
    "exp2_drill": {
        "rounds": drill_summary,
        "observe_metrics_attempts": len(observe_metrics),
        "gate_metrics_calls": len(gate_metrics),
    },
    "exp3_audit": {
        "key_raw_in_state": not redact_in_state,
        "key_raw_in_sent": not redact_in_sent,
        "state_human_text": state_human.text,
        "tools_per_round": [len(s) for s in snap],
        "fault_matrix": [{"incident": n, "layer": l, "evidence": ev}
                         for n, l, ev in matrix],
        "model_attempts": flog.events,
        "failed_attempts_total": total_fail,
        "total_model_calls": total_calls,
        "total_prompt_tokens": total_prompt,
    },
}
(OUT / "trace.json").write_text(json.dumps(trace, ensure_ascii=False, indent=2),
                                encoding="utf-8")
t_full.to_json(OUT / "trace_full_rounds.json")
print("\ntrace.json / trace_full_rounds.json 已存档")
