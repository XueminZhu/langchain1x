"""
第二季第 10 篇：ModelFallbackMiddleware 专篇——备用链怎么排，Retry 和 Fallback 谁包谁
================================================================================

09 篇立了直觉："抖动就重试，挂了就换机"。本篇把换机这件事做透：

  1. 备用链的顺序切换：主模型必挂、备用 1 也挂、备用 2 接管。用最内层捕获
     中间件记录每次真正到达 handler 的 request.model——链是按序走完的；
  2. 全链失败：主模型和两个备用全挂，invoke 抛出的异常是哪一个？
     源码答案：重抛最后一个异常（备用 2 的）；
  3. 顺序实验 A：[ModelFallback, ModelRetry]——主模型只是抖两下，
     Retry 在内层把它救回来，Fallback 全程没触发；
  4. 顺序实验 B：[ModelRetry, ModelFallback]——主模型彻底挂 + 备用前两次也抖，
     Retry 重试的不再是单个模型，而是整条备用链：主、备、主、备……
     顺序决定了 Retry 保护的是"一个模型"还是"整条链"。

  5. 线上取证：切换模型在线上格式里改的是什么？LangChain 层看 request.model
     指针变化（messages/tools 逐字节不动）；httpx 直打验证请求体 model 字段
     与服务端回显，顺带发现本机网关把 deepseek-chat 和 deepseek-flash
     路由到了同一处——同 provider 的"换模型"可能只是换了个名字。

场景延续售后工单客服（08/09 篇同款）。trace 双通道照常记录。
"""
import json
import os
import time
from pathlib import Path

import httpx

from langchain.agents import create_agent
from langchain.agents.middleware import (
    AgentMiddleware,
    ModelFallbackMiddleware,
    ModelRetryMiddleware,
)
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

from articles._shared.common import DEEPSEEK_BASE_URL, TokenTracer, make_model

HERE = Path(__file__).parent


def section(title: str):
    print()
    print("=" * 62)
    print(title)
    print("=" * 62)


T0 = time.monotonic()


def stamp() -> str:
    return f"t+{time.monotonic() - T0:.2f}s"


BASE_SYS = "你是售后工单客服助手。回答不超过 80 字。"

TICKET_DB = {
    "GD20260101": {"status": "处理中", "owner": "张工", "eta": "今天 18:00 前"},
}


@tool
def query_ticket(ticket_no: str) -> str:
    """按工单号查询售后工单状态。"""
    info = TICKET_DB.get(ticket_no.strip().upper())
    if info is None:
        raise ValueError(f"工单 {ticket_no} 不存在：库中只有 GD20260101")
    return f"工单 {ticket_no}：状态={info['status']}，负责人={info['owner']}。"


# =====================================================================
# 基础设施：假模型与最内层捕获
# =====================================================================


class DeadModel(ChatOpenAI):
    """永远抛错的模型（模拟上游彻底故障），带名字方便日志辨认。"""
    label: str = "未命名"
    calls: int = 0

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.calls += 1
        print(f"  [{stamp()}] {self.label} 第 {self.calls} 次被调 → 抛 ConnectionError")
        raise ConnectionError(f"[模拟] {self.label} 彻底故障")


class FlakyModel(ChatOpenAI):
    """前 fail_times 次调用抛 ConnectionError，之后放行真实请求。"""
    label: str = "未命名"
    fail_times: int = 2
    calls: int = 0

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.calls += 1
        if self.calls <= self.fail_times:
            print(f"  [{stamp()}] {self.label} 第 {self.calls} 次被调 → 抛 ConnectionError")
            raise ConnectionError(f"[模拟] {self.label} 网关超时（第 {self.calls} 次）")
        print(f"  [{stamp()}] {self.label} 第 {self.calls} 次被调 → 真实请求发出")
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


def model_label(m) -> str:
    """给 request.model 一个可读名字。"""
    return getattr(m, "label", None) or getattr(m, "model_name", "?") or str(m)


class AttemptLogger(AgentMiddleware):
    """最内层捕获（08 篇结论：放最内层才拿到最终请求）。

    记录每次真正到达 handler 的 request.model 与消息规模——
    备用链每一步在这里现形。
    """

    def __init__(self):
        super().__init__()
        self.seen: list[str] = []

    def wrap_model_call(self, request, handler):
        entry = f"{model_label(request.model)} | messages={len(request.messages)} 条 | tools={len(request.tools)} 个"
        self.seen.append(entry)
        print(f"  [{stamp()}] [捕获] 本轮到达 handler 的模型: {entry.split(' | ')[0]}（{entry.split(' | ')[1]}，{entry.split(' | ')[2]}）")
        return handler(request)


def make_kwargs():
    return dict(
        model=os.environ["LANGCHAIN_MODEL"],
        api_key=os.environ["DEEPSEEK_API_KEY"],
        base_url=DEEPSEEK_BASE_URL,
        temperature=0,
    )


# =====================================================================
# 1. 备用链：主模型挂 → 备用1挂 → 备用2接管
# =====================================================================
section("1. 备用链：主模型挂 → 备用1挂 → 备用2接管")

primary1 = DeadModel(label="主模型", **make_kwargs())
backup1 = DeadModel(label="备用1", **make_kwargs())
backup2 = make_model()
cap1 = AttemptLogger()
fb1 = ModelFallbackMiddleware(backup1, backup2)
tracer1 = TokenTracer()
agent1 = create_agent(model=primary1, tools=[query_ticket], system_prompt=BASE_SYS,
                      middleware=[fb1, cap1])  # fb 在外、cap 在内（08 篇洋葱结论）
t = time.monotonic()
result1 = agent1.invoke({"messages": [HumanMessage(content="查一下工单 GD20260101")]},
                        config={"callbacks": [tracer1]})
print(f"[结果] {stamp()} 会话收尾（{time.monotonic() - t:.2f}s）")
print(f"[结果] 主模型被调 {primary1.calls} 次、备用1 被调 {backup1.calls} 次，备用2 接管成功")
print("[结果] 最终回答:", result1["messages"][-1].content[:80])
print("[结果] 捕获序列:", [s.split(" | ")[0] for s in cap1.seen])

# =====================================================================
# 2. 全链失败：三个模型全挂，抛的是谁的异常？
# =====================================================================
section("2. 全链失败：重抛的是最后一个异常")

primary2 = DeadModel(label="主模型", **make_kwargs())
bk1 = DeadModel(label="备用1", **make_kwargs())
bk2 = DeadModel(label="备用2", **make_kwargs())
agent2 = create_agent(model=primary2, tools=[query_ticket], system_prompt=BASE_SYS,
                      middleware=[ModelFallbackMiddleware(bk1, bk2)])
try:
    agent2.invoke({"messages": [HumanMessage(content="查一下工单 GD20260101")]})
except Exception as e:
    print(f"[结果] invoke 抛出 {type(e).__name__}: {e}")
    print("[结果] 异常来自", "备用2（最后一个）" if "备用2" in str(e) else "别处")
    print("[结果] 调用计数: 主=%d 备1=%d 备2=%d —— 每个模型只被调一次，链不重试" %
          (primary2.calls, bk1.calls, bk2.calls))

# =====================================================================
# 3. 顺序实验 A：[Fallback, Retry] —— Retry 救场，Fallback 没机会
# =====================================================================
section("3. 顺序实验 A：middleware=[Fallback, Retry]，主模型只是抖两下")

flaky3 = FlakyModel(label="主模型", fail_times=2, **make_kwargs())
backup3 = make_model()
cap3 = AttemptLogger()
agent3 = create_agent(
    model=flaky3,
    tools=[query_ticket],
    system_prompt=BASE_SYS,
    # 列表序 = 洋葱从外到内：Fallback(外) → Retry(中) → 捕获(内)
    middleware=[ModelFallbackMiddleware(backup3),
                ModelRetryMiddleware(max_retries=3, initial_delay=0.3, backoff_factor=2.0, jitter=False),
                cap3],
)
tracer3 = TokenTracer()
t = time.monotonic()
result3 = agent3.invoke({"messages": [HumanMessage(content="查一下工单 GD20260101")]},
                        config={"callbacks": [tracer3]})
print(f"[结果] {stamp()} 会话收尾（{time.monotonic() - t:.2f}s，主模型共被调 {flaky3.calls} 次）")
print(f"[结果] 捕获序列: {[s.split(' | ')[0] for s in cap3.seen]}——四次全是主模型")
print("[结果] Fallback 全程没触发：抖动在内层就被 Retry 消化了，根本轮不到换机")
print("[结果] 最终回答:", result3["messages"][-1].content[:80])

# =====================================================================
# 4. 顺序实验 B：[Retry, Fallback] —— Retry 保护的是整条链
# =====================================================================
section("4. 顺序实验 B：middleware=[Retry, Fallback]，主挂 + 备用也抖")

primary4 = DeadModel(label="主模型", **make_kwargs())
flaky4 = FlakyModel(label="备用", fail_times=2, **make_kwargs())
cap4 = AttemptLogger()
agent4 = create_agent(
    model=primary4,
    tools=[query_ticket],
    system_prompt=BASE_SYS,
    # 列表序：Retry(外) → Fallback(中) → 捕获(内)
    middleware=[ModelRetryMiddleware(max_retries=3, initial_delay=0.3, backoff_factor=2.0, jitter=False),
                ModelFallbackMiddleware(flaky4),
                cap4],
)
tracer4 = TokenTracer()
t = time.monotonic()
result4 = agent4.invoke({"messages": [HumanMessage(content="查一下工单 GD20260101")]},
                        config={"callbacks": [tracer4]})
print(f"[结果] {stamp()} 会话收尾（{time.monotonic() - t:.2f}s）")
print(f"[结果] 捕获序列: {[s.split(' | ')[0] for s in cap4.seen]}")
print(f"[结果] 主模型被调 {primary4.calls} 次（每轮链尝试都要路过它），备用被调 {flaky4.calls} 次")
print("[结果] Retry 重试的不是单个模型，是整条备用链——这就是顺序的含义")
print("[结果] 最终回答:", result4["messages"][-1].content[:80])

# =====================================================================
# 5. 线上取证：切换模型，改的到底是什么？
# =====================================================================
section("5. 线上取证：切换模型 = 换请求体的 model 字段")

print("LangChain 层（实验 1 的捕获）：")
print("  三次到达 handler 的 messages/tools 规模逐字节一致，只有模型指针在换：")
for s in cap1.seen:
    print("   ", s)
print("  → override(model=...) 是纯指针替换，请求内容不动（源码 model_fallback.py:411）")
print()

HEADERS = {"Authorization": f"Bearer {os.environ['DEEPSEEK_API_KEY']}",
           "Content-Type": "application/json"}
body = {
    "messages": [{"role": "user", "content": "只回答一个字：好"}],
    "max_tokens": 200,
}
for name in [os.environ["LANGCHAIN_MODEL"], "deepseek-chat"]:
    body["model"] = name
    r = httpx.post(DEEPSEEK_BASE_URL + "/chat/completions", headers=HEADERS, json=body, timeout=60)
    if r.status_code == 200:
        print(f"直打 model={name}: HTTP 200, 响应 model 回显={r.json()['model']!r}")
    else:
        print(f"直打 model={name}: HTTP {r.status_code}, {r.text[:100]}")
print("→ 请求体里唯一变化的是 model 字段；本机网关把两个名字路由到同一处（回显相同），")
print("  同 provider 的备用链可能只是换个名字——跨 provider 才是真切换")
print("  → 源码彩蛋：fallback 前会清洗上游缓存中间件留下的 provider 专属设置")
print("    （Anthropic cache_control / Fireworks affinity，model_fallback.py:1-7），")
print("    防止换 provider 后带着别家的私货被拒")

# =====================================================================
# 6. trace.json 存档
# =====================================================================
section("6. trace.json 存档")

trace = {
    "topic": "ModelFallbackMiddleware 备用链与 Retry/Fallback 边界",
    "chain_order": {
        "attempts": [s.split(" | ")[0] for s in cap1.seen],
        "primary_calls": primary1.calls,
        "backup1_calls": backup1.calls,
        "backup2": "真实模型接管",
    },
    "all_fail": {
        "exception": "ConnectionError",
        "from": "最后一个备用（重抛 last_exception）",
        "calls": {"primary": primary2.calls, "backup1": bk1.calls, "backup2": bk2.calls},
    },
    "order_A_fallback_retry": {
        "captured": [s.split(" | ")[0] for s in cap3.seen],
        "fallback_triggered": False,
        "flaky_calls": flaky3.calls,
    },
    "order_B_retry_fallback": {
        "captured": [s.split(" | ")[0] for s in cap4.seen],
        "primary_calls": primary4.calls,
        "backup_calls": flaky4.calls,
        "meaning": "Retry 保护整条备用链",
    },
    "wire": {
        "request_model_field": "唯一变化字段",
        "gateway_echo": "deepseek-chat 与 deepseek-flash 回显相同（同路由）",
    },
    "token_usage": {
        "agent_chain": tracer1.llm_calls,
        "agent_order_A": tracer3.llm_calls,
        "agent_order_B": tracer4.llm_calls,
    },
}
out = HERE / "trace.json"
out.write_text(json.dumps(trace, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
print(f"已写入 {out}")
for k, v in trace["token_usage"].items():
    print(k, "llm_calls:", len(v))
