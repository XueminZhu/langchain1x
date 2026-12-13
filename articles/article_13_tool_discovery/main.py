"""第二季第 13 篇：工具按需发现——ToolSearchMiddleware 与 LLMToolSelectorMiddleware。

五个实验：
1. 全量对照：20 个工具全部绑定，主模型每轮都背 20 个 schema 的 token 账
2. ToolSearchMiddleware + 默认 BM25：中文查询 0 命中——_WORD 分词只认英文和数字
3. 自定义中文检索器（bigram 重叠）+ loading="bind"：搜到 → bind → 调用成功，
   取证每轮请求里的工具数变化（17+1 → 17+1+1）
4. loading="dispatch"：工具列表恒定不变，模型经 call_tool 执行找到的工具
5. LLMToolSelectorMiddleware(max_tools=3)：主模型请求 20→3，
   选择调用是独立的一次 LLM 调用，token 单独记账
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from langchain.agents import create_agent
from langchain.agents.middleware import LLMToolSelectorMiddleware, ToolSearchMiddleware
from langchain.agents.middleware.tool_search import SearchHit
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.tools import tool

from articles._shared.common import TraceModelCalls, make_model

HERE = Path(__file__).parent


def section(title: str):
    print()
    print("=" * 62)
    print(title)
    print("=" * 62)


T0 = time.monotonic()


def stamp() -> str:
    return f"t+{time.monotonic() - T0:.2f}s"


def hr(title: str) -> None:
    print(f"\n{'-' * 46}\n{title}\n{'-' * 46}")


# =====================================================================
# 工具池：17 个常驻 + 3 个按需（客服域）
# =====================================================================
@tool
def query_order(order_id: str) -> str:
    """按订单号查询订单基础信息。"""
    return f"订单 {order_id}：已签收，签收人王小明。"


@tool
def refund_order(order_id: str) -> str:
    """给订单执行退款操作。"""
    return f"订单 {order_id} 已退款。"


@tool
def apply_coupon(code: str) -> str:
    """核销一张优惠券。"""
    return f"优惠券 {code} 已核销。"


@tool
def query_points(user_id: str) -> str:
    """查询会员积分余额。"""
    return f"用户 {user_id} 积分余额 3,200。"


@tool
def change_address(order_id: str, address: str) -> str:
    """修改订单收货地址。"""
    return f"订单 {order_id} 收货地址已改为 {address}。"


@tool
def cancel_order(order_id: str) -> str:
    """取消未发货的订单。"""
    return f"订单 {order_id} 已取消。"


@tool
def query_invoice(order_id: str) -> str:
    """查询订单的开票状态。"""
    return f"订单 {order_id} 发票已开具。"


@tool
def apply_invoice(order_id: str, title: str) -> str:
    """为订单申请开具发票。"""
    return f"订单 {order_id} 发票申请已提交，抬头 {title}。"


@tool
def query_stock(sku: str) -> str:
    """查询商品库存。"""
    return f"商品 {sku} 库存 156 件。"


@tool
def recommend_product(keyword: str) -> str:
    """按关键词推荐商品。"""
    return f"推荐商品：无线降噪耳机 Pro（关键词 {keyword}）。"


@tool
def query_warehouse(warehouse_id: str) -> str:
    """查询仓库信息。"""
    return f"仓库 {warehouse_id}：华东仓，正常运营。"


@tool
def submit_review(order_id: str, content: str) -> str:
    """提交订单评价。"""
    return f"订单 {order_id} 评价已提交。"


@tool
def query_review(sku: str) -> str:
    """查询商品评价。"""
    return f"商品 {sku} 好评率 97%。"


@tool
def apply_aftermarket(order_id: str, reason: str) -> str:
    """提交售后维修申请。"""
    return f"订单 {order_id} 售后申请已提交（{reason}）。"


@tool
def query_blacklist(user_id: str) -> str:
    """查询用户风控状态。"""
    return f"用户 {user_id} 风控状态正常。"


@tool
def escalate_human(issue: str) -> str:
    """升级转人工客服。"""
    return f"问题「{issue}」已转人工，排队第 3 位。"


@tool
def query_member(user_id: str) -> str:
    """查询会员等级与权益。"""
    return f"用户 {user_id}：黄金会员。"


@tool
def track_logistics(order_id: str) -> str:
    """查询订单物流轨迹，返回运输状态和包裹当前位置。"""
    return "物流轨迹：已从杭州转运中心发出，当前在运输途中，预计明天送达。"


@tool
def modify_logistics(order_id: str, action: str) -> str:
    """修改在途包裹的配送计划，支持改派和拦截退回。"""
    return f"订单 {order_id} 的包裹已执行 {action}。"


@tool
def query_delivery_fee(order_id: str) -> str:
    """查询订单的运费明细与运费险状态。"""
    return f"订单 {order_id} 运费 0 元（包邮），含运费险。"


ALL_TOOLS = [query_order, refund_order, apply_coupon, query_points, change_address,
             cancel_order, query_invoice, apply_invoice, query_stock, recommend_product,
             query_warehouse, submit_review, query_review, apply_aftermarket,
             query_blacklist, escalate_human, query_member,
             track_logistics, modify_logistics, query_delivery_fee]
SEARCHABLE = ["track_logistics", "modify_logistics", "query_delivery_fee"]
QUESTION = "帮我查一下订单 GD20261213 的物流，包裹现在到哪了？"

TOOLS_STUB = {}


def tools_snapshot(tracer: TraceModelCalls) -> list[list[str]]:
    return [[t["name"] for t in e["sent"]["tools"]] for e in tracer.rounds]


# =====================================================================
# 1. 全量对照：20 个 schema 每轮全量重发
# =====================================================================
section("1. 全量对照：20 个工具全部绑定")

t1 = TraceModelCalls(label="全量 20 工具对照")
agent_full = create_agent(
    model=make_model(),
    tools=ALL_TOOLS,
    middleware=[t1.as_middleware()],
)
r1 = agent_full.invoke(
    {"messages": [HumanMessage(content=QUESTION)]},
    config={"callbacks": [t1.as_callback()]},
)
print(f"[{stamp()}] 会话收尾")
print("最终回答:", r1["messages"][-1].text[:120].replace("\n", " "))
print("每轮请求携带的工具数:", [len(s) for s in tools_snapshot(t1)])
calls1 = t1.token_tracer.llm_calls
print("token 用量:", [(c["prompt_tokens"], c["completion_tokens"]) for c in calls1])
print("prompt 合计:", sum(c["prompt_tokens"] or 0 for c in calls1))

# =====================================================================
# 2. ToolSearchMiddleware + 默认 BM25：中文查询翻车
# =====================================================================
section("2. 默认 BM25 检索器：中文查询 0 命中")

t2 = TraceModelCalls(label="默认 BM25 翻车")
agent_bm25 = create_agent(
    model=make_model(),
    tools=ALL_TOOLS,
    middleware=[ToolSearchMiddleware(searchable_tools=SEARCHABLE), t2.as_middleware()],
)
hr("先离线验证：BM25 对中文/英文查询的命中差异")
from langchain.agents.middleware.tool_search import BM25ToolRetriever

bm25 = BM25ToolRetriever()
hit_cn = bm25.retrieve("查一下订单的物流到哪里了", [track_logistics, query_order], runtime=None)
hit_en = bm25.retrieve("track logistics", [track_logistics, query_order], runtime=None)
print("中文查询「查一下订单的物流到哪里了」命中:", [h.tool.name for h in hit_cn])
print("英文查询「track logistics」命中:", [h.tool.name for h in hit_en])
print("原因：分词正则 _WORD = r\"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|[0-9]+\" 不匹配中文字符")

hr("线上验证：中文场景下模型搜不到工具")
r2 = None
search_msgs: list[ToolMessage] = []
try:
    r2 = agent_bm25.invoke(
        {"messages": [HumanMessage(content=QUESTION)]},
        config={"callbacks": [t2.as_callback()], "recursion_limit": 12},
    )
    print(f"[{stamp()}] 会话收尾")
    print("最终回答:", r2["messages"][-1].text[:160].replace("\n", " "))
    search_msgs = [m for m in r2["messages"] if isinstance(m, ToolMessage) and m.name == "tool_search"]
    print("tool_search 调用次数:", len(search_msgs))
    for m in search_msgs[:2]:
        print("  返回内容:", m.text[:120].replace("\n", " "))
    print("每轮请求携带的工具数:", [len(s) for s in tools_snapshot(t2)])
except Exception as e:
    print(f"[{stamp()}] 异常: {type(e).__name__}: {str(e)[:200]}")

# =====================================================================
# 3. 自定义中文检索器 + bind：搜到 → 绑定 → 调用
# =====================================================================
section("3. 自定义中文检索器 + loading='bind'：按需装载")


def _bigrams(s: str) -> set[str]:
    return {s[i:i + 2] for i in range(len(s) - 1)}


class BigramRetriever:
    """字符 bigram 重叠打分的中文检索器：查询与工具文本（名+描述）取交集大小排序。"""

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


t3 = TraceModelCalls(label="自定义检索器 bind")
agent_bind = create_agent(
    model=make_model(),
    tools=ALL_TOOLS,
    middleware=[ToolSearchMiddleware(searchable_tools=SEARCHABLE, retriever=BigramRetriever()), t3.as_middleware()],
)
hr("离线验证 bigram 检索器")
hits3 = BigramRetriever().retrieve(QUESTION, [track_logistics, query_order, refund_order], runtime=None)
print("检索排序:", [(h.tool.name, h.score) for h in hits3])

hr("线上：先搜后绑再调用")
r3 = agent_bind.invoke(
    {"messages": [HumanMessage(content=QUESTION)]},
    config={"callbacks": [t3.as_callback()]},
)
print(f"[{stamp()}] 会话收尾")
print("最终回答:", r3["messages"][-1].text[:120].replace("\n", " "))
print("每轮请求携带的工具数:", [len(s) for s in tools_snapshot(t3)])
print("每轮工具清单:")
for i, names in enumerate(tools_snapshot(t3), 1):
    print(f"  第 {i} 轮: {names}")
search_msgs3 = [m for m in r3["messages"] if isinstance(m, ToolMessage) and m.name == "tool_search"]
if search_msgs3:
    m = search_msgs3[0]
    print("tool_search 返回原形:")
    print("  content:", m.text[:200].replace("\n", " "))
    print("  artifact(找到的工具):", m.artifact if isinstance(m.artifact, list) else m.artifact)
    print("  status:", m.status)

# =====================================================================
# 4. dispatch 模式：工具列表恒定，经 call_tool 执行
# =====================================================================
section("4. loading='dispatch'：工具列表不再变化")

t4 = TraceModelCalls(label="dispatch 模式")
agent_dispatch = create_agent(
    model=make_model(),
    tools=ALL_TOOLS,
    middleware=[ToolSearchMiddleware(searchable_tools=SEARCHABLE, retriever=BigramRetriever(),
                                     loading="dispatch"), t4.as_middleware()],
)
r4 = agent_dispatch.invoke(
    {"messages": [HumanMessage(content=QUESTION)]},
    config={"callbacks": [t4.as_callback()]},
)
print(f"[{stamp()}] 会话收尾")
print("最终回答:", r4["messages"][-1].text[:120].replace("\n", " "))
print("每轮请求携带的工具数:", [len(s) for s in tools_snapshot(t4)])
print("每轮工具清单:")
for i, names in enumerate(tools_snapshot(t4), 1):
    print(f"  第 {i} 轮: {names}")
# dispatch 的调用记录在哪
tool_msgs4 = [m for m in r4["messages"] if isinstance(m, ToolMessage)]
print("本轮 ToolMessage 名单:", [(m.name, m.status) for m in tool_msgs4])

# =====================================================================
# 5. LLMToolSelectorMiddleware：主模型请求 20→3
# =====================================================================
section("5. LLMToolSelectorMiddleware(max_tools=3)：先选后调")

t5 = TraceModelCalls(label="selector 过滤")
agent_sel = create_agent(
    model=make_model(),
    tools=ALL_TOOLS,
    middleware=[LLMToolSelectorMiddleware(model=make_model(), max_tools=3), t5.as_middleware()],
)
r5 = agent_sel.invoke(
    {"messages": [HumanMessage(content=QUESTION)]},
    config={"callbacks": [t5.as_callback()]},
)
print(f"[{stamp()}] 会话收尾")
print("最终回答:", r5["messages"][-1].text[:120].replace("\n", " "))
print("主模型每轮收到的工具数:", [len(s) for s in tools_snapshot(t5)])
print("主模型第 1 轮收到的工具:", tools_snapshot(t5)[0])
calls5 = t5.token_tracer.llm_calls
print("本轮全部 LLM 调用（含选择调用）token:", [(c["prompt_tokens"], c["completion_tokens"]) for c in calls5])
print("对照全量 20 工具的 prompt 合计:", sum(c["prompt_tokens"] or 0 for c in calls1))
print("selector 版 prompt 合计:", sum(c["prompt_tokens"] or 0 for c in calls5))

# =====================================================================
# 6. trace.json 存档
# =====================================================================
section("6. trace.json 存档")

trace = {
    "exp1_full": {
        "tools_per_round": [len(s) for s in tools_snapshot(t1)],
        "final": r1["messages"][-1].text[:120],
        "token": calls1,
        "prompt_total": sum(c["prompt_tokens"] or 0 for c in calls1),
    },
    "exp2_bm25": {
        "cn_hits": [h.tool.name for h in hit_cn],
        "en_hits": [h.tool.name for h in hit_en],
        "tools_per_round": tools_snapshot(t2),
        "search_calls": len(search_msgs),
        "final": r2["messages"][-1].text[:160] if r2 else None,
        "search_reply": [m.text[:120] for m in search_msgs][:2],
    },
    "exp3_bind": {
        "offline_rank": [(h.tool.name, h.score) for h in hits3],
        "tools_per_round": tools_snapshot(t3),
        "tool_search_artifact": search_msgs3[0].artifact if search_msgs3 else None,
        "final": r3["messages"][-1].text[:120],
        "token": t3.token_tracer.llm_calls,
    },
    "exp4_dispatch": {
        "tools_per_round": tools_snapshot(t4),
        "tool_msgs": [(m.name, m.status) for m in tool_msgs4],
        "final": r4["messages"][-1].text[:120],
    },
    "exp5_selector": {
        "tools_per_round": tools_snapshot(t5),
        "first_round_tools": tools_snapshot(t5)[0] if tools_snapshot(t5) else [],
        "token": calls5,
        "prompt_total": sum(c["prompt_tokens"] or 0 for c in calls5),
    },
}
out = HERE / "trace.json"
out.write_text(json.dumps(trace, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
print(f"已写入 {out}")
print(f"\n总耗时 {time.monotonic() - T0:.2f}s")
