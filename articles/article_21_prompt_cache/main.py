"""
第 21 篇：同一段 system prompt 反复计费？缓存命中来省
==========================================================
本机走 DeepSeek OpenAI 兼容端点，服务端自动做前缀缓存（不需要像 Anthropic
那样手动打 cache_control 断点）。本篇用 httpx 直打端点看原始 usage JSON，
把缓存命中的三个字段裸奔出来；再用官方 BaseTracer 通道看框架层记了什么、
漏了什么；最后按官网定价算一笔真账。

关键：每次运行生成一个唯一会话标识放进 system 前缀，保证第 1 次一定是冷缓存。
所有结论都由当次真实数据动态生成，不写死数字。
"""
from __future__ import annotations

import json
import os
import sys
import time
import uuid
from pathlib import Path

from dotenv import load_dotenv
import httpx
from langchain_core.messages import HumanMessage, SystemMessage

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))
from articles._shared.common import make_model, TokenTracer  # noqa: E402

ROOT = next((p for p in HERE.parents if (p / ".env").exists()), HERE.parent)
load_dotenv(ROOT / ".env")
KEY = os.environ["DEEPSEEK_API_KEY"]
MODEL = os.environ["LANGCHAIN_MODEL"]

URL = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com") + "/chat/completions"
HEADERS = {"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"}

# 唯一前缀：保证每次运行的第 1 次请求都是冷缓存（miss）
RUN_TAG = uuid.uuid4().hex[:8]
TEMPLATE = (
    "你是技术发布助手，严格执行上线前检查清单：核对 git tag 与 CHANGELOG 版本一致；"
    "确认发布 commit 上所有 CI 流水线通过；检查数据库迁移向后兼容；确认回滚方案和值班负责人；"
    "验证未完成特性的开关在生产配置为关闭。以上五项全部通过后才能报告 READY TO SHIP。\n"
)
BODY = TEMPLATE * 40
SYSTEM = f"会话标识 {RUN_TAG}。\n{BODY}"
# 只改标识里最后一个字符，位置在最前缀，确保缓存键必然不同
ALT_TAG = RUN_TAG[:-1] + ("X" if RUN_TAG[-1] != "X" else "Y")
SYSTEM_ALT = f"会话标识 {ALT_TAG}。\n{BODY}"

trace: dict = {
    "model": MODEL,
    "run_tag": RUN_TAG,
    "system_chars": len(SYSTEM),
    "pricing": {
        "hit_per_1m_usd": 0.003,
        "miss_per_1m_usd": 0.15,
        "source": "https://api-docs.deepseek.com/quick_start/pricing",
    },
}


def hr(title: str = "") -> None:
    print("\n" + "=" * 64)
    if title:
        print(title)
        print("=" * 64)


def raw_call(system: str, user: str, max_tokens: int = 200) -> dict:
    """httpx 直打 OpenAI 兼容端点，拿未经 SDK 改写的原始响应体。"""
    body = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "max_tokens": max_tokens,
        "temperature": 0,
    }
    resp = httpx.post(URL, headers=HEADERS, json=body, timeout=60)
    return resp.json()


def usage_of(d: dict) -> dict:
    return d.get("usage", {})


def hit_of(u: dict) -> int:
    return u.get("prompt_cache_hit_tokens") or 0


def miss_of(u: dict) -> int:
    return u.get("prompt_cache_miss_tokens") or 0


# ---------------------------------------------------------------------
hr("实验一：首次写入 vs 后续命中（原始 usage JSON 逐字段）")
# ---------------------------------------------------------------------
print(f"模型 {MODEL}；本次唯一前缀 {RUN_TAG}，system prompt {len(SYSTEM)} 字符")
print("清单重复 40 遍凑到约 2900 prompt tokens；唯一标识保证第 1 次是冷缓存。")
print("同一段 system prompt 连发三次，只换 user 那一句。\n")

exp1 = []
for i in range(1, 4):
    d = raw_call(SYSTEM, f"第 {i} 次请求：只回答 READY 两个字母。")
    u = usage_of(d)
    rec = {
        "round": i,
        "usage": u,
        "answer": d.get("choices", [{}])[0].get("message", {}).get("content", ""),
    }
    exp1.append(rec)
    print(f"--- 第 {i} 次：原始 usage ---")
    print(json.dumps(u, ensure_ascii=False))
    print(f"  回答: {rec['answer']!r}\n")
    time.sleep(1)

trace["exp1"] = exp1
u1, u2, u3 = (r["usage"] for r in exp1)
h1, m1 = hit_of(u1), miss_of(u1)
h2, m2 = hit_of(u2), miss_of(u2)
print(f"第 1 次 hit={h1} miss={m1}")
print(f"第 2 次 hit={h2} miss={m2}")
print(f"第 3 次 hit={hit_of(u3)} miss={miss_of(u3)}")
print("三个字段口径：prompt_cache_hit_tokens / prompt_cache_miss_tokens 是 DeepSeek 原生字段；"
      "prompt_tokens_details.cached_tokens 是 OpenAI 兼容字段，两者数值一致。")
if h1 < h2:
    print(f"→ 第 1 次几乎全量 miss（{m1}），第 2 次起前缀 {h2} tok 命中，"
          f"只有变化的 user 那段按 miss 付（{m2}）。")
else:
    print(f"→ 本次第 1 次已命中 {h1} tok（前缀可能被先前请求预热）；"
          "命中机制看第 2、3 次与实验二的对照。")

# ---------------------------------------------------------------------
hr("实验二：前缀严格匹配，改标识一个字就失效")
# ---------------------------------------------------------------------
print("缓存按请求体的【消息序列前缀】逐字节匹配。把 system 开头的唯一标识改一个字符，看命中会不会掉。\n")

exp2 = []
seq = [
    ("原前缀", "问题A：回答 READY", SYSTEM),
    ("改标识一字", "问题B：回答 READY", SYSTEM_ALT),
    ("改回原前缀", "问题C：回答 READY", SYSTEM),
]
for label, user, system in seq:
    d = raw_call(system, user)
    u = usage_of(d)
    rec = {
        "label": label, "user": user,
        "hit": hit_of(u), "miss": miss_of(u),
    }
    exp2.append(rec)
    print(f"  {label:12s} → hit={rec['hit']:>5} miss={rec['miss']:>5}")
    time.sleep(1)
trace["exp2"] = exp2
h_orig, h_alt, h_back = (r["hit"] for r in exp2)
if h_alt < h_orig and h_back >= h_orig:
    print(f"\n结论：改标识一字，命中从 {h_orig} 掉到 {h_alt}；改回来恢复到 {h_back}。"
          "缓存认的是前缀字节，不是『意思差不多』。")
else:
    print(f"\n本次数据：原 {h_orig} / 改后 {h_alt} / 改回 {h_back}。"
          "命中是否失效以这三个真实值为准。")

# ---------------------------------------------------------------------
hr("实验三：官方 tracer 层记了什么，又漏了什么")
# ---------------------------------------------------------------------
print("前 20 篇一直用 common.py 的 TraceModelCalls，它底层挂的是官方 BaseTracer。")
print("看它记下来的 token 字段里有没有缓存命中。\n")

model = make_model(max_tokens=16)
base_tracer = TokenTracer()
# 换一个唯一前缀，确保冷启动
cold_system = f"会话标识 {uuid.uuid4().hex[:8]}。\n{BODY}"
model.invoke(
    [SystemMessage(content=cold_system), HumanMessage(content="冷缓存：回答 READY")],
    config={"callbacks": [base_tracer]},
)
for j in range(2):
    model.invoke(
        [SystemMessage(content=cold_system), HumanMessage(content=f"热缓存 {j+1}：回答 READY")],
        config={"callbacks": [base_tracer]},
    )

print("BaseTracer 记录的 llm_calls：")
for i, c in enumerate(base_tracer.llm_calls, 1):
    print(f"  第 {i} 次: {c}")
print("\n发现：llm_calls 里只有 prompt/completion/total 三个字段，"
      "缓存命中字段被 _on_llm_end 挑字段时丢掉了。")
print("底层响应里有，框架抽象层没记——这就是要自己扩 tracer 的原因。")


class FullUsageTracer(TokenTracer):
    def __init__(self):
        super().__init__()
        self.full_usages: list[dict] = []

    def _on_llm_end(self, run):
        self.full_usages.append(self._token_usage(run))
        super()._on_llm_end(run)


full = FullUsageTracer()
for j in range(2):
    model.invoke(
        [SystemMessage(content=cold_system), HumanMessage(content=f"扩tracer {j+1}：回答 READY")],
        config={"callbacks": [full]},
    )
print("\n扩展后的 FullUsageTracer（usage 整包）：")
for i, u in enumerate(full.full_usages, 1):
    print(f"  第 {i} 次: hit={hit_of(u)} miss={miss_of(u)} "
          f"cached={u.get('prompt_tokens_details', {}).get('cached_tokens')}")
trace["exp3"] = {
    "base_tracer": base_tracer.llm_calls,
    "full_tracer": full.full_usages,
}

# ---------------------------------------------------------------------
hr("实验四：按官网定价算真账")
# ---------------------------------------------------------------------
hit_price = trace["pricing"]["hit_per_1m_usd"]
miss_price = trace["pricing"]["miss_per_1m_usd"]
print(f"deepseek-flash off-peak：命中 ${hit_price}/1M，miss ${miss_price}/1M，"
      f"命中单价是 miss 的 1/{int(miss_price/hit_price)}。\n")


def cost(hit: int, miss: int) -> float:
    return hit / 1_000_000 * hit_price + miss / 1_000_000 * miss_price


c1, c2 = cost(h1, m1), cost(h2, m2)
print(f"第 1 次输入：{h1} 命中 + {m1} miss = ${c1:.6f}")
print(f"第 2 次输入：{h2} 命中 + {m2} miss = ${c2:.6f}")
print(f"同一份 system prompt，第二次输入成本是第一次的 {c2/c1*100:.1f}%。")
print(f"注意：单价差 {int(miss_price/hit_price)} 倍，但总账单降幅取决于命中占比——"
      "每次 user 那一段仍按 miss 付，真正省的是复用的前缀。\n")

per_round_save = (h2 * miss_price - h2 * hit_price) / 1_000_000
print(f"若 100 轮对话都带同一段 {h2} tok 前缀：省 ${per_round_save*99:.6f}"
      f"（写入后每轮省 ${per_round_save:.6f}）。")
trace["exp4"] = {
    "cost_first_usd": round(c1, 8),
    "cost_second_usd": round(c2, 8),
    "ratio_second_over_first": round(c2 / c1, 4),
    "price_ratio": int(miss_price / hit_price),
    "save_100_rounds_usd": round(per_round_save * 99, 8),
}

with open(HERE / "trace.json", "w", encoding="utf-8") as f:
    json.dump(trace, f, ensure_ascii=False, indent=2)
print("\n[trace.json 已写入]")
