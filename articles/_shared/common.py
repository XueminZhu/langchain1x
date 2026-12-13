"""
第二季实战文章公共模块
==========================
每篇文章的可运行代码都从这里拿两样东西：

1. make_model()   ——  统一的模型工厂（走已配置的 DeepSeek 通道）
2. TraceModelCalls ——  基于官方 trace 机制，把 agent 每一轮真正发给
   大模型的内容、返回、token 用量完整记录下来。

底层用两条官方拦截通道，对应第一季第 22 篇讲的 trace 体系：
  - wrap_model_call（wrapper 通道）：拿结构化的 messages / tools / system_prompt；
  - BaseTracer callback（trace 通道）：拿每次 LLM 调用的 token_usage。
两条通道都是 LangChain 自带的 trace 拦截点，不是手写打印。

有了它，文章里说的"底层和大模型交互了什么"就不是猜的，
而是代码真实跑出来、记下来的。
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from dotenv import load_dotenv

# .env 在项目根目录。find_dotenv() 在脚本/stdin 直跑时找不到调用栈，
# 所以从本文件位置逐级向上找 .env，避免 AssertionError，
# 这样无论 common.py 放在哪一层都能正确定位。
ROOT = next(
    (p for p in Path(__file__).resolve().parents if (p / ".env").exists()),
    Path(__file__).resolve().parents[0],
)
load_dotenv(ROOT / ".env")

from langchain_openai import ChatOpenAI
from langchain.agents.middleware import wrap_model_call, ModelRequest
from langchain_core.tracers import BaseTracer, Run


class TokenTracer(BaseTracer):
    """官方 callback 通道：记录每次 LLM 调用的 token 用量与模型返回文本。"""

    def __init__(self):
        super().__init__()
        self.llm_calls: list[dict] = []

    def _persist_run(self, run):
        pass

    @staticmethod
    def _token_usage(run: Run) -> dict:
        # BaseTracer 的 run.outputs 是序列化后的 dict：
        # generations[0][0]['message']['kwargs']['response_metadata']['token_usage']
        try:
            gen = run.outputs["generations"][0][0]
            msg = gen["message"]
            kwargs = msg.get("kwargs", msg)
            return kwargs.get("response_metadata", {}).get("token_usage", {}) or {}
        except (KeyError, IndexError, TypeError, AttributeError):
            return {}

    def _on_llm_end(self, run: Run):
        usage = self._token_usage(run)
        self.llm_calls.append(
            {
                "name": run.name,
                "prompt_tokens": usage.get("prompt_tokens"),
                "completion_tokens": usage.get("completion_tokens"),
                "total_tokens": usage.get("total_tokens"),
            }
        )


# DeepSeek 的 OpenAI 兼容端点。OpenAI 默认端点在本环境连不通，
# 所以统一走这里；模型名由 LANGCHAIN_MODEL 指定。
DEEPSEEK_BASE_URL = "https://api.deepseek.com"


def make_model(temperature: float = 0, max_tokens: int | None = None, **kwargs):
    """构造一个可调用的模型实例。"""
    opts = dict(
        model=os.environ["LANGCHAIN_MODEL"],
        api_key=os.environ["DEEPSEEK_API_KEY"],
        base_url=DEEPSEEK_BASE_URL,
        temperature=temperature,
        timeout=60,
    )
    if max_tokens is not None:
        opts["max_tokens"] = max_tokens
    opts.update(kwargs)
    return ChatOpenAI(**opts)


def _msg_dump(m) -> dict:
    """把一条消息转成可读的 dict，保留 tool_calls / tool_call_id。"""
    d = {
        "type": type(m).__name__,
        "content": str(getattr(m, "content", "")),
    }
    tc = getattr(m, "tool_calls", None)
    if tc:
        d["tool_calls"] = [
            {"name": t.get("name"), "args": t.get("args"), "id": t.get("id")}
            for t in tc
        ]
    if getattr(m, "tool_call_id", None):
        d["tool_call_id"] = m.tool_call_id
    return d


class TraceModelCalls:
    """
    记录 agent 与大模型每一轮的完整交互。

    用法：
        tracer = TraceModelCalls()
        agent = create_agent(model=..., tools=..., middleware=[tracer.as_middleware()])
        agent.invoke(...)
        tracer.print_report()   # 打印给人看
        tracer.to_json(path)    # 存档给文章用

    request 里能拿到：messages / tools / system_prompt /
    model_settings / response_format / tool_choice。
    handler(request) 的返回里，result[-1] 是本轮 AIMessage。
    """

    def __init__(self, label: str = "", token_tracer: TokenTracer | None = None,
                 record_full_schema: bool = False):
        self.label = label
        self.rounds: list[dict] = []
        self.token_tracer = token_tracer or TokenTracer()
        # 第02篇要看参数怎么进请求体时打开：记录完整 OpenAI function schema。
        # 默认 False，保持第01篇 trace.json 的形态不变。
        self.record_full_schema = record_full_schema

    def as_callback(self):
        """传给 agent.invoke(..., config={'callbacks': [tracer.as_callback()]})。"""
        return self.token_tracer

    def as_middleware(self):
        tracer = self

        @wrap_model_call
        def recorder(request: ModelRequest, handler):
            sent_messages = [_msg_dump(m) for m in request.messages]
            if tracer.record_full_schema:
                from langchain_core.utils.function_calling import convert_to_openai_function
                sent_tools = [convert_to_openai_function(t) for t in (request.tools or [])]
            else:
                sent_tools = [
                    {
                        "name": getattr(t, "name", None),
                        "description": getattr(t, "description", None),
                    }
                    for t in (request.tools or [])
                ]
            entry = {
                "round": len(tracer.rounds) + 1,
                "sent": {
                    "system_prompt": getattr(request, "system_prompt", None),
                    "message_count": len(sent_messages),
                    "messages": sent_messages,
                    "tools": sent_tools,
                    "tool_choice": getattr(request, "tool_choice", None),
                },
            }
            resp = handler(request)
            ai = resp.result[-1]
            entry["received"] = {
                "content": str(getattr(ai, "content", "")),
                "tool_calls": [
                    {"name": t.get("name"), "args": t.get("args"), "id": t.get("id")}
                    for t in (getattr(ai, "tool_calls", None) or [])
                ],
            }
            tracer.rounds.append(entry)
            return resp

        return recorder

    def print_report(self):
        title = self.label or "Agent 与大模型交互记录"
        print("=" * 60)
        print(title)
        print("=" * 60)
        for e in self.rounds:
            s = e["sent"]
            print(f"\n--- 第 {e['round']} 轮：发往大模型 ---")
            print(f"  system_prompt: {s['system_prompt']!r}")
            print(f"  可用工具: {[t['name'] for t in s['tools']]}")
            print(f"  消息数: {s['message_count']}")
            for i, m in enumerate(s["messages"]):
                extra = ""
                if "tool_calls" in m:
                    extra = "  -> 请求调用 " + str([t["name"] for t in m["tool_calls"]])
                if "tool_call_id" in m:
                    extra += f"  [回应 {m['tool_call_id'][:12]}...]"
                print(f"    [{i}] {m['type']}: {m['content'][:60]!r}{extra}")
            r = e["received"]
            print(f"  --- 大模型返回 ---")
            print(f"    content: {r['content'][:80]!r}")
            print(f"    tool_calls: {r['tool_calls']}")
        # 附上官方 trace 通道抓到的 token 用量
        calls = self.token_tracer.llm_calls
        if calls:
            print("\n  --- token 用量（BaseTracer 官方 trace 通道）---")
            total_prompt = total_completion = 0
            for i, c in enumerate(calls, 1):
                print(
                    f"    第 {i} 次: prompt={c['prompt_tokens']} "
                    f"completion={c['completion_tokens']} total={c['total_tokens']}"
                )
                total_prompt += c["prompt_tokens"] or 0
                total_completion += c["completion_tokens"] or 0
            print(
                f"    合计: prompt={total_prompt} completion={total_completion} "
                f"total={total_prompt + total_completion}"
            )
        print("\n" + "=" * 60)
        print(f"共 {len(self.rounds)} 轮交互")
        print("=" * 60)

    def to_json(self, path: str | Path):
        payload = {
            "rounds": self.rounds,
            "token_usage": self.token_tracer.llm_calls,
        }
        Path(path).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
