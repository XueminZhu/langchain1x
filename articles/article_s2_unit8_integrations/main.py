"""单元八合并篇（46–52）：集成生态 Integrations。

把换模型、换向量库、接工具包、管密钥放到同一套接口下真跑一遍。
环境只有 DeepSeek 兼容端点，跨厂商部分用 init_chat_model 真实解析类，
不伪造其他厂商的响应；真实调用统一走 DeepSeek。
"""
from __future__ import annotations

import hashlib
import math
import os
import re
import sys
from pathlib import Path

import httpx
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain_community.vectorstores import FAISS
from langchain_core.embeddings import Embeddings
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langchain_core.vectorstores import InMemoryVectorStore
from pydantic import SecretStr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))

from articles._shared.common import make_model, TraceModelCalls  # noqa: E402

BASE_URL = "https://api.deepseek.com"
TRACE = TraceModelCalls(label="unit8 工具包与工厂模型交互")


def hr(title: str) -> None:
    print(f"\n{'=' * 74}\n{title}\n{'=' * 74}")


# ---------------------------------------------------------------- 实验一
def exp1_provider() -> None:
    hr("实验一：init_chat_model 认 provider —— 模型字符串里的前缀")
    cases = [
        ("openai:gpt-4o-mini", {"api_key": "test"}),
        ("anthropic:claude-3-5-haiku-latest", {"api_key": "test"}),
        ("google_genai:gemini-1.5-flash", {"api_key": "test"}),
        ("deepseek-chat", {
            "model_provider": "openai",
            "api_key": "test",
            "base_url": BASE_URL,
        }),
    ]
    for spec, kwargs in cases:
        model = init_chat_model(spec, **kwargs)
        print(f"  {spec:42} -> {type(model).__name__:28} {type(model).__module__}")
    print("关键：provider 写在模型前缀或 model_provider 参数里，业务代码只认 invoke。")


# ---------------------------------------------------------------- 实验二
def exp2_factory_call() -> None:
    hr("实验二：同一个 invoke，走工厂建出来的真模型")
    model = init_chat_model(
        os.environ["LANGCHAIN_MODEL"],
        model_provider="openai",
        api_key=os.environ["DEEPSEEK_API_KEY"],
        base_url=BASE_URL,
        temperature=0,
    )
    spy = TraceModelCalls(label="factory invoke")
    r = model.invoke("只回答 OK 两个字母", config={"callbacks": [spy.as_callback()]})
    calls = spy.token_tracer.llm_calls
    print(f"  工厂模型类: {type(model).__name__}")
    print(f"  模型返回: {str(r.content)[:80]}")
    if calls:
        c = calls[0]
        print(f"  token: prompt={c['prompt_tokens']} completion={c['completion_tokens']} total={c['total_tokens']}")
    print("关键：换 provider 改的是构造参数，调用侧还是同一个 invoke。")


# ---------------------------------------------------------------- 实验三
class HashEmbeddings(Embeddings):
    """本地字符 3-gram 哈希向量：DeepSeek 兼容端点无 embeddings 端点时的确定性替身。"""

    DIM = 256

    def _vec(self, text: str) -> list[float]:
        text = re.sub(r"\s+", "", text.lower())
        grams = [text[i:i + 3] for i in range(max(1, len(text) - 2))]
        v = [0.0] * self.DIM
        for g in grams:
            h = int(hashlib.md5(g.encode("utf-8")).hexdigest(), 16)
            v[h % self.DIM] += 1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


def exp3_vectorstore() -> None:
    hr("实验三：同一批向量换库 —— 检索代码不改")
    texts = [
        "订单查询服务写在 src/order.py",
        "支付回调处理写在 src/pay.py",
        "发送邮件通知写在 src/notify.py",
        "缓存键生成写在 src/cache.py",
    ]
    metadatas = [
        {"id": "order.py"}, {"id": "pay.py"},
        {"id": "notify.py"}, {"id": "cache.py"},
    ]
    emb = HashEmbeddings()
    stores = [
        ("InMemoryVectorStore", InMemoryVectorStore.from_texts(texts, embedding=emb, metadatas=metadatas)),
        ("FAISS", FAISS.from_texts(texts, embedding=emb, metadatas=metadatas)),
    ]
    query = "发送邮件通知用哪个文件"
    for name, store in stores:
        docs = store.similarity_search(query, k=2)
        print(f"  {name:20} -> {[d.metadata['id'] for d in docs]}")
    print("关键：换的是后端类，texts / embedding / similarity_search 三件事不变。")


# ---------------------------------------------------------------- 实验四
@tool
def calc(a: int, b: int) -> int:
    """两数相加。"""
    return a + b


@tool
def get_order_status(order_id: str) -> str:
    """按订单号查状态（本地假数据）。"""
    return f"订单 {order_id} 状态：已发货"


class OrderToolkit:
    """工具包的最小形态：把一组相关工具一次性交出去。"""

    def get_tools(self):
        return [calc, get_order_status]


def exp4_toolkit() -> None:
    hr("实验四：工具包展开 —— 一次交出去，模型看到的是 schema 列表")
    agent = create_agent(
        model=make_model(temperature=0),
        tools=OrderToolkit().get_tools(),
        system_prompt="你是工具助手，用工具算数或查订单，简短回答。",
        middleware=[TRACE.as_middleware()],
    )
    r = agent.invoke(
        {"messages": [HumanMessage(content="算一下 7 加 8，再查订单 123 的状态")]},
        config={"callbacks": [TRACE.as_callback()]},
    )
    print(f"  模型回答: {str(r['messages'][-1].content)[:120]}")
    if TRACE.rounds:
        sent = TRACE.rounds[-1]["sent"]
        print(f"  工具包展开: {[t['name'] for t in sent['tools']]}")
        print(f"  消息数: {sent['message_count']}")
    calls = TRACE.token_tracer.llm_calls
    if calls:
        print(f"  token: prompt={calls[0]['prompt_tokens']} completion={calls[0]['completion_tokens']}")
    print("关键：toolkit 不是新协议，它只是把一组工具展开成模型能读的 schema。")


# ---------------------------------------------------------------- 实验五
def exp5_auth() -> None:
    hr("实验五：密钥不写死 —— SecretStr + 环境变量 + Authorization 头")
    secret = SecretStr(os.environ["DEEPSEEK_API_KEY"])
    headers = {
        "Authorization": f"Bearer {secret.get_secret_value()}",
        "Content-Type": "application/json",
    }
    resp = httpx.post(
        f"{BASE_URL}/chat/completions",
        headers=headers,
        json={
            "model": os.environ["LANGCHAIN_MODEL"],
            "messages": [{"role": "user", "content": "只回答 OK"}],
            "max_tokens": 8,
        },
        timeout=60,
    )
    print(f"  SecretStr 表示: {secret!r}")
    print(f"  Authorization 头存在: {headers['Authorization'].startswith('Bearer ')}")
    print(f"  HTTP 状态: {resp.status_code}")
    if resp.status_code == 200:
        content = resp.json()["choices"][0]["message"]["content"]
        print(f"  响应内容: {str(content)[:80]}")
    print("关键：密钥从环境进 SecretStr，再在请求时拼进头；源码里没有明文。")


def main() -> None:
    hr("单元八合并篇：集成生态 Integrations（46–52）")
    exp1_provider()
    exp2_factory_call()
    exp3_vectorstore()
    exp4_toolkit()
    exp5_auth()
    TRACE.to_json(HERE / "trace.json")
    print(f"trace 已写入: {HERE / 'trace.json'}")
    hr("全部实验完成")


if __name__ == "__main__":
    main()
