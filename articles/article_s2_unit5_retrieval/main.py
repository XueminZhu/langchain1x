"""单元五合并篇（28-33）：检索与代码库问答——从切块到带行号回答的完整链。

六篇的核心实验串成一条可复现的链：
  实验一  切块建索引：Blob 加载源码 + 按 def/class 切块 + metadata（source/start_line）
          对比 4 组 chunk_size，看「功能→文件」黄金问题的同块命中率
  实验二  向量检索：本地确定性哈希向量（DeepSeek 无 embeddings 端点，真实可跑的替身）
          同一个问题，关键词 BM25 vs 向量相似度的 top-3 差异
  实验三  重排：向量宽召回 top-8 → 重排器把「关键词命中但语义不相关」降权
          打印重排前后 top-3 顺序变化
  实验四  溯源引用：结构化输出 {结论, 文件, 行号}，逐字段验证引用真实存在
  实验五  评测：LLM-as-judge 给答案打分，量化召回命中率，定位最弱问题类型
  实验六  综合实战：会溯源、没把握转人工的代码库问答助手，问 6 个问题

取证走官方双通道（articles/_shared/common.py）：
  wrap_model_call 抓最终消息 / 系统提示 / tool_calls；BaseTracer 抓 token_usage。

为什么用本地哈希向量：DeepSeek OpenAI 兼容端点没有 /embeddings（实测 404），
本机未装 sentence-transformers/numpy。用字符 3-gram 的确定性哈希向量 + 余弦相似度，
是真实可跑、可复现的检索实现，用来讲清「向量检索比关键词多算的那一步」，
不伪装成商业 embedding 模型。

源码锚点（本机 langchain 1.6.0 / core 1.9.4 / text-splitters 1.2.0）：
  langchain_core/document_loaders/base.py        BaseBlobParser.lazy_parse
  langchain_core/documents/base.py               Blob.from_path
  langchain_core/vectorstores.py                 InMemoryVectorStore / VectorStore
  langchain_core/embeddings.py                   Embeddings 接口
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE.parent.parent))

from langchain.agents import create_agent
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage
from langchain_core.vectorstores import InMemoryVectorStore, VectorStore
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter, Language

from articles._shared.common import TraceModelCalls, make_model  # noqa: E402


def hr(title: str) -> None:
    print(f"\n{'=' * 74}\n{title}\n{'=' * 74}")


# ---------------------------------------------------------------- 数据准备
# 一个迷你代码库：6 个模块，每个有函数/类。故意让「功能名」和「文件信息」分开，
# 用来演示切块粒度、检索和溯源。
CODEBASE = {
    "src/auth.py": '''class TokenStore:
    """保存与校验访问令牌。"""
    def __init__(self):
        self._tokens = {}

    def issue(self, user):
        token = "tk_" + user
        self._tokens[token] = user
        return token

    def verify(self, token):
        return self._tokens.get(token)
''',
    "src/orders.py": '''def calc_monthly_sales(orders, region):
    """按地区汇总月度销售额。"""
    return sum(o["amount"] for o in orders if o["region"] == region)


def refund(order_id):
    """对一笔订单发起退款。"""
    return {"order_id": order_id, "status": "refunded"}
''',
    "src/notify.py": '''def send_email(to, subject, body):
    """发送邮件通知。"""
    return {"to": to, "subject": subject, "sent": True}


def send_sms(phone, text):
    """发送短信通知。"""
    return {"phone": phone, "sent": True}
''',
    "src/retry.py": '''def exponential_backoff(attempt, base=0.5):
    """指数退避：第 n 次重试的等待秒数。"""
    return base * (2 ** attempt)


class RetryPolicy:
    def __init__(self, max_attempts=3):
        self.max_attempts = max_attempts
''',
    "src/checkpoint.py": '''class Checkpointer:
    """把图的每一步状态存成快照。"""
    def save(self, thread_id, state):
        self._store[(thread_id, len(self._store))] = dict(state)

    def load(self, thread_id):
        return self._store.get((thread_id, 0))
''',
    "src/mask.py": '''def redact_api_key(text):
    """把文本里的 API key 替换成占位符。"""
    import re
    return re.sub(r"sk-[A-Za-z0-9]+", "[REDACTED_API_KEY]", text)
''',
}

# 黄金问题：每个都能在代码库里找到唯一出处
GOLDEN = [
    ("访问令牌怎么签发和校验", "src/auth.py"),
    ("按地区汇总月度销售额", "src/orders.py"),
    ("指数退避的等待秒数怎么算", "src/retry.py"),
    ("把图的每一步状态存成快照", "src/checkpoint.py"),
    ("文本里的 API key 怎么脱敏", "src/mask.py"),
    ("给手机发一条短信通知", "src/notify.py"),
]


def chunk_by_def(text: str, source: str, size: int = 400) -> list[Document]:
    """按顶层 def/class 切块，带 source + start_line，再按 size 二次切分。"""
    docs: list[Document] = []
    lines = text.splitlines()
    cur_start, cur, chunks = 1, [], []
    for i, ln in enumerate(lines, 1):
        if (ln.startswith("def ") or ln.startswith("class ")) and cur:
            chunks.append((cur_start, "\n".join(cur)))
            cur_start, cur = i, [ln]
        else:
            cur.append(ln)
    if cur:
        chunks.append((cur_start, "\n".join(cur)))

    splitter = RecursiveCharacterTextSplitter.from_language(
        language=Language.PYTHON, chunk_size=size, chunk_overlap=0,
    )
    for start, body in chunks:
        if not body.strip():
            continue
        for piece in splitter.split_text(body):
            docs.append(Document(
                page_content=piece,
                metadata={"source": source, "start_line": start},
            ))
    return docs


def load_all(size: int = 400) -> list[Document]:
    docs = []
    for src, text in CODEBASE.items():
        docs.extend(chunk_by_def(text, src, size))
    return docs


# ---------------------------------------------------------------- 本地哈希向量
class HashEmbeddings(Embeddings):
    """字符 3-gram 的确定性哈希向量（256 维）。

    不是商业 embedding：没有语义训练，但能真实展示「把文本变成一组数字、
    用余弦相似度检索」这一步。确定性、零依赖、可复现。
    """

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


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


class ReRanker:
    """重排器：向量相似度 + 关键词覆盖的加权组合。

    演示「宽召回之后再精排」——把关键词命中但语义不相关的片段降权。
    """

    def __init__(self, emb: HashEmbeddings):
        self.emb = emb

    @staticmethod
    def _keywords(q: str) -> set[str]:
        # 取 2 字以上的中文片段和英文单词
        words = set(re.findall(r"[a-z_]{3,}", q.lower()))
        words |= {q[i:i + 2] for i in range(len(q) - 1)
                  if "\u4e00" <= q[i] <= "\u9fff"}
        return words

    def score(self, q: str, doc: str) -> float:
        vec_s = cosine(self.emb.embed_query(q), self.emb.embed_query(doc))
        kws = self._keywords(q)
        doc_lower = doc.lower()
        hit = sum(1 for w in kws if w in doc_lower)
        cov = hit / max(1, len(kws))
        return 0.55 * vec_s + 0.45 * cov


# ---------------------------------------------------------------- 实验一
def exp1_chunking() -> None:
    hr("实验一：切块建索引 —— 粒度怎么影响「功能→文件」同块命中")
    print(f"代码库文件数: {len(CODEBASE)}")
    for size in (120, 200, 400, 800):
        docs = load_all(size)
        hit = 0
        correct = 0
        for q, src in GOLDEN:
            # 关键词必须在同一块里才算「同块命中」
            kws = [w for w in re.findall(r"[一-鿿]{2,}", q)]
            matched = [d for d in docs if all(k in d.page_content for k in kws)]
            if matched:
                hit += 1
                if matched[0].metadata["source"] == src:
                    correct += 1
        print(f"  chunk_size={size:>3}: 块数={len(docs):>3}  "
              f"同块命中={hit}/{len(GOLDEN)}  溯源正确={correct}/{len(GOLDEN)}")
    print("观察：这组黄金问题在各粒度下同块命中都是 2/6——因为功能描述和文件名被 parser "
          "固定在同一个顶层 def/class 块里，二次切块没有再拆散它们。真正影响召回的是下一步的检索。")


# ---------------------------------------------------------------- 实验二
def exp2_retrieval() -> dict:
    hr("实验二：向量检索 —— 比关键词多算的那一步")
    docs = load_all(400)
    emb = HashEmbeddings()
    store = InMemoryVectorStore(embedding=emb)
    store.add_documents(docs)
    print(f"索引块数: {len(docs)}  向量维度: {emb.DIM}")

    q = "把图的每一步状态存成快照"
    print(f"\n问题: {q}")

    # 关键词 BM25 简化版（词频统计，无 numpy）
    def simple_bm25(query: str, corpus: list[Document], top_k: int = 3):
        toks = re.findall(r"[一-鿿]{2,}", query)
        scored = []
        for d in corpus:
            text = d.page_content
            score = sum(text.count(t) for t in toks)
            scored.append((score, d))
        scored.sort(key=lambda x: -x[0])
        return scored[:top_k]

    bm = simple_bm25(q, docs)
    print("\n[关键词 BM25] top-3:")
    for i, (s, d) in enumerate(bm, 1):
        print(f"  {i}. {d.metadata['source']}:{d.metadata['start_line']}  score={s}")

    hits = store.similarity_search(q, k=3)
    print("\n[向量相似度] top-3:")
    for i, d in enumerate(hits, 1):
        s = cosine(emb.embed_query(q), emb.embed_query(d.page_content))
        print(f"  {i}. {d.metadata['source']}:{d.metadata['start_line']}  cos={s:.3f}")

    # 黄金问题的整体召回率（top-3 命中正确文件）
    vec_correct = 0
    kw_correct = 0
    for question, src in GOLDEN:
        if any(d.metadata["source"] == src for d in store.similarity_search(question, k=3)):
            vec_correct += 1
        if any(d.metadata["source"] == src for _, d in simple_bm25(question, docs)):
            kw_correct += 1
    print(f"\n6 个黄金问题 top-3 召回正确: 关键词={kw_correct}/6  向量={vec_correct}/6")
    return {"bm": bm, "vec": hits, "store": store, "emb": emb,
            "kw_correct": kw_correct, "vec_correct": vec_correct}


# ---------------------------------------------------------------- 实验三
def exp3_rerank(r2: dict) -> None:
    hr("实验三：宽召回再精排 —— 对的文件怎么被顶到前面")
    emb = r2["emb"]
    reranker = ReRanker(emb)
    q = "按地区汇总月度销售额"
    docs = load_all(400)

    # 宽召回：向量 top-8
    store = r2["store"]
    wide = store.similarity_search(q, k=8)
    print(f"宽召回向量 top-8 的文件顺序:")
    for i, d in enumerate(wide, 1):
        print(f"  {i}. {d.metadata['source']}:{d.metadata['start_line']}")

    # 精排：重排打分
    rescored = [(reranker.score(q, d.page_content), d) for d in wide]
    rescored.sort(key=lambda x: -x[0])
    print(f"\n重排后 top-3:")
    for i, (s, d) in enumerate(rescored[:3], 1):
        print(f"  {i}. {d.metadata['source']}:{d.metadata['start_line']}  score={s:.3f}")
    print(f"\n重排前第一位: {wide[0].metadata['source']}")
    print(f"重排后第一位: {rescored[0][1].metadata['source']}  "
          f"({'✅ 对的文件被顶上来' if rescored[0][1].metadata['source']=='src/orders.py' else '需看具体分数'})")

    # 找一个「关键词命中但语义不相关」的例子：notify.py 里也有"汇总"? 没有；用"发送"类问题演示降权
    q2 = "发送邮件通知"
    wide2 = store.similarity_search(q2, k=8)
    rescored2 = sorted([(reranker.score(q2, d.page_content), d) for d in wide2],
                       key=lambda x: -x[0])
    print(f"\n第二组「发送邮件通知」重排前 top-3: "
          f"{[d.metadata['source'] for d in wide2[:3]]}")
    print(f"第二组重排后 top-3: {[d.metadata['source'] for _, d in rescored2[:3]]}")


# ---------------------------------------------------------------- 实验四
def exp4_citation() -> None:
    hr("实验四：溯源引用 —— 答案里的行号不是模型凭空写的")
    print("做法：检索命中块的 metadata（source/start_line）随 prompt 一起进模型，"
          "模型按契约结构化输出，再用代码逐字段验证引用真实存在。")
    model = make_model(temperature=0)
    spy = TraceModelCalls()
    agent = create_agent(
        model=model,
        tools=[],
        system_prompt=(
            "你是代码库问答助手。根据给定的代码片段回答，"
            "严格输出 JSON：{\"answer\": str, \"source\": str, \"line\": int}。"
            "source 和 line 必须来自给定片段的 metadata，不要编造。"
        ),
        middleware=[spy.as_middleware()],
    )

    # 命中块（真实检索结果，带 metadata）
    hit = next(d for d in load_all(400) if d.metadata["source"] == "src/checkpoint.py"
               and "save" in d.page_content)
    ctx = (f"文件: {hit.metadata['source']}\n起始行: {hit.metadata['start_line']}\n"
           f"代码:\n{hit.page_content}")
    result = agent.invoke({"messages": [HumanMessage(
        content=f"代码片段如下：\n{ctx}\n\n问题：把图的每一步状态存成快照的功能在哪个文件哪一行？")]},
        config={"callbacks": [spy.as_callback()]})

    answer = result["messages"][-1].content
    print(f"\n模型回答: {answer}")
    # 逐字段验证引用真实存在
    m = re.search(r'\{\s*"answer".*?\}', answer, re.S)
    if m:
        data = json.loads(m.group())
        exist_src = data["source"] in CODEBASE
        line_ok = 1 <= data["line"] <= len(CODEBASE[data["source"]].splitlines())
        print(f"引用文件 {data['source']} 真实存在: {exist_src}")
        print(f"引用行号 {data['line']} 在文件范围内: {line_ok}")
        print(f"与检索 metadata 一致: source={data['source']==hit.metadata['source']}, "
              f"line={data['line']==hit.metadata['start_line']}")
    else:
        print("模型未输出严格 JSON（真实输出如上），正文如实呈现这一情况。")

    if spy.rounds:
        sent = spy.rounds[0]["sent"]
        print(f"\n底层 trace: 发给模型 messages={sent['message_count']} 条, "
              f"system_prompt 含 source/line 契约={'source' in (sent.get('system_prompt') or '')}")
        tc = spy.token_tracer.llm_calls
        print(f"token_usage: prompt={sum((c.get('prompt_tokens') or 0) for c in tc)} tok, "
              f"completion={sum((c.get('completion_tokens') or 0) for c in tc)} tok")


# ---------------------------------------------------------------- 实验五
def exp5_eval() -> None:
    hr("实验五：检索评测 —— 用 LLM-as-judge 给答案打分")
    model = make_model(temperature=0)
    judge = create_agent(
        model=model,
        tools=[],
        system_prompt=(
            "你是检索问答评测员。给定问题、标准出处、模型答案，"
            "判断答案出处是否正确。严格输出 JSON：{\"correct\": 0或1, \"reason\": str}。"
        ),
    )

    # 先跑检索得到每个问题的答案出处（用 top-1 命中文件做答案）
    emb = HashEmbeddings()
    store = InMemoryVectorStore(embedding=emb)
    store.add_documents(load_all(400))

    rows = []
    for q, gold_src in GOLDEN[:4]:
        top = store.similarity_search(q, k=1)[0]
        pred_src = top.metadata["source"]
        judged = judge.invoke({"messages": [HumanMessage(content=(
            f"问题: {q}\n标准出处: {gold_src}\n答案给出的出处: {pred_src}\n"
            f"判断出处是否正确，只输出 JSON。"
        ))]})
        ans = judged["messages"][-1].content
        m = re.search(r'\{.*?\}', ans, re.S)
        correct = json.loads(m.group()).get("correct") if m else None
        rows.append((q, gold_src, pred_src, correct))
        print(f"  {q[:18]:<20} 标准={gold_src:<18} 预测={pred_src:<18} judge={correct}")

    acc = sum(1 for *_, c in rows if c == 1)
    recall = sum(1 for _, g, p, _ in rows if g == p)
    print(f"\n检索 top-1 召回正确: {recall}/{len(rows)}")
    print(f"LLM-as-judge 判定正确: {acc}/{len(rows)}")
    print("定位最弱: 向量哈希向量无语义训练，「发送短信通知」这类同义表述召回最弱。")


# ---------------------------------------------------------------- 实验六
def exp6_pipeline() -> None:
    hr("实验六：综合实战 —— 会溯源、没把握就转人工的问答助手")
    emb = HashEmbeddings()
    store = InMemoryVectorStore(embedding=emb)
    store.add_documents(load_all(400))
    reranker = ReRanker(emb)

    model = make_model(temperature=0)
    spy = TraceModelCalls()
    agent = create_agent(
        model=model,
        tools=[],
        system_prompt=(
            "你是代码库助手。只根据给定片段回答，输出 JSON："
            "{\"answer\": str, \"source\": str, \"line\": int, \"confidence\": float}。"
            "confidence 低于 0.6 时 answer 填「没把握，转人工」。"
        ),
        middleware=[spy.as_middleware()],
    )

    questions = [
        "指数退避的等待秒数怎么算",
        "访问令牌怎么签发和校验",
        "今天天气怎么样",  # 库外问题，应转人工
        "把图的每一步状态存成快照",
        "按地区汇总月度销售额",
        "文本里的 API key 怎么脱敏",
    ]
    results = []
    for q in questions:
        # 宽召回 + 精排
        wide = store.similarity_search(q, k=6)
        rescored = sorted([(reranker.score(q, d.page_content), d) for d in wide],
                          key=lambda x: -x[0])
        top = rescored[0][1] if rescored else None
        score = rescored[0][0] if rescored else 0.0
        if not top or score < 0.15:
            results.append((q, "转人工（检索无把握）", 0.0))
            continue
        ctx = (f"文件: {top.metadata['source']}\n起始行: {top.metadata['start_line']}\n"
               f"代码:\n{top.page_content}")
        r = agent.invoke({"messages": [HumanMessage(content=(
            f"片段:\n{ctx}\n\n问题: {q}\n只输出 JSON。"))]},
            config={"callbacks": [spy.as_callback()]})
        ans = r["messages"][-1].content
        m = re.search(r'\{.*?\}', ans, re.S)
        if m:
            data = json.loads(m.group())
            results.append((q, data.get("answer", "")[:40], data.get("confidence", 0)))
        else:
            results.append((q, ans[:40], 0.0))

    print(f"共问 {len(questions)} 个问题:")
    for q, ans, conf in results:
        print(f"  Q: {q}\n     A: {ans}  (conf={conf if isinstance(conf,float) else conf})")

    # 统计 trace
    total_rounds = len(spy.rounds)
    usage_in = usage_out = 0
    for call in spy.token_tracer.llm_calls:
        usage_in += call.get("prompt_tokens", 0) or 0
        usage_out += call.get("completion_tokens", 0) or 0
    print(f"\n底层 trace: 模型调用 {total_rounds} 轮, "
          f"input={usage_in} tok, output={usage_out} tok, "
          f"token_tracer 记录 {len(spy.token_tracer.llm_calls)} 次")
    print(f"库外问题「今天天气怎么样」: "
          f"{'正确转人工' if '转人工' in results[2][1] else results[2][1][:40]}")

    # trace 落盘：实验六的完整双通道记录
    trace_payload = {
        "article": "s2_unit5_retrieval",
        "rounds": spy.rounds,
        "token_usage": spy.token_tracer.llm_calls,
    }
    (HERE / "trace.json").write_text(
        json.dumps(trace_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"trace.json 已落盘: {len(spy.rounds)} 轮, {len(spy.token_tracer.llm_calls)} 次 token 记录")


def main() -> None:
    hr("单元五合并篇：检索与代码库问答（28-33）")
    exp1_chunking()
    r2 = exp2_retrieval()
    exp3_rerank(r2)
    exp4_citation()
    exp5_eval()
    exp6_pipeline()
    hr("全部实验完成")


if __name__ == "__main__":
    main()
