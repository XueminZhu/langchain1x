"""第 28 篇（单元五开篇）：「秒懂我的项目」背后，是先把代码切块建了索引。

1.x 把 loader 和 splitter 拆成独立包：core 只留 Blob/BaseBlobLoader 基类，
切块在 langchain-text-splitters。这一篇把三件套真实跑通：
  实验一  Blob.from_path 加载本仓库三个源码文件 + 自定义 BaseBlobParser
          把源码按顶层 def/class 切成 Document，每个带 source + start_line metadata；
  实验二  4 组 chunk_size / chunk_overlap 切块，打印块数、长度、metadata 继承；
  实验三  黄金问题「功能→文件」：所有关键词必须落在同一块才算命中，
          看命中率/溯源正确率怎么随 chunk_size 变（切太碎反而召回不到）；
  实验四  overlap 的价值：一句跨切分边界的话，overlap=0 丢片段、overlap>0 保住；
  实验五  把一个带 metadata 的块喂给 create_agent 做代码库问答（双通道 trace），
          模型回答功能 + 出处文件行号，验证溯源链。

取证走官方双通道（articles/_shared/common.py）：
  wrap_model_call 抓最终消息 / 系统提示 / tool_calls；BaseTracer 抓 token_usage。

源码锚点（本机 langchain 1.6.0 / core 1.9.4 / text-splitters 1.2.0）：
  langchain_core/document_loaders/base.py        BaseBlobParser.lazy_parse
  langchain_core/documents/base.py               Blob.from_path / as_string
  langchain_text_splitters/                      RecursiveCharacterTextSplitter.from_language
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Iterator

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent  # articles/
sys.path.insert(0, str(HERE.parent.parent))

from langchain.agents import create_agent
from langchain_core.document_loaders import Blob, BaseBlobParser
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage
from langchain_text_splitters import RecursiveCharacterTextSplitter, Language

from articles._shared.common import TraceModelCalls, make_model  # noqa: E402


def hr(title: str) -> None:
    print(f"\n{'=' * 72}\n{title}\n{'=' * 72}")


class PyLineParser(BaseBlobParser):
    """把 Python 源码按顶层 def/class 切成 Document，带 source + 起始行号。

    1.x 里具体文件的 loader 被拆到独立包，core 只留基类。
    自己实现一个 parser 只需继承 BaseBlobParser 并写 lazy_parse。
    """

    def lazy_parse(self, blob: Blob) -> Iterator[Document]:
        text = blob.as_string()
        src = str(Path(blob.path).relative_to(ROOT))
        lines = text.splitlines()
        cur_start, cur, chunks = 1, [], []
        for i, ln in enumerate(lines, 1):
            if (ln.startswith("def ") or ln.startswith("class ") or
                    ln.startswith("async def ")) and cur:
                chunks.append((cur_start, "\n".join(cur)))
                cur_start, cur = i, [ln]
            else:
                cur.append(ln)
        if cur:
            chunks.append((cur_start, "\n".join(cur)))
        for start, body in chunks:
            if body.strip():
                yield Document(page_content=body,
                               metadata={"source": src, "start_line": start})


FILES = [
    ROOT / "article_27_refactor_resume" / "main.py",
    ROOT / "article_26_subgraph" / "main.py",
    ROOT / "article_25_hitl_decisions" / "main.py",
]


def load_docs() -> list[Document]:
    docs = []
    for f in FILES:
        docs.extend(list(PyLineParser().lazy_parse(Blob.from_path(f))))
    return docs


def make_splitter(cs: int, co: int) -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter.from_language(
        language=Language.PYTHON, chunk_size=cs, chunk_overlap=co)


# 黄金问题：功能关键词组合 -> 期望命中的源文件
GOLD = [
    ("classify_migration", "迁移策略", "article_27_refactor_resume/main.py"),
    ("delete_gate", "删除确认", "article_27_refactor_resume/main.py"),
    ("route_fn", "条件边", "article_26_subgraph/main.py"),
    ("HumanInTheLoopMiddleware", "审批", "article_25_hitl_decisions/main.py"),
]


# =====================================================================
# 实验一：Blob loader + 自定义 parser
# =====================================================================
hr("实验一：Blob.from_path 加载源码，自定义 parser 打 metadata")
docs = load_docs()
print("加载文件 :", [str(f.relative_to(ROOT)) for f in FILES])
print("Document 数 :", len(docs))
print("source 分布 :", sorted({d.metadata["source"] for d in docs}))
print("首块 metadata :", docs[0].metadata)
print("首块首行 :", docs[0].page_content.splitlines()[0][:60])

# =====================================================================
# 实验二：不同切块参数
# =====================================================================
hr("实验二：chunk_size / overlap 怎么改切块结果")
chunk_table = []
for cs, co in [(120, 0), (200, 0), (200, 60), (400, 0), (400, 80), (800, 0)]:
    chunks = make_splitter(cs, co).split_documents(docs)
    lens = [len(c.page_content) for c in chunks]
    meta_ok = all("source" in c.metadata and "start_line" in c.metadata for c in chunks)
    row = (cs, co, len(chunks), sum(lens) // len(lens), max(lens), meta_ok)
    chunk_table.append(row)
    print(f"  cs={cs:4d} co={co:3d}: 块数={len(chunks):3d} "
          f"平均长度={sum(lens)//len(lens):3d} 最长={max(lens):3d} metadata保留={meta_ok}")
print("结论：chunk_size 翻倍，块数大约减半；overlap 让块数略增；metadata 全程继承不丢")

# =====================================================================
# 实验三：黄金问题命中率
# =====================================================================
hr("实验三：功能→文件，切太碎反而召回不到")
hit_table = []
for cs, co in [(120, 0), (200, 0), (200, 60), (400, 0), (400, 80), (800, 0)]:
    chunks = make_splitter(cs, co).split_documents(docs)
    same = correct = 0
    for k1, k2, want in GOLD:
        # 同块命中：某块同时含两个关键词（真实检索是拿一个块去答）
        if any((k1 in c.page_content and k2 in c.page_content) for c in chunks):
            same += 1
        # 溯源正确：命中块的 source 还对得上期望文件
        if any((k1 in c.page_content and k2 in c.page_content and
                c.metadata["source"] == want) for c in chunks):
            correct += 1
    hit_table.append((cs, co, same, correct, len(chunks)))
    print(f"  cs={cs:4d} co={co:3d}: 块数={len(chunks):3d} "
          f"同块命中={same}/4 溯源正确={correct}/4")
print("反转：块切得越碎，功能名和文件信息越容易被切散，同块召回反而更差")

# =====================================================================
# 实验四：overlap 的价值
# =====================================================================
hr("实验四：跨切分边界的那句话，overlap 把它保住")
sentence = "HumanInTheLoopMiddleware 拦下危险 SQL，在工具执行前插入一道闸，approve 才放行"
for co in (0, 30):
    sp = RecursiveCharacterTextSplitter(
        separators=["，", " ", ""], chunk_size=32, chunk_overlap=co)
    parts = sp.split_text(sentence)
    bridge = "拦下危险 SQL"
    kept = any(bridge in p for p in parts)
    print(f"  overlap={co:3d}: 块数={len(parts)} 「{bridge}」作为完整片段保留={kept}")
    for part in parts[:3]:
        print("      ", repr(part))
print("结论：overlap=0 时跨边界的片段被切散；给一点 overlap，边界处的语义能保住")

# =====================================================================
# 实验五：带 metadata 的块喂给 agent 做问答（双通道 trace）
# =====================================================================
hr("实验五：切块 + metadata 让模型答出功能与出处")
chunks = make_splitter(400, 80).split_documents(docs)
cand = [c for c in chunks
        if "classify_migration" in c.page_content and "迁移策略" in c.page_content]
print("候选块数 :", len(cand))
ctx = cand[0]
print("喂给模型的元数据 :", ctx.metadata)

tracer = TraceModelCalls(label="chunking·官方双通道")
agent = create_agent(
    model=make_model(),
    system_prompt="你是代码库问答助手。根据给出的代码片段回答功能与出处，只说中文，简短。",
    tools=[],
    middleware=[tracer.as_middleware()],
)
question = (
    "下面的代码块实现了什么功能？来自哪个文件哪一行？\n"
    f"来源：{ctx.metadata['source']} 第 {ctx.metadata['start_line']} 行\n"
    f"代码：\n{ctx.page_content[:700]}"
)
res = agent.invoke(
    {"messages": [HumanMessage(content=question)]},
    config={"callbacks": [tracer.as_callback()]},
)
answer = str(res["messages"][-1].content)
print("模型回答 :", answer[:300])
print("溯源核对 : 回答里出现正确文件名 =", ctx.metadata["source"] in answer,
      "| 出现正确行号 =", str(ctx.metadata["start_line"]) in answer)

# =====================================================================
# trace 落盘
# =====================================================================
payload = {
    "article": 28,
    "label": tracer.label,
    "trace_rounds": tracer.rounds,
    "token_usage": tracer.token_tracer.llm_calls,
    "evidence": {
        "docs": len(docs),
        "sources": sorted({d.metadata["source"] for d in docs}),
        "chunk_table": chunk_table,
        "hit_table": hit_table,
        "qa": {"source": ctx.metadata["source"], "start_line": ctx.metadata["start_line"],
               "answer": answer, "source_in_answer": ctx.metadata["source"] in answer,
               "line_in_answer": str(ctx.metadata["start_line"]) in answer},
    },
}
(HERE / "trace.json").write_text(
    json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
)
tracer.print_report()
print("\n[OK] trace.json 已写入")
