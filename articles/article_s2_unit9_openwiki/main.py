"""单元九合并篇（53–60）：OpenWiki 与代码库知识。

本机没有 openwiki CLI，只有 LangChain 仓库里生成好的 openwiki/ 产物。
本实验不假装跑了生成器，全部围绕真实产物做可复现验证：
brief、增量更新、claims 证据、节点图、wiki 有无的 agent 回答差异。
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))

from articles._shared.common import make_model, TraceModelCalls  # noqa: E402

REPO = Path("/Users/zhuxuemin/Documents/GitHub/langchain")
WIKI = REPO / "openwiki"
TRACE = TraceModelCalls(label="unit9 wiki vs no-wiki")


def hr(title: str) -> None:
    print(f"\n{'=' * 74}\n{title}\n{'=' * 74}")


# ---------------------------------------------------------------- 实验一
def exp1_brief_and_scale() -> None:
    hr("实验一：brief 决定写什么，产物告诉它写成了什么样")
    brief = (WIKI / "INSTRUCTIONS.md").read_text(encoding="utf-8").strip()
    md_pages = list(WIKI.rglob("*.md"))
    claims = list((WIKI / ".claims").rglob("*.json"))
    manifest = json.loads((WIKI / ".page-manifest.json").read_text(encoding="utf-8"))
    pages = manifest["pages"]
    dirs = Counter()
    for page in pages:
        rel = page.lstrip("/").split("/")
        dirs[rel[1] if len(rel) > 2 else "(root)"] += 1
    print(f"brief: {brief[:160]}...")
    print(f"markdown 页面: {len(md_pages)}")
    print(f"claims 文件: {len(claims)}")
    print(f"manifest 页面: {len(pages)}")
    print(f"页面分布: {dict(dirs.most_common())}")
    agents = (REPO / "AGENTS.md").read_text(encoding="utf-8")
    hit = [line for line in agents.splitlines() if "openwiki" in line.lower()]
    print(f"AGENTS.md 提及 openwiki 行: {hit[0].strip() if hit else '未找到'}")
    print("关键：brief 是生成指令，manifest/claims 是它落下的可验证产物。")


# ---------------------------------------------------------------- 实验二
def exp2_update() -> None:
    hr("实验二：改一处源码，wiki 只更新受影响的页")
    head = subprocess.run(
        ["git", "-C", str(REPO), "log", "-1", "--format=%H", "--", "openwiki"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    names = subprocess.run(
        ["git", "-C", str(REPO), "show", "--name-only", "--format=", head, "--", "openwiki"],
        capture_output=True, text=True, check=True,
    ).stdout.strip().splitlines()
    files = [n for n in names if n.startswith("openwiki/")]
    md = [n for n in files if n.endswith(".md") and ".claims" not in n]
    claims = [n for n in files if "/.claims/" in n]
    meta = [n for n in files if n.endswith(".json") and "/.claims/" not in n]
    print(f"最近一次 wiki 提交: {head[:10]}")
    print(f"变更文件: {len(files)}（md={len(md)} claims={len(claims)} meta={len(meta)}）")
    for n in md[:6]:
        print(f"  md: {n}")
    for n in claims[:4]:
        print(f"  claim: {n}")
    print("关键：更新是局部重写，claims 和页面版本一起变，不是整库重抄。")


# ---------------------------------------------------------------- 实验三
def exp3_claims() -> None:
    hr("实验三：wiki 里那句话凭什么算数 —— claims 给证据")
    data = json.loads((WIKI / ".claims" / "tools.json").read_text(encoding="utf-8"))
    claim = data["claims"][0]
    ev = claim["evidence"][0]
    print(f"claim 数: {len(data['claims'])}")
    print(f"statement: {claim['statement'][:130]}...")
    print(f"evidence: {ev['resource']}")
    m = re.search(r"repo://(.+)#L(\d+)-L(\d+)", ev["resource"])
    if not m:
        print("证据格式无法解析")
        return
    rel, start, end = m.group(1), int(m.group(2)), int(m.group(3))
    src = REPO / rel
    lines = src.read_text(encoding="utf-8").splitlines() if src.exists() else []
    print(f"源文件存在: {src.exists()}  总行数: {len(lines)}  行范围: {start}-{end}")
    sample = next((ln.strip() for ln in lines[start - 1:end] if ln.strip()), "")
    print(f"首行非空: {sample[:90] if sample else 'N/A'}")
    print(f"版本字段: pageVersion={data['pageVersion'][:20]}... version={ev['version'][:26]}...")
    print("关键：一句话挂到具体文件行号与版本哈希，才不是模型凭空总结。")


# ---------------------------------------------------------------- 实验四
def exp4_graph() -> None:
    hr("实验四：几十页 wiki 怎么看关联 —— 从 index 抽节点图")
    idx = (WIKI / "index.md").read_text(encoding="utf-8")
    links = re.findall(r"\]\(([^)]+)\)", idx)
    files = [u for u in links if u.endswith(".md")]
    dirs = [u for u in links if u.endswith("/")]
    print(f"index 链接: page={len(files)} dir={len(dirs)}")
    print("edges 示例:")
    for u in files[:6]:
        print(f"  index.md --> {u}")
    for u in dirs[:4]:
        print(f"  index.md --> {u}")
    print("关键：wiki 自带导航图，agent 不必先读几十页才知道往哪走。")


# ---------------------------------------------------------------- 实验五
def exp5_wiki_effect() -> None:
    hr("实验五：有 wiki 和没 wiki，同一问题差多少")
    question = "create_agent 最终把 agent 编译成什么？只回答一句，并说出依据页面。"
    page = (WIKI / "agent-factory.md").read_text(encoding="utf-8")[:2400]
    model = make_model(temperature=0)

    no_wiki = model.invoke(
        [HumanMessage(content=question)],
        config={"callbacks": [TRACE.as_callback()]},
    )
    with_wiki = model.invoke(
        [SystemMessage(content="以下是代码库 wiki 片段，请依据它回答：\n" + page),
         HumanMessage(content=question)],
        config={"callbacks": [TRACE.as_callback()]},
    )
    titled = model.invoke(
        [SystemMessage(content="来源页面：openwiki/agent-factory.md。请依据该页面回答，并在答案里点名页面。\n" + page),
         HumanMessage(content=question)],
        config={"callbacks": [TRACE.as_callback()]},
    )
    print(f"问题: {question}")
    print(f"无 wiki : {str(no_wiki.content)[:160]}")
    print(f"有 wiki : {str(with_wiki.content)[:160]}")
    print(f"有 wiki 是否写出页面路径: {'agent-factory' in str(with_wiki.content).lower()}")
    print(f"带页面名: {str(titled.content)[:160]}")
    print(f"带页面名是否写出路径: {'agent-factory' in str(titled.content).lower()}")
    calls = TRACE.token_tracer.llm_calls
    for i, c in enumerate(calls, 1):
        print(f"  第{i}次 token: prompt={c['prompt_tokens']} completion={c['completion_tokens']} total={c['total_tokens']}")
    print("关键：wiki 给的不是「更聪明的模型」，是可引用的上下文与明确出处。")


def main() -> None:
    hr("单元九合并篇：OpenWiki 与代码库知识（53–60）")
    exp1_brief_and_scale()
    exp2_update()
    exp3_claims()
    exp4_graph()
    exp5_wiki_effect()
    TRACE.to_json(HERE / "trace.json")
    print(f"trace 已写入: {HERE / 'trace.json'}")
    hr("全部实验完成")


if __name__ == "__main__":
    main()
