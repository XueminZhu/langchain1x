# 第 28 篇 · 「秒懂我的项目」背后，是先把代码切块建了索引

单元五开篇。把 1.x 的 loaders / splitters / metadata 三件套真实跑通，数字来自本机 `output.txt` 与 `trace.json`。

## 跑

```bash
cd /Users/zhuxuemin/langchain1x
.venv/bin/python articles/article_28_chunking/main.py
```

依赖 `langchain-text-splitters==1.2.0`（1.x 把切块拆成独立包）+ `articles/_shared/common.py`。

## 1.x 的包拆分（本篇恍然大悟点）

- core (`langchain_core`) 只留 loader 基类：`BaseBlobParser`、`Blob`、`BaseLoader`；具体文件 loader 拆到独立包。
- 切块在 `langchain-text-splitters`：`RecursiveCharacterTextSplitter.from_language(Language.PYTHON)`。
- 自己写 loader 只需继承 `BaseBlobParser` 实现 `lazy_parse`，用 `Blob.from_path` 读文件。

## 五个实验的真实证据

| 实验 | 关键输出 |
|---|---|
| 加载 | `Blob.from_path` 加载本仓库 3 个源码文件 → 25 个 Document，每个带 `source` + `start_line` |
| 切块 | chunk_size 120→800，块数 318→65（翻倍减半）；overlap 让块数略增；metadata 全程保留 |
| 黄金问题反转 | 「功能→文件」同块命中：cs=120/200 是 1/4，cs=400/800 是 2/4 —— **切得越碎越召回不到** |
| overlap 价值 | 跨边界片段「拦下危险 SQL」：overlap=0 被切散，overlap=30 作为完整块保留 |
| 问答溯源 | 带 metadata 的块喂给 `create_agent`，模型答出功能 + `article_27_refactor_resume/main.py` 第 55 行，溯源核对两项 True |

## 双通道 trace

- `wrap_model_call` 抓系统提示、最终消息、tool_calls（`common.py:111`）。
- `BaseTracer` 抓 token_usage（`common.py:40`）：prompt=181 / completion=195 / total=376。

## 源码锚点

- `langchain_core/document_loaders/base.py` — `BaseBlobParser.lazy_parse`
- `langchain_core/documents/base.py` — `Blob.from_path` / `as_string`
- `langchain_text_splitters/` — `RecursiveCharacterTextSplitter.from_language`

## 单元五路线（28–33）

切块建索引（本篇）→ 语义检索召回 top-3 → 重排 → 溯源引用 → 检索评测 → 收官代码库问答助手。
