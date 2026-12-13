# 第 13 篇：工具按需发现——ToolSearchMiddleware 与 LLMToolSelectorMiddleware

`langchain1.x实战系列` 单元二 Middleware 精华（07–14）第 7 篇。

## 运行

```bash
cd langchain1x
uv run python -m articles.article_13_tool_discovery.main
```

## 实验清单

| 实验 | 内容 | 关键结论 |
|---|---|---|
| 1 | 全量对照：20 个工具全绑定跑"查物流" | 每轮请求都背 20 个 schema（20→20），prompt 合计 2733 tokens |
| 2 | ToolSearchMiddleware + 默认 BM25，中文查询 | **0 命中**："No matching tools. Try other words."，模型直接承认"没有轨迹查询能力"。根因：分词正则 `_WORD` 只认英文和数字，中文 description 在索引里等于不存在；模型第二次换词还搜出个运费工具被误导 |
| 3 | 自定义 bigram 中文检索器 + `loading="bind"` | 工具数 18（17+tool_search）→ 21（bind 后 +3），tool_search 的 ToolMessage 带 content 清单 + artifact 工具名列表；找到的工具装载后不卸载 |
| 4 | `loading="dispatch"` | 工具列表恒定 19（17+tool_search+call_tool）不变化；模型经 call_tool 执行，ToolMessage 以工具自己的名字（track_logistics）记录，审批/限流/trace 视为直接调用 |
| 5 | LLMToolSelectorMiddleware(max_tools=3) | 主模型请求 20→2（selector 选了 query_order+track_logistics）；但选择调用是 wrap_model_call 内独立 LLM 调用，**每轮都选一次**：4 次 LLM 调用中 2 次是 selector；prompt 合计 2280 vs 全量 2733 |

## 真实发现

- **BM25 默认检索器不支持中文**（tool_search.py:79 `_WORD` 正则无中文字符类），中文工具描述进索引即丢失；解法=自定义 `ToolRetriever`（本篇用字符 bigram 重叠）或工具名/描述带英文关键词。
- selector 的选择调用每轮重复发生，工具少时总成本可能反超全量绑定（本例 2280 vs 2733 只省 17%），收益来自防选错与海量工具场景。
- bind 找回的是整个 top-k（本例 3 个全命中全装载），检索器阈值与 k 决定装载精度。

## 文件

- `main.py`：五个实验，真模型走 DeepSeek
- `output.txt`：真实运行输出
- `trace.json`：五组实验的交互与 token 记录
