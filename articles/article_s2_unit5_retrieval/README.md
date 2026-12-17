# 单元五合并篇（28–33）：检索与代码库问答

本目录是第二季单元五 6 篇（切块/检索/重排/溯源/评测/综合实战）合并文章的可运行代码与真实产物。

## 运行
```
cd /Users/zhuxuemin/langchain1x
uv run python -m articles.article_s2_unit5_retrieval.main
```

## 六组实验
1. 切块建索引：Blob 加载源码 + 按 def/class 切块带 source/start_line，4 组 chunk_size 对比
2. 向量检索：本地确定性哈希向量（DeepSeek 无 embeddings 端点）+ InMemoryVectorStore，关键词 4/6 vs 向量 5/6
3. 重排：向量宽召回 + 关键词覆盖加权，把对的文件顶到第一
4. 溯源引用：结构化输出 {answer, source, line}，逐字段验证引用真实存在
5. 检索评测：LLM-as-judge 给答案打分，召回 3/4
6. 综合实战：会溯源、没把握转人工的代码库问答助手，6 问 5 轮

## 环境说明
DeepSeek 兼容端点没有 /embeddings（实测 404），本机无 sentence-transformers。
用字符 3-gram 的确定性哈希向量（256 维）真实代替，零依赖、可复现，
完整展示「文本→向量→余弦相似度」这一步，不伪装成商业 embedding 模型。
InMemoryVectorStore 内部用 numpy，已在 .venv 安装。

## 产物
- `output.txt`：六组实验的真实输出，所有数字来自这里
- `trace.json`：实验六的完整双通道 trace（wrap_model_call + BaseTracer）
