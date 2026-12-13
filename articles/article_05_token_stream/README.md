# 第 05 篇：那个「一个字一个字冒出来」，是 token 流不是动画

正文标题：`langchain1.x实战系列-那个「一个字一个字冒出来」，是 token 流不是动画`

## 本篇回答的问题

1. **时序对比（本机 DeepSeek 实测）**：invoke 总耗时 2.06s，期间前端空白；
   stream 模式首块 0.24s 就到——感知等待从"全程"缩到"首块"；
2. **分片真相**：text 块逐 token 到达（'我来'、'帮你'、'查询'…）；
   工具调用的 arguments 也是分片的（'{"'、'order'、'_id'、'A'、'100'、'1'），
   拼完才是完整 JSON `{"order_id": "A1001"}`——11 个分片；
3. **三种 stream_mode 各管一层**：
   - `messages`：token 级，打字机正文 + tool_call_chunks 分片；
   - `updates`：节点级，model -> tools -> model 图的三步各报一次；
   - `custom`：业务级，工具内 `get_stream_writer()` 写自定义进度事件；
4. **真实的教学坑**：messages 流吐的是所有节点产生的块，
   直接拼接会混入 ToolMessage 回显和多轮输出（output.txt 第 2 部分
   "完整回答"就是证据），前端要按 metadata 的 langgraph_node 过滤；
5. **OpenAI 流式格式剖析（第 5 节，httpx 直打端点取证）**：
   - delta 键演进：chunk0 只带 `[role, content]`，role 全流只出现一次；
   - tool_calls 分片：id/name 只在首块出现、后续为 None，
     客户端按 `index` 归并——tool_call_chunks 就是这个归并的 Python 化；
   - `finish_reason='tool_calls'` 是轮次判断线；
   - reasoner 轮 delta 内容类型演进
     `[role, content, reasoning_content] -> reasoning -> content -> [content, reasoning_content]`，
     思考以独立分片流先于正文到达。

## 底层交互（trace 双通道，真实记录）

- `trace.json` 记录 8 轮交互 = 4 次运行（invoke / messages /
  updates+custom / custom）× 各 2 轮模型请求；
- token（BaseTracer 通道）：非流式轮 373 + 483；**流式轮为 null——
  DeepSeek 端点在流式下不返回 usage（`stream_usage=True` 与
  `stream_options.include_usage` 均无效），这是本篇的真实发现之一**。

## 文件

- `main.py` —— invoke 基准 → messages 逐块 + 时序 → updates 节点级 → custom 进度 → OpenAI 流式格式剖析（SSE chunk 原形）→ 方法论
- `output.txt` —— 真实运行输出
- `trace.json` —— wrap_model_call + BaseTracer 双通道存档

## 运行

```bash
PYTHONPATH=. .venv/bin/python articles/article_05_token_stream/main.py
```
