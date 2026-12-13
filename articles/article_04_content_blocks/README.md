# 第 04 篇：content_blocks 拆解 —— 一条 assistant 消息里，同时装了思考、工具调用和正文

正文标题：`langchain1.x实战系列-一条 assistant 消息里，同时装了思考、工具调用和正文`

## 本篇回答的问题

1. **块分布**：一轮真实交互（system prompt 引导模型"边说边调"），
   逐条打印 `content` 与 `content_blocks`——第 1 条 AIMessage 的块序列
   是 `['text', 'tool_call']`，说话和调工具确实装在同一条消息里；
2. **content 的陷阱**：`content` 字段只是 text 块的字符串镜像，
   `tool_call` 不在 content 里——只读 content 会漏掉工具调用和思考，
   拿全量必须走 `content_blocks`；
3. **reasoning 块**：deepseek-reasoner 的思考内容映射为
   `{'type': 'reasoning'}` 块，排在 text 块之前（块顺序即时间顺序）；
4. **关键发现（本篇反转）**：同一个 DeepSeek 端点、同一个响应——
   通用 `ChatOpenAI` 静默丢掉 `reasoning_content`（additional_kwargs
   只剩 refusal），换 provider 专属的 `ChatDeepSeek` 才有 reasoning 块；
5. **artifact**：`ToolMessage.artifact` 是消息的独立字段，
   **不进 content_blocks、不发给大模型**——content 是给模型读的
   短摘要，artifact 是给下游程序用的原始大件。

## OpenAI 标准 message 剖析（第 4 节，真实 HTTP 层）

| 块类型 | 映射到线上字段 |
|---|---|
| text | `assistant.content` / `tool.content`（字符串） |
| tool_call | `assistant.tool_calls[]`（function.name + **arguments 是 JSON 字符串**，客户端要自己 `json.loads`） |
| reasoning | `assistant.reasoning_content`（**和 content 平级的顶层扩展字段**，OpenAI 标准格式里没有） |
| artifact | 不在 message JSON 里，LangChain 本地进程内的附加字段 |

第 4 节用 `httpx` 直打端点（绕开任何 SDK）取证：

- 请求体三种角色三种形状：user（纯 content 字符串）、assistant
  （content 与 tool_calls 平级）、tool（content + tool_call_id 回执）；
- 工具轮响应 `message keys = ['role', 'content', 'tool_calls']`；
- reasoner 响应 `message keys = ['role', 'content', 'reasoning_content']`，
  证明 reasoning_content 存在于 wire format，SDK 丢它是转换层的锅。

## 底层交互（trace 双通道，真实记录）

- `trace.json` 记录了 2 轮交互：第 1 轮 1 条消息出发、模型返回
  `['text', 'tool_call']`；第 2 轮 3 条消息回灌（AIMessage 在消息列表里
  以 `content + tool_calls` 双字段形式出现，与第 1 篇的 OpenAI 格式对照呼应）；
- token（DeepSeek 实测）：工具轮 374 + 正文轮 600 = 974，见 `trace.json`。

## 文件

- `main.py` —— 跑通全流程：真实工具轮 → reasoning 块对照 → artifact → OpenAI 标准格式剖析（请求体三角色 + 响应体原始 JSON）→ 方法论
- `output.txt` —— 上面代码的真实运行输出
- `trace.json` —— wrap_model_call（消息/工具/system_prompt）+ BaseTracer（token_usage）双通道存档

## 运行

```bash
PYTHONPATH=. .venv/bin/python articles/article_04_content_blocks/main.py
```
