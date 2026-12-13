# 第 06 篇：单元一综合实战 —— 能查订单、按契约吐结果、边生成边推送的订单助手

正文标题：`langchain1.x实战系列-能查订单、按契约吐结果、边生成边推送的订单助手`

## 本篇把什么装在了一起

| 组件 | 来自 | 作用 |
|---|---|---|
| `get_order_status` 工具 | 01/02 篇 | 注册、绑定、被模型认出来 |
| `OrderReply` + `ToolStrategy` | 03 篇 | 落库字段由契约锁住 |
| `content_blocks` 块结构 | 04 篇 | 流里到达的就是 text/tool_call/reasoning 块 |
| 三个 `stream_mode` | 05 篇 | token / 节点 / 业务进度分层订阅 |

## 完整会话（本机 DeepSeek 实测，总耗时 1.83s）

一次 `agent.stream` 订阅四个流（messages / updates / custom / values）：

- **打字机正文**：text 块逐个到达，拼接即正文；契约轮的
  "Returning structured response" 回执也流出来了，不识别会混进正文
  （实战才会暴露的坑，本篇显式滤掉并单列展示）；
- **执行轨迹**：`model -> tools -> model` 节点序列；
- **进度条**：工具内 `get_stream_writer()` 推的两条 custom 事件；
- **契约落库**：values 末态拿 `structured_response`（OrderReply 实例），
  `status='已发货'`、`need_human=False`，下游 if 分支直接写；
  契约轮 OrderReply 的参数照样分片流式到达（status='已发货'、
  need_human=false 逐片），拼完就是完整 JSON。

## 真实发现（诚实保留）

- **流式会话中 DeepSeek 端点不返回 token usage**：`stream_usage=True`、
  `extra_body={'stream_options': {'include_usage': True}}` 均无效，
  `trace.json` 里流式轮次的 token 为 null。非流式 invoke 时正常返回。
  这意味着流式场景的 token 计量要以端点账单为准；
- 模型是否"先说一句话再调工具"有随机性，本篇用 system prompt 稳定住。

## 文件

- `main.py` —— 组件组装 → 四流订阅完整会话 → 前端各面板内容 → 契约落库 → 全链路复盘
- `output.txt` —— 真实运行输出
- `trace.json` —— 双通道存档（middleware 通道完整；流式轮 token 为 null，见上）

## 运行

```bash
PYTHONPATH=. .venv/bin/python articles/article_06_order_assistant/main.py
```
