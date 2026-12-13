# 第二季实战文章 · 可运行代码

这里每一项对应公众号第二季一篇文章，一个文件夹一篇，文件夹内自带：
- `main.py` —— 可运行代码
- `output.txt` —— 真实运行输出
- `trace.json` —— 底层与大模型交互记录（视文章需要）
- `README.md` —— 这篇跑什么、怎么跑、看什么

公共模块在 `_shared/common.py`：
- `make_model()` —— 统一模型工厂（走 DeepSeek 通道）
- `TraceModelCalls` —— 抓 agent 每一轮真正发给大模型的内容与返回

## 环境
- 项目根目录 `/Users/zhuxuemin/langchain1x`，uv + `.venv`（Python 3.12）
- 依赖：langchain 1.6.0 / langchain-openai 1.8.8 / langgraph 1.3.3
- 模型：`LANGCHAIN_MODEL`（deepseek-flash），走 `https://api.deepseek.com` + `DEEPSEEK_API_KEY`

## 目录

| 篇 | 文件夹 | 概念 | 状态 |
|---|---|---|---|
| 01 | `article_01_create_agent/` | create_agent 创建了什么 | 已跑通 / 正文已成稿 |
| 02 | `article_02_tool_binding/` | 工具是怎么绑上去的 | 待写 |
| 03 | — | 结构化输出 | 待写 |
| … | — | — | — |
