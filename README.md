# LangChain 1.x 实战系列 · 配套代码

这是微信公众号「敏叔侃技术」第二季《LangChain 1.x 实战系列》的配套代码仓库。

文章首发在公众号，本仓库只放可运行代码、真实输出和底层交互记录。建议的阅读顺序是：先读公众号正文，再回到对应目录看 `README.md` → `main.py` → `output.txt` → `trace.json`。每篇文章一个目录，目录名里的编号与文章序号一一对应。

每篇目录都包含：

- `main.py`：本地真实跑过的代码，不是伪代码
- `output.txt`：同一次运行的完整输出，文中的数字都来自这里
- `trace.json`：底层与模型交互的取证记录
- `README.md`：这篇跑什么、怎么跑、该看哪几行

底层交互用两条通道取证：`TraceModelCalls` 抓组装后真正交给模型的 messages / tools / system prompt，`TokenTracer` 抓每次调用的 token usage。文中提到的源码断言都带 `文件:行号`，可以在依赖包里逐条对上。

## 关注公众号与技术交流群

| 公众号「敏叔侃技术」 | 技术交流群「敏叔侃技术」 |
|---|---|
| <img src="assets/wechat-official-account-qrcode.jpg" width="240" alt="公众号二维码"> | <img src="assets/wechat-group-qrcode.jpg" width="240" alt="技术交流群二维码"> |
| 扫码看系列正文与合集 | 扫码交流代码、环境和文章里的实验 |

群二维码按图片标注在 **12 月 21 日前有效**，过期后请先关注公众号获取重新进入的二维码。

## 文章地图

| 单元 | 篇次 | 主题 | 本篇主线 |
|---|---|---|---|
| 一 · 基础与请求层 | 01–06 | `create_agent` 起步 | 从 agent 对象、工具绑定、结构化输出到 token 流，最后拼一个订单助手 |
| 二 · Middleware 与运行时 | 07–16 | 中间件与稳定性 | 钩子时序、请求改写、重试降级、护栏、调用上限、工具发现、GC 装配与故障演练 |
| 三 · 上下文工程与记忆 | 17–22 | 长对话怎么撑住 | 短期记忆、摘要压缩、长期记忆 namespace、SKILL.md、前缀缓存，四层收官实战 |
| 四 · 状态、恢复与人在环 | 23–27 | 长任务怎么恢复 | 已更新到 23：checkpointer 状态快照与 time travel；后续讲 interrupt/resume 与人在环 |

逐篇目录、文件夹入口和核心看点见 [`articles/README.md`](articles/README.md)。单元四后续文章会继续按同一约定补进 `articles/`。

## 快速开始

仓库使用 uv + Python 3.12，依赖版本见 `pyproject.toml` 和 `uv.lock`。模型走 DeepSeek 通道，需要在项目根目录的 `.env` 中自备：

```text
DEEPSEEK_API_KEY=你的密钥
LANGCHAIN_MODEL=deepseek-flash
```

`.env` 已被 `.gitignore` 忽略，仓库里不会提交密钥。跑第 23 篇可以这样：

```bash
cd /path/to/langchain1x
uv sync

cd articles/article_23_checkpoint_time_travel
../../.venv/bin/python main.py
```

其他文章的精确运行命令写在各自的 `README.md` 里。

## 目录约定

```text
langchain1x/
├── README.md                  # 本篇：公众号引导与文章地图
├── articles/
│   ├── README.md              # 逐篇目录
│   ├── _shared/common.py      # 模型工厂与双通道 tracer
│   ├── article_01_create_agent/
│   ├── ...
│   └── article_23_checkpoint_time_travel/
└── assets/                    # 公众号与技术群二维码
```

有问题欢迎在技术交流群里讨论，也欢迎在文章评论区留言；代码问题尽量带上 `output.txt` 或 `trace.json` 里的具体片段。
