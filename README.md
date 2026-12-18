# LangChain 1.x 实战系列 · 配套代码

## 关注公众号与技术交流群

| 公众号「敏叔侃技术」 | 技术交流群「敏叔侃技术」 |
|---|---|
| <img src="assets/wechat-official-account-qrcode.jpg" width="240" alt="公众号二维码"> | <img src="assets/wechat-group-qrcode.jpg" width="240" alt="技术交流群二维码"> |
| 扫码看系列正文与合集 | 扫码交流代码、环境和文章里的实验 |

群二维码按图片标注在 **12 月 21 日前有效**，过期后请先关注公众号获取重新进入的二维码。

这是微信公众号「敏叔侃技术」第二季《LangChain 1.x 实战系列》的配套代码仓库。

文章首发在公众号，本仓库只放可运行代码、真实输出和底层交互记录。建议的阅读顺序是：先读公众号正文，再回到对应目录看 `README.md` → `main.py` → `output.txt` → `trace.json`。每篇文章一个目录，目录名里的编号与文章序号一一对应。

每篇目录都包含：

- `main.py`：本地真实跑过的代码，不是伪代码
- `output.txt`：同一次运行的完整输出，文中的数字都来自这里
- `trace.json`：底层与模型交互的取证记录
- `README.md`：这篇跑什么、怎么跑、该看哪几行

底层交互用两条通道取证：`TraceModelCalls` 抓组装后真正交给模型的 messages / tools / system prompt，`TokenTracer` 抓每次调用的 token usage。文中提到的源码断言都带 `文件:行号`，可以在依赖包里逐条对上。

## 文章地图 · 全季 66 篇规划

第二季共 10 个单元 66 篇。**✅ 已完成**的篇目在公众号首发、代码已进 `articles/`；**⬜ 待写**的篇目标题是规划标题，正式发布前会逐篇重拟。目录编号与文章序号一一对应。

**单元一 · Agent 内核与工具契约（01–06）✅ 已完成**
拆开 `create_agent`：一次工具调用为什么是两轮请求、函数怎么变成 schema、结构化输出和流式输出怎么进消息。
- 01 手撕 Agent，`create_agent` 和工具调用深入跟踪
- 02 手撕工具调用，一个函数怎么被大模型认出来并执行
- 03 一份 Pydantic 契约，把模型的回答锁成你要的形状
- 04 一条 assistant 消息里，同时装了思考、工具调用和正文
- 05 那个「一个字一个字冒出来」，是 token 流不是动画
- 06 【实战】能查订单、按契约吐结果、边生成边推送的订单助手

**单元二 · Middleware：1.x 真正的精华（07–16）✅ 已完成**
钩子时序、自定义写法、容错、护栏、预算，到运行时分层装配，每篇跑通一个真实中间件。
- 07 一个 agent 循环里，七个 middleware 钩子按什么顺序跑
- 08 自定义中间件怎么用 `wrap_model_call` 改写一次请求
- 09 工具报错和模型超时，重试降级是怎么自动兜住的
- 10 主模型挂了自动换备选，业务代码一行不用改
- 11 密钥脱敏和拒答拦截，得在数据流里确定性拦
- 12 给 agent 设调用上限：默认 9999 步，生产得调低
- 13 注册 20 个工具，怎么让模型先搜再只看到需要的
- 14 agent 运行时像 JVM：上下文要回收、异常要兜底、跑久要稳
- 15 给长跑的 agent 装上垃圾回收和稳压阀
- 16 【实战】报错、脱敏、限流，一个 agent 怎么全扛住

**单元三 · 上下文工程与记忆（17–22）✅ 已完成**
skills / memory / summarization / offloading / prompt caching 逐层拆开，最后做聊很久也不失忆的助手。
- 17 agent 其实没有记忆，每轮都在重发完整对话
- 18 长对话被压成摘要，旧工具输出去哪了
- 19 A 项目存的记忆 B 项目读不到，秘密在 namespace
- 20 SKILL.md 不是全塞进上下文，是用到才展开
- 21 同一段 system prompt 反复计费？缓存命中来省
- 22 【实战】聊一百轮也不失忆，四层上下文是怎么配合的

**单元四 · 状态、恢复与人在环（23–27）✅ 已完成**
persistence / interrupts / time-travel / subgraphs，用图把 agent 装进去讲清运行时。
- 23 ✅ 重开还记得、回到上一步，靠的都是同一套状态快照
- 24 ✅ interrupt 把闸插在节点上，resume 时节点从头重跑一遍
- 25 ✅ 批准原样跑、编辑换参数、拒绝不执行，三种决策一次跑通
- 26 ✅ agent 只是图里的一个节点，复杂拓扑用父图显式编排
- 27 ✅ 【实战】重构崩在第20个文件，checkpoint让agent从原地接着跑

**单元五 · 检索与代码库问答（28–33）✅ 已完成（合并篇）**
从切块建索引到带行号回答的完整链，对应 retrieval / FilesystemFileSearchMiddleware / agentevals；本单元合并篇代码见 [`article_s2_unit5_retrieval/`](articles/article_s2_unit5_retrieval/)。
- 28 「秒懂我的项目」的背后，是先把代码切块建了索引
- 29 语义检索多算的那一步，把 top-3 片段召回来
- 30 宽召回之后再精排，对的文件怎么被顶到前面
- 31 答案里能点过去的行号，不是模型凭空写的
- 32 召回和答案打分，检索评测用 LLM 当裁判
- 33 【实战】一个会溯源、没把握就转人工的代码库问答助手

**单元六 · 多 agent 与 Deep Agents（34–39）✅ 已完成（合并篇）**
拆开 Deep Agents 这套 harness：规划、虚拟文件系统、子 agent、长期记忆和技能；本单元合并篇代码见 [`article_s2_unit6_deepagents/`](articles/article_s2_unit6_deepagents/)。
- 34 主 agent 为什么干净：重活被 `task()` 隔离走了
- 35 并行派三个活，还能中途改主意：异步 subagent
- 36 多个 agent 分工，靠的是显式路由和交接协议
- 37 Deep Agents 比 `create_agent` 多装了哪些东西
- 38 agent 读写的文件，其实是可插拔的后端
- 39 【实战】一个会规划、派活、写文件的深度研究助手

**单元七 · 评测、协议与产品化（40–45）✅ 已完成（合并篇）**
Agent Evals、LLM-as-judge、pytest、MCP、A2A / ACP / AG-UI，收在一条可复现的评测流水线；本单元合并篇代码见 [`article_s2_unit7_evals/`](articles/article_s2_unit7_evals/)。
- 40 轨迹匹配四种模式：agent 评测评的不只是最终答案
- 41 把评分标准写进中间件，agent 会自己改到达标
- 42 用假模型和模拟工具，给 agent 跑一次 pytest
- 43 MCP 工具接进来，走的还是同一套工具契约
- 44 用 A2A 让两个 agent 互相发现并对一次话
- 45 【实战】改一版代码，一条命令证明没有退步

**单元八 · 集成生态 Integrations（46–52）✅ 已完成（合并篇）**
chat model / embeddings / vectorstore / document loader / toolkit 各有独立包，换 provider 不改业务代码；本单元合并篇代码见 [`article_s2_unit8_integrations/`](articles/article_s2_unit8_integrations/)。
- 46 一行 `init_chat_model`，怎么认出 provider 和模型
- 47 不同厂商的模型，为什么能共用一套 invoke
- 48 一句话变成固定长度的向量，检索的地基在这
- 49 同一批向量换个库，检索代码一行不用改
- 50 一整组工具一次接进来：toolkit 展开成了什么
- 51 密钥怎么进请求又不写死：集成的认证约定
- 52 【实战】一套 agent 代码，换三个模型厂商各跑一遍

**单元九 · OpenWiki 与代码库知识（53–60）✅ 已完成（合并篇）**
给代码库生成一份专供 coding agent 当持久上下文的 Markdown wiki，Node 22 可本地跑；本单元合并篇代码见 [`article_s2_unit9_openwiki/`](articles/article_s2_unit9_openwiki/)。
- 53 OpenWiki 生成的 wiki，不是给人看的文档
- 54 改一处源码，wiki 怎么跟着变而不是重写
- 55 用一份 brief，控制 wiki 到底生成哪些内容
- 56 wiki 里那句话凭什么算数，Claims 给的是证据
- 57 一个 AGENTS.md，怎么让 coding agent 先读 wiki
- 58 把个人笔记也变成可检索的 wiki：personal mode
- 59 几十页 wiki 怎么一眼看出关联：可视化节点图
- 60 【实战】有 wiki 和没 wiki，agent 答同一组问题差多少

**单元十 · SQL agent 与数据分析（61–65）✅ 已完成（合并篇）**
sqlite + DeepSeek 全程能跑，把「自然语言问数据库」做透；本单元合并篇代码见 [`article_s2_unit10_sql_agent/`](articles/article_s2_unit10_sql_agent/)：模型只写 SQL 字符串、schema 329 vs 55 字符、DELETE 前三种决策、报错回喂自愈、9 行结果落成指标文件。第 66 篇全季收官实战待写。
- 61 一句自然语言怎么变成真 SQL：SQL agent 跑通
- 62 表结构该进提示词，还是让工具按需去取
- 63 DROP 和 DELETE 之前，那道确认闸怎么插
- 64 SQL 写错查超时，把报错喂回去让它自己改
- 65 让 agent 写 Python 算指标，再把结果落成图
- 66 【实战】把十单元能力装成一个能干活的 mini Claude Code

逐篇目录、文件夹入口和核心看点见 [`articles/README.md`](articles/README.md)。新文章写完后会按同一约定补进 `articles/`，并把上面的状态从 ⬜ 改成 ✅。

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
