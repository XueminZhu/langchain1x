# 第二季实战文章 · 可运行代码索引

这里是公众号「敏叔侃技术」《LangChain 1.x 实战系列》第二季的逐篇代码索引。正文首发公众号，二维码见仓库根目录 [`README.md`](../README.md)；技术交流群二维码也在那里，图片标注 12 月 21 日前有效。

每一项对应一篇文章，一个文件夹一篇，文件夹内自带：

- `main.py` —— 本地真跑过的代码
- `output.txt` —— 同一次运行的完整输出
- `trace.json` —— 底层与大模型交互记录（按文章需要）
- `README.md` —— 这篇跑什么、怎么跑、看什么

公共模块在 `_shared/common.py`：

- `make_model()` —— 统一模型工厂，走 DeepSeek 通道
- `TraceModelCalls` —— 抓 agent 每一轮组装后真正发给大模型的内容与返回
- `TokenTracer` —— 抓每次调用的 token usage，含缓存命中字段

## 环境

- 项目根目录 `/Users/zhuxuemin/langchain1x`，uv + `.venv`（Python 3.12）
- 依赖：langchain 1.6.0 / langchain-openai 1.8.8 / langgraph 1.3.3
- 模型：`LANGCHAIN_MODEL`（deepseek-flash），走 `https://api.deepseek.com` + `DEEPSEEK_API_KEY`
- 密钥写在项目根目录 `.env`，该文件已被忽略，不会提交

## 逐篇目录

| 篇 | 文件夹 | 核心看点 |
|---|---|---|
| 01 | [`article_01_create_agent/`](article_01_create_agent/) | `create_agent` 返回的是 `CompiledStateGraph`，节点只有 start / model / tools / end |
| 02 | [`article_02_tool_binding/`](article_02_tool_binding/) | `@tool` 怎样变成工具规格，本地怎样按名字找到并执行 |
| 03 | [`article_03_structured_output/`](article_03_structured_output/) | Pydantic 契约把回答锁成下游要的形状 |
| 04 | [`article_04_content_blocks/`](article_04_content_blocks/) | 一条 assistant 消息里同时装思考、工具调用和正文 |
| 05 | [`article_05_token_stream/`](article_05_token_stream/) | 首块延迟与逐 token delta，流式不是动画 |
| 06 | [`article_06_order_assistant/`](article_06_order_assistant/) | 单元一综合：查订单、按契约吐结果、边生成边推送 |
| 07 | [`article_07_middleware_hooks/`](article_07_middleware_hooks/) | 六个钩子在一次带工具调用会话里的真实时序 |
| 08 | [`article_08_wrap_model_call/`](article_08_wrap_model_call/) | 同一个 agent，每轮怎样改写真正发出去的请求 |
| 09 | [`article_09_retry_fallback/`](article_09_retry_fallback/) | 工具报错与模型超时怎样被重试、降级兜住 |
| 10 | [`article_10_model_fallback/`](article_10_model_fallback/) | 备用链顺序，Retry 与 Fallback 谁包谁 |
| 11 | [`article_11_pii_refusal_auto/`](article_11_pii_refusal_auto/) | PII 脱敏四策略、拒答与自动模式护栏 |
| 12 | [`article_12_call_limits/`](article_12_call_limits/) | ModelCallLimit / ToolCallLimit / recursion_limit 三层上限 |
| 13 | [`article_13_tool_discovery/`](article_13_tool_discovery/) | 工具按需发现：ToolSearch 与 LLMToolSelector |
| 14 | [`article_14_runtime_gc/`](article_14_runtime_gc/) | agent 运行时像 JVM：上下文回收、异常兜底、跑久要稳 |
| 15 | [`article_15_runtime_assembly/`](article_15_runtime_assembly/) | 四层装配 + GC 回本点，给长跑 agent 装稳压阀 |
| 16 | [`article_16_full_armor/`](article_16_full_armor/) | 九件套全装上阵，四类事故演练验收四层防线 |
| 17 | [`article_17_no_memory/`](article_17_no_memory/) | agent 没有记忆，每轮都在重发完整对话 |
| 18 | [`article_18_summarization/`](article_18_summarization/) | 摘要压缩重写 state，ContextEditing 只改请求视图 |
| 19 | [`article_19_namespace_memory/`](article_19_namespace_memory/) | InMemoryStore + namespace，跨 thread 读写与隔离 |
| 20 | [`article_20_skills/`](article_20_skills/) | SKILL.md 目录常驻、正文按需展开 |
| 21 | [`article_21_prompt_cache/`](article_21_prompt_cache/) | DeepSeek 服务端前缀缓存与 hit / miss usage |
| 22 | [`article_22_long_memory/`](article_22_long_memory/) | 四层上下文收官：10 轮长对话、6 次压缩、跨 thread 读回偏好 |
| 23 | [`article_23_checkpoint_time_travel/`](article_23_checkpoint_time_travel/) | checkpointer 状态快照链；重开是取回快照，回退是换父节点分叉 |
| 24 | [`article_24_interrupt_approval/`](article_24_interrupt_approval/) | interrupt/resume 危险操作闸门；resume 让节点从头重跑、副作用必须放闸后 |
| 25 | [`article_25_hitl_decisions/`](article_25_hitl_decisions/) | 审批/编辑/拒绝三种决策；编辑在工具执行时换参数、拒绝补 error 消息 |
| 26 | [`article_26_subgraph/`](article_26_subgraph/) | 把 create_agent 当节点装进父图；子图内部多轮对父图是一步，快照归父图管 |
| 27 | [`article_27_refactor_resume/`](article_27_refactor_resume/) | 单元四收官实战：崩在第20文件从断点续跑、危险删除 interrupt 确认、approve/reject 两分支、time travel 回看 |

| 28 | [`article_28_chunking/`](article_28_chunking/) | 单元五开篇：Blob 加载 + 自定义 parser 打 metadata + splitter 切块；切太碎反而召回差，metadata 让答案带出行号 |
| 28–33 | [`article_s2_unit5_retrieval/`](article_s2_unit5_retrieval/) | 单元五合并篇：关键词 4/6 vs 向量 5/6；重排把 notify.py 顶到第一；judge 3/4；DeepSeek 无 embeddings，用本地 3-gram 哈希向量 |
| 34–39 | [`article_s2_unit6_deepagents/`](article_s2_unit6_deepagents/) | 单元六合并篇：create_agent 4 节点 vs deep agent 6 节点；SubAgent isolated 主 agent 视角 0 轮；后端与权限绕行 |
| 40–45 | [`article_s2_unit7_evals/`](article_s2_unit7_evals/) | 单元七合并篇：轨迹四模式、judge 1.0、Rubric 两轮打回达标、MCP 工具契约、pytest 2 passed |
| 46–52 | [`article_s2_unit8_integrations/`](article_s2_unit8_integrations/) | 单元八合并篇：四家 provider 一套 invoke；换库 top-2 一致；工具包两张 schema；SecretStr + HTTP 200 |
| 53–60 | [`article_s2_unit9_openwiki/`](article_s2_unit9_openwiki/) | 单元九合并篇：61 页 wiki / 61 份 claims；更新 52 文件；claim 落到 base.py#L433-L495；带页面名才有出处 |
| 61–65 | [`article_s2_unit10_sql_agent/`](article_s2_unit10_sql_agent/) | 单元十合并篇：自然语言转 SQL 拿到 28700 元；schema 329 vs 55 字符；DELETE 三决策 1 行/0 行/零执行；报错回喂改对列名；9 行结果落成 69500 与 147.33% |

所有目录都已本地真跑，数字以各自 `output.txt` 为准。单元四（23–27）已收官，单元五至十（28–65）已按合并范式闭环；第 66 篇全季收官实战待写。
