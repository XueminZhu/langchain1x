# 第 22 篇：聊一百轮也不失忆，四层上下文是怎么配合的

单元三「上下文工程与记忆」收官实战（第 6 篇）。把前五篇拆开讲过的四层装进同一个 Deep Agent，跑一段 10 轮长对话，看它们怎么分工、怎么互相兜底：摘要压缩（物理改写 state）、上下文编辑（只改请求视图）、长期记忆（Store 跨 thread）、技能披露（目录常驻、正文按需展开）。

## 跑法

```bash
cd /Users/zhuxuemin/langchain1x
.venv/bin/python -m articles.article_22_long_memory.main > articles/article_22_long_memory/output.txt
```

依赖：`deepagents==0.7.49`（第 20 篇已装）+ `common.py` 的 `make_model`/`TraceModelCalls`/`TokenTracer`。模型走 DeepSeek。

## 文件

- `main.py`：四层全装一个助手 + 四个实验，全部真跑。
- `output.txt`：真实运行输出（stdout 重定向）。
- `trace.json`：逐轮 state/发模型/token/摘要/占位符、注入取证、跨 thread 读回、total 账。

## 四个实验与真实结论（本次运行）

1. **四层全装长对话**：10 轮里 state 每轮 +4，触发 6 次摘要压缩（第 4/5/7/8/10 轮明显回落），state 峰值 12 条、压后最低 8 条；全程 22 次 LLM 调用、prompt 119053 tok。发模型条数始终比 state 少 1～3 条。
2. **摘要层**：state 首位被回填 3045 字符摘要，里面写进了 `CHG-08842`（保住关键字段），但没写 `prod-cn-2`（那在 AGENTS.md 常驻 system prompt 里，不进对话摘要）；压缩当轮总 token 高低看当次数据，不写死方向。
3. **长期记忆层**：第 5 轮在 `long-chat` 写入偏好，全新 `brand-new-thread` 直接问也能读回「CHG-08842 要在发布会上同步给王工」——写入和读取 thread 无关，Store 跨 thread。踩坑：助手必须同时装 `recall` 工具，只装 `remember` 的话模型无工具可读，Store 有数据也答不出。
4. **技能层 + 冲突**：SkillsMiddleware 注入的 system prompt 段只有技能名和 description（含 `release-check`、不含正文独有句 `Never skip step 3`），AGENTS.md 约定 `staging-prod` 全文常驻；最终请求里技能正文出现、占位符也出现，但 state 里占位符 0 个——编辑层只改视图、不改 state，被清的也可能是刚读进来的技能正文。

## 取证手法

官方双通道（common.py）：`wrap_model_call` 抓组装后发给模型的最终消息，`BaseTracer` 抓每次 token_usage。
skills/memory 的注入在栈最内层，外层 wrap 看不到，用继承中间件覆盖 `name` + `modify_request` 记录 `super()` 之后的 system_message。

## 踩坑记录

- deepagents 内置同名 `SummarizationMiddleware` / `SkillsMiddleware` / `MemoryMiddleware`：传自定义实例必须覆盖 `name` 属性返回同名字符串，才会 in-place 替换默认实例而不是新增第二个（state 冲突）。
- 只装 `remember` 不装 `recall`：Store 里确实存了偏好，但模型没有读取工具，新 thread 答「没有记忆」。长期记忆层需要写入和读取工具成对装配。
- 摘要正文里有没有 `prod-cn-2` 取决于它在对话里出现过还是只在 AGENTS.md 里常驻，不能假设摘要会带上 system prompt 内容。
- 压缩当轮 token 不一定比上一轮高：摘要模型额外干活，但主模型的消息被压短，两个方向都出现过；断言不能写死。
