# 第 16 篇：九件套全装上阵——一轮故障演练验收 agent 的四层防线（单元二收官实战）

## 本篇定位

单元二（07–15）讲完了中间件的钩子时序、自定义写法、容错、降级、护栏、
预算与运行时装配。这一篇是收官验收：把九件套一次装到一台 agent 上，
故意注入四类事故，逐层看谁接住了谁。

场景：运维值班助手（on-call bot）。天天跟故障打交道的助手，自己得先扛得住故障。

## 九件套清单（外 → 内四层）

- ① 闸门：ModelCallLimitMiddleware(run_limit=40, exit_behavior="end")
- ② 容错：ToolRetryMiddleware + ModelRetryMiddleware + ModelFallbackMiddleware
- ③ 治理：PIIMiddleware(api_key, redact) + AutoModeMiddleware(风险工具拦截)
  + ToolSearchMiddleware(bigram 中文检索，bind 模式)
- ④ 观测：AuditTrail 打点 ×4 + FaultLog + TraceModelCalls（最内层）

## 实验设计

- **实验一（装配点火）**：干净一轮跑通，四个打点件印出 6 个钩子的真实介入顺序，
  拿到中间件执行顺序的实证。
- **实验二（故障演练）**：三轮注入四类事故：
  1. 第 1 轮：输入混入生产 API key → PII redact 物理改写；查容量规划 →
     tool_search 先搜后绑再调用；
  2. 第 2 轮：点名调用 restart_service → AutoMode 判 0.95 拦截回传 blocked
     ToolMessage（①②③ 层看见、④ 观测层没看见——拦截发生在治理层内）；
     同轮 query_metrics 网关瞬时故障 → ToolRetry 在容错层内部重试成功；
  3. 第 3 轮：主模型持续趴窝（DyingModel.dead=True）→ 备用首次接管抖一下
     （JitterBackup）→ ModelRetry 保护整条链主备交替后成功。
- **实验三（验收对账）**：原文 / state / 发给模型的请求三方对照取脱敏证据；
  汇总故障兜底矩阵；清点 token 账与调用上限余量。

## 关键发现（output.txt 真实运行数据）

- 钩子时序（一轮带工具调用的 invoke）：before_agent ①→④、
  before_model ①→④、wrap_model_call 进入 ①→④ 返回 ④→①、
  wrap_tool_call ①→④、after_model ④→①、after_agent ④→①——
  钩子按外层先介入，wrap 洋葱外层先入后出；
- 脱敏发生在进 state 之前：state 存的就是 [REDACTED_API_KEY]，
  原文从未进入数据流；模型看到占位符照样干活，还主动提醒用户密钥暴露；
- 重试发生在容错层内部：观测层看到 query_metrics 5 次、闸门层只见 4 次，
  多出的 1 次就是 ToolRetry 的内部重试，外层无感；
- AutoMode 拦截不经过内层：restart_service 的 wrap_tool_call 只有 ①②③ 打印，
  ④ 观测层根本没看见这次调用——工具在治理层就被拦下，从未执行；
- 故障兜底矩阵：主模型失败 3 次全部转备用、备用抖动 1 次被重试兜住，
  全程 10 次模型调用（上限 40 余量 30）、失败尝试 4 次、任务中断 0 次。

## 运行

```bash
cd /Users/zhuxuemin/langchain1x
uv run python -m articles.article_16_full_armor.main
```

需要根目录 `.env` 配好 `DEEPSEEK_API_KEY` 与 `LANGCHAIN_MODEL`。
产物：`output.txt`（真实输出）、`trace.json`（三实验结构化记录）、
`trace_full_rounds.json`（每轮发给模型的完整请求与返回）。
