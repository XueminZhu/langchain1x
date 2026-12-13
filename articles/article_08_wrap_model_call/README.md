# 第二季第 08 篇：wrap_model_call 的"改"字做透——同一个 agent，每轮拿到不同的请求

## 真实运行

```bash
cd langchain1x
.venv/bin/python -m articles.article_08_wrap_model_call.main
```

依赖：`DEEPSEEK_API_KEY`、`LANGCHAIN_MODEL`（本系列统一走 DeepSeek 端点）。

## 文件

- `main.py`：三个实验 + 一次线上取证，全部真实运行：
  1. `StagePromptMiddleware`：按会话阶段动态改 system_message——没查到工单时
     引导用户提供工单号，工具结果回来后切换"给结论 + 安抚话术"，
     每轮打印改前/改后对比（trace 记录两轮 stage 判定：ask→answer）；
  2. `HistoryTrimMiddleware`（历史 >4 条只发"首条 + 最近 3 条"）+
     `ToolGateMiddleware`（知识库维护中，从 tools 摘掉 search_kb）+
     `CaptureMiddleware`（最内层，捕获改写完成的最终请求）。
     一次预置 6 条历史的会话：两轮分别 7→4、9→4 条，state 里历史不变
     （裁剪只改发给模型的视图，这正是官方 summarization 的原理）；
  3. httpx 直打端点（第 04 篇范式）：把捕获的最终请求体直接发给 DeepSeek，
     HTTP 200，响应 message 顶层 keys=`['content', 'reasoning_content', 'role']`
     （reasoning_content 与 content 平级），finish_reason=stop——
     证明中间件改的就是线上请求体；
  4. `DegradationMiddleware`：命中触发词不调 handler，直接返回
     `ModelResponse(result=[AIMessage(...)])`——agent 循环照常收尾，
     会话 0.01s、模型调用 0 次（token 消耗为 0）。
- `output.txt`：真实运行输出。
- `trace.json`：阶段提示两轮判定、裁剪事件、工具下架记录、2 份改写后的
  OpenAI 请求体、短路触发标记、三个 agent 的 token 用量。
- token 用量：agent1=363+198 / 601+47；agent2=377+113 / 504+80；agent3=0。

## 关键结论

1. wrap_model_call 是唯一拿得到"整包最终请求"的钩子：ModelRequest 里
   messages、system_message、tools、model 都可经 override() 改写；
2. 中间件顺序即洋葱：要捕获"改写后"的最终请求，捕获中间件必须放最内层
   （列表最后一位）——放最外层拿到的是改之前的；
3. 裁剪/下架只影响本轮发给模型的视图，state 完整历史不变；
4. 不调 handler = 短路，请求根本不会发出，可用于熔断降级、限流、缓存命中直返。
