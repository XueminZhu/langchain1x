# 第二季第 10 篇：ModelFallbackMiddleware 专篇——备用链与边界

对应文章：《langchain1.x实战系列-ModelFallbackMiddleware：备用链怎么排，Retry 和 Fallback 谁包谁》

## 运行

```bash
uv run python -m articles.article_10_model_fallback.main
```

需要环境变量：`DEEPSEEK_API_KEY`、`DEEPSEEK_BASE_URL`、`LANGCHAIN_MODEL`（同 08/09 篇）。

## 做了什么

1. **备用链顺序切换**：主模型必挂 + 备用 1 必挂 + 备用 2（真实 DeepSeek）接管。
   最内层 `AttemptLogger` 记录每次到达 handler 的 `request.model`，
   捕获序列 `主/备1/备2 × 每轮`——链按序走完，轮次之间也重来。
2. **全链失败**：三个模型全挂，`invoke` 抛出的 `ConnectionError` 来自**最后一个备用**
   （源码重抛 `last_exception`，model_fallback.py:419）；且每个模型只被调 1 次——
   **链不重试，只切换**。
3. **顺序实验 A `[Fallback, Retry]`**：主模型只抖 2 次。Retry 在内层把抖动消化掉，
   Fallback 全程未触发，捕获序列 4 次全是主模型。边界：**瞬态抖动到不了外层**。
4. **顺序实验 B `[Retry, Fallback]`**：主模型彻底挂 + 备用前两次也抖。
   Retry 重试的不再是单个模型而是**整条备用链**：捕获序列
   `主/备 ×4`，退避 0.3s→0.6s 发生在链尝试之间。
5. **线上取证**：
   - LangChain 层：override(model=...) 是纯指针替换，messages/tools 规模逐字节不动
     （源码 model_fallback.py:411）；Fallback 对 OpenAI 系请求不做清洗，对
     Anthropic/Fireworks 请求会剥离 provider 专属缓存设置（model_fallback.py:1-7）。
   - 线上层（httpx 直打）：同一请求体唯一变化字段是 `model`；真发现——
     本机网关把 `deepseek-chat` 与 `deepseek-flash` 路由到同一处（响应回显相同），
     **同 provider 的"换模型"可能只是换个名字，跨 provider 才是真切换**。

## 真实结论

- 备用链是**切换**不是重试：每个模型一次机会，全挂重抛最后的异常。
- middleware 列表序 = 洋葱从外到内：Retry 在 Fallback 外层 → Retry 保护整条链；
  Retry 在内层 → Fallback 基本没机会触发（抖动先被消化）。
- `GraphBubbleUp`（人在环 interrupt）穿透 Fallback 不被吞（model_fallback.py:404-406）。

## 文件

- `main.py`：全部实验（真跑通，非伪代码）
- `output.txt`：真实运行输出
- `trace.json`：捕获序列、调用计数、线上取证结论、token 用量
