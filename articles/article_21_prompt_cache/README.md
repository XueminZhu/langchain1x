# 第 21 篇：同一段 system prompt 反复计费？缓存命中来省

单元三「上下文工程与记忆」第 5 篇。讲 prompt caching：同一段长且不变的 system prompt 重复发送时，服务端按前缀命中缓存，命中部分大幅降价。

## 跑法

```bash
cd /Users/zhuxuemin/langchain1x
.venv/bin/python -m articles.article_21_prompt_cache.main > articles/article_21_prompt_cache/output.txt
```

依赖：只用了 `httpx`（DeepSeek OpenAI 兼容端点）+ `common.py` 的 `make_model`/`TokenTracer`，无新增包。
本机走 DeepSeek，服务端**自动做前缀缓存**，不需要像 Anthropic 那样手动打 `cache_control` 断点。

## 文件

- `main.py`：四个实验，全部真跑；每次运行生成唯一标识放进 system 前缀，保证第 1 次是冷缓存。
- `output.txt`：真实运行输出（stdout 重定向），含三次原始 usage JSON 逐字段。
- `trace.json`：四个实验真实数据（usage 全文、前缀对照、tracer 对比、账目）。

## 四个实验与真实结论

1. **首写 vs 命中**：同一段 2934 tok 的 system prompt 连发三次。第 1 次 `prompt_cache_hit_tokens=0`、
   `miss=2934`（全量写入）；第 2、3 次 `hit=2688`、`miss=246`（2688 tok 前缀命中，只有变化的 user 那段 miss）。
   三个字段口径：`prompt_cache_hit_tokens`/`prompt_cache_miss_tokens` 是 DeepSeek 原生字段，
   `prompt_tokens_details.cached_tokens` 是 OpenAI 兼容字段，数值一致。
2. **前缀严格匹配**：把 system 前缀唯一标识改一个字符，命中从 2688 掉到 0、miss 涨到 2925；
   改回原前缀立刻恢复到 2688。缓存认的是消息序列前缀的字节，不是语义相近。
3. **官方 tracer 漏字段**：前 20 篇用的 `TokenTracer`（基于官方 `BaseTracer`）在 `_on_llm_end`
   里只挑了 `prompt/completion/total` 三个字段，缓存命中字段被丢掉——底层响应里有，框架抽象层没记。
   继承 `TokenTracer` 覆盖 `_on_llm_end` 把 `usage` 整包留下（`FullUsageTracer`），就能抓回 `hit=2688`。
4. **真金账目**：按官网 deepseek-flash off-peak 定价（命中 $0.003/1M、miss $0.15/1M，命中单价 1/50）：
   第 1 次输入 $0.000440，第 2 次 $0.000045，降到 10.2%；100 轮带同一前缀省 $0.039。
   关键点：单价差 50 倍，但总账单降幅取决于命中占比，user 那段每次仍按 miss 付。

## 定价来源

<https://api-docs.deepseek.com/quick_start/pricing> —— deepseek-flash 每 1M tokens：
cache hit off-peak $0.003 / peak $0.006；cache miss off-peak $0.15 / peak $0.3；output off-peak $0.6。
off-peak 为美西时间周一至周五 01:00–04:00、06:00–10:00 以外时段（含全部周末）。

## 取证手法

用 `httpx` 直打 `https://api.deepseek.com/chat/completions`，拿未经 SDK 改写的原始响应体 `usage`。
SDK（ChatOpenAI 的 BaseTracer）会把 usage 压成三个字段，缓存字段要直接看原始 JSON 或自己扩 tracer。

## 踩坑记录

- 缓存按前缀字节匹配：探针曾因前缀被前一次请求预热，第 1 次就命中，写死的"全量 miss"结论与输出矛盾。
  改为每次运行用 `uuid` 生成唯一标识放进 system 最前面，保证冷启动；所有断言改成动态判断，不写死数字。
- `max_tokens` 太小（16）会被 deepseek-flash 的 reasoning_tokens 吃光，回答为空；本篇设 200 保证有正文。
- 模型因清单里写了"五项通过才能报 READY"，会拒绝只答 READY——真实行为，不影响缓存计费论证。

## 下一篇

22 = 单元三收官实战：聊一百轮也不失忆，四层上下文怎么配合（摘要+上下文编辑+长期记忆+skills 装进一个助手）。
