# 第 11 篇：PIIMiddleware 脱敏四策略 + ModelRefusalMiddleware + AutoModeMiddleware

单元二概念篇 5/8。场景延续售后工单客服。

## 代码

- `main.py`：四个实验 + 线上取证，全部真实运行。
  1. 输入侧脱敏：`PIIMiddleware("email", strategy="mask")` + `("credit_card", strategy="hash", detector=正则)` + `("api_key", strategy="block", detector=sk-正则)` 三策略对照；
  2. 输出侧 + 工具结果：`apply_to_output` / `apply_to_tool_results`，工具返回的邮箱在进模型前被脱敏，模型复述的也是脱敏版；
  3. `ModelRefusalMiddleware`：真实模型文本拒答不触发（普通文本不是标准 refusal 块）；自造 `RefusalModel` 返回标准 refusal content block 触发 `ModelRefusalError`（category=safety）；裸奔对照 refusal 块被当正常 ai 消息；
  4. `AutoModeMiddleware`：规则版 `KeywordRiskClassifier`（BaseDecisionModel 子类，退款/删除关键词 → 0.95，否则 0.05），查询 0.05 放行、退款 0.95 ≥ 0.5 被拦，blocked ToolMessage 回传模型后改口"退款未执行"；
  5. 线上取证：hash 确定性（同一邮箱两轮 `email_hash:e83e76d5` 完全一致，模型可跨轮关联；redact 则关联丢失）；httpx 直打验证模型收到 hash 占位符照样 HTTP 200，且模型明确表示"哈希无法反推邮箱"。

## 真实输出（摘要）

- mask 原形：`zhang.san@****.com`（域名主体打码）
- hash 原形：`<credit_card_hash:08a25f98>`
- block：`PIIDetectionError: Detected 1 instance(s) of api_key in text content`
- **PII 是物理改写**：`apply_to_tool_results=True` 时 state 里的 ToolMessage 本身已变成脱敏版（对比 08 篇 trim 的"只改模型视图"）——脱敏的 canonical enforcer 就是 state 层改写
- 拒答拦截：`ModelRefusalError ... (category='safety'): 抱歉，我无法协助该请求。`
- AutoMode 拦截回传：`The tool call refund_order was blocked ... (probability: 0.95)`

## trace.json

exp1-4 关键数据 + hash_demo + token_usage（agent1=2 次、agent2=4 次、agent4=4 次模型调用）。

## 关键踩坑（进正文）

- `ModelRefusalError` 不在 `langchain.agents.middleware` 顶层导出，要从 `langchain.agents.middleware.model_refusal` 导入；
- DeepSeek（deepseek-flash）不会产出标准 refusal 块——文本拒答不算，检测逻辑要用自造模型验证；
- `on_chat_model_start` 的 messages 是 `list[list[BaseMessage]]`；
- AutoMode 的 `classifier` 需要 `BaseDecisionModel` 子类（langchain_core.decisions），`_classify(state, questions)` 返回 `ClassifierResponse`，noul 答案格式 `{"type": "noul", "noul": 0.95}`；
- PIIMiddleware 的 `detector` 参数：字符串=正则、None=内置检测器（email/url/ip/mac_address/credit_card 五种内置）。
