# 单元七合并篇（40–45）：评测、协议与产品化

把 agent 变成产品，靠可复现评测，不靠模型更强。五组实验全部真跑，数字来自 `output.txt`。

## 运行
```
cd /Users/zhuxuemin/langchain1x
uv run python -m articles.article_s2_unit7_evals.main
```

## 五组实验
1. **轨迹匹配**：agentevals 四种模式，strict=False / unordered=True / subset=False / superset=False
2. **LLM-as-judge**：语义等价判分 1.0
3. **RubricMiddleware**：评分标准写进 state，触发两轮，先 needs_revision 再 satisfied
4. **MCP 接入**：本地 stdio server 展开 `add`、`get_order_status`，模型答 `7 + 8 = 15；订单 123 的状态为「已发货」`
5. **可复现命令**：pytest `2 passed in 0.64s`

## 产物
- `output.txt`：五组真实输出
- `trace.json`：双通道 trace，4 轮交互、合计 5020 tok（wrap_model_call 抓最终请求，BaseTracer 抓 token）
- `mcp_server.py`：本地 MCP stdio server
- `tests/test_agent_behavior.py`：工具契约单元测试

## 坑
- `create_trajectory_match_evaluator` 用 `evaluator(outputs=..., reference_outputs=...)`，轨迹必须是消息列表
- `create_trajectory_llm_as_judge` 传模型用 `judge=model`，不是 `model=`
- `RubricMiddleware` 必须在 state 传 `rubric` 字段，否则 no-op；评测结果藏在 explanation 字典里
- MCP 工具是异步 `StructuredTool`，配 `ainvoke` 必须用 async `wrap_model_call` 中间件，同步中间件会报 NotImplementedError
- `draft-update` 是整篇替换；正文里的 `DROP TABLE orders` 会触发微信 WAF，改用 `DROP TABLE_ orders`
