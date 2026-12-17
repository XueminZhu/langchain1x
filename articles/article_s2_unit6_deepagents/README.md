# 单元六合并篇（34–39）：多 agent 与 Deep Agents

deepagents 0.7.49 在 create_agent 之上预装的 harness 拆开实测。

## 运行
```
cd /Users/zhuxuemin/langchain1x
uv run python -m articles.article_s2_unit6_deepagents.main
```

## 五组实验
1. create_agent vs create_deep_agent：4 节点 vs 6 节点
2. SubAgent + task() 隔离：主 agent 4 条消息、视角模型调用 0 轮
3. filesystem：StateBackend 存 state、FilesystemBackend 落真实盘
4. permissions：deny /secret/**，模型绕行到 /workspace/secret/keys.md
5. 综合实战：3 子 agent 并行写 report.md

## 产物
- `output.txt`：五组真实输出
- `trace.json`：实验五双通道 trace（input=85917/output=14021 tok）

## 坑
- permission path 必须以 `/` 开头
- SubAgent 用 mode='isolated' 才有上下文隔离
- spy.rounds（wrap_model_call）只抓主 agent，token_tracer 抓全局，口径不同不矛盾
