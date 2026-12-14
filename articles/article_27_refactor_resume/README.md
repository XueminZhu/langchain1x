# 第 27 篇 · 重构任务崩在第 20 个文件，怎么从原地接着跑

单元四收官实战。把前面四篇的能力装进一个真实的批量重构 agent，全程真跑，数字来自本机 `output.txt` 与 `trace.json`。

## 跑

```bash
cd /Users/zhuxuemin/langchain1x
.venv/bin/python articles/article_27_refactor_resume/main.py
```

依赖 `articles/_shared/common.py`（DeepSeek + 官方双通道 trace），走 `make_model()`。

## 装配（实验一）

父类 `StateGraph`：`scan → plan → transform(循环) → delete_gate → finalize`。
- `plan` 节点把 `create_agent` 子 agent（第 26 篇能力）当函数调用，真实调 LLM 用 `classify_migration` 工具判断迁移策略。
- `transform` 循环处理 20 个文件，每处理 5 个进一次 `delete_gate`。
- 父图节点清单：`__start__ / scan / plan / transform / delete_gate / finalize / __end__`；planner 类型 `CompiledStateGraph`。

## 五个实验的真实证据

| 实验 | 关键输出 |
|---|---|
| 崩溃断点 | 第 20 个文件 `src/mod_19.py` 抛 `RuntimeError`；`current=19 done=19 next=('transform',)` |
| 崩溃恢复 | 普通 `invoke(None)` 从 next 续跑 → `current=20 done=20 event=done`；plog 共 20 条、唯一 20 条，前 19 个一次没重做 |
| interrupt 确认 | 返回 `__interrupt__`，暂停值 `{'victim': 'src/mod_04.py.old', 'question': '确认删除旧文件？'}`；`current=5 next=('delete_gate',)`；approve 3 次后 `deleted=3 kept=0` |
| reject 分支 | reject 3 次后 `deleted=0 kept=3`，删除工具日志为空，文件进 `kept` 清单，流程仍到 `done` |
| time travel | 28 份快照；取第 4 份 `current=17 done=17`，与最新 `done=20` 不同；回退不是撤销 |

## 本篇反转

崩溃恢复用**普通 invoke 从 next 续跑**，interrupt 暂停才用 **`Command(resume=)`**——两种「接着跑」走的是两条完全不同的路。混用会踩坑：对普通崩溃传 `Command(resume=)` 会触发 langgraph 内部 `resume_is_map` 未绑定的报错。

## 双通道 trace

- `wrap_model_call` 抓每次组装后真正发给模型的最终消息、系统提示、`tool_calls`（`articles/_shared/common.py:111`）。
- `BaseTracer` 抓 token_usage（`common.py:40`），路径 `run.outputs['generations'][0][0]['message']['kwargs']['response_metadata']['token_usage']`。
- plan 节点在崩溃/恢复/approve/reject 四次装配各跑一次，共 6 轮模型交互；token 合计 prompt=2734 / completion=556 / total=3290。

## 源码锚点

- `langgraph/pregel/main.py` — invoke 从 checkpoint 的 next 续跑
- `langgraph/types.py:976` — interrupt 暂停值与 `Command(resume=)`
- `langgraph/graph/state.py` — `StateGraph.add_node` / `add_conditional_edges`

## 能力地图（单元四 23–27）

- 23 checkpointer 状态快照与 time travel
- 24 interrupt/resume 危险操作闸门
- 25 HITL 审批/编辑/拒绝三种决策
- 26 把 agent 当子图装进父工作流
- 27 本篇：四者合体成一个可恢复、会确认、跑不飞的任务 agent
