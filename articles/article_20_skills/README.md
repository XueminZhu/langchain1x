# 第 20 篇：SKILL.md 不是全塞进上下文，是用到才展开

单元三「上下文工程与记忆」第 4 篇（概念篇）。讲 deepagents 的 Skills / Memory 渐进式披露（progressive disclosure）。

## 跑法

```bash
cd /Users/zhuxuemin/langchain1x
.venv/bin/python -m articles.article_20_skills.main > articles/article_20_skills/output.txt
```

依赖：`deepagents==0.7.49`（`uv pip install deepagents==0.7.49`；注意它要求 Python≥3.11，
所以不能用 `uv add`，否则会因工程 `requires-python>=3.10` 解析失败）。
模型沿用 DeepSeek 的 `ChatOpenAI` 实例，deepagents 不强依赖某家模型。

## 文件

- `main.py`：四个实验，全部真跑。
- `output.txt`：真实运行输出（stdout 重定向）。
- `trace.json`：四个实验的真实数据汇总（L1 system_message 全文、read_file 调用、token）。
- `trace_exp1.json` / `trace_exp2.json`：`TraceModelCalls` 原始记录（每轮发往模型的完整消息 + 工具调用 + token_usage）。

## 四个实验与真实结论

1. **L1 启动目录**：`SkillsMiddleware` 启动时只把每个 skill 的 `name`+`description`+读取路径
   注入 system_message。实测目录段 536 字符，两个 SKILL.md 正文合计 1717 字符；
   目录里不含正文独有句 `Never skip step 3` / `top 3 root causes`。
   完整 system_message 7883 字符的大头是 SkillsMiddleware 自带的说明模板，不是 skill 内容。
2. **L2 按需展开**：任务命中 description 后，模型第 1 轮主动 `read_file('/skills/release-check/SKILL.md')`，
   完整正文第 2 轮才第一次进入发给模型的消息。实测本轮共 3 次模型调用。
3. **Memory 对照**：`AGENTS.md` 属于 memory，`MemoryMiddleware` 启动时把全文 5518 字符注入
   （含 `prod-cn-2`/`two reviewers`/`ONCALL.md`），与 skill 的"只给目录"是两条独立注入通道。
4. **token 差额**：同基底公平对比，目录 157 prompt tokens vs 目录+两个全文 539，
   渐进式省 382 tokens（没用到那个 skill 的全文那部分）。
   官方 token 通道（BaseTracer）：exp1 1 次调用 4494 tok、exp2 3 次调用 14489 tok。

## 取证手法（本篇最值钱的部分）

`SkillsMiddleware` / `MemoryMiddleware` 在 deepagents 的 middleware 栈里排在**最内层**，
普通 `wrap_model_call`（如 `TraceModelCalls`）排在外层，看不到它们注入后的 system_message。
本篇用子类覆盖 `modify_request` 记录"注入之后"的请求：

```python
class ObservedSkills(SkillsMiddleware):
    @property
    def name(self):
        return "SkillsMiddleware"   # 必须：否则 create_deep_agent 会新增第二个实例导致 state 冲突

    def modify_request(self, request):
        modified = super().modify_request(request)
        self.records.append(block_text(modified.system_message))  # content 可能是 block 列表
        return modified
```

注意两个坑：① 子类 `.name` 默认取类名，不等于 `SkillsMiddleware`，会触发新增而非 in-place 替换，
报 `_skill_tools_disclosed: Can receive only one value per step`；② `system_message.content`
在 DeepSeek 上返回 content block 列表（`[{'type':'text','text':...}]`），不是字符串。

## 踩坑记录

- deepagents 装包：`uv add` 会因 Python 版本约束冲突失败，改用 `uv pip install`。
- `tenacity` 被从 9.2.1 降到 9.1.4（deepagents 依赖），现有 01–19 篇代码不受影响。
- token 通道：BaseTracer 必须挂到 model 实例（`make_model(callbacks=[...])`），
  挂在 invoke 的 config 上不会传播进 deepagents 内部调用。
- token 对比必须同基底：直接比"完整 system_message"与"裸正文"会得出反向错误结论。

## 下一篇

21 = 同一段 system prompt 反复计费？缓存命中来省（Anthropic prompt caching / provider middleware）。
