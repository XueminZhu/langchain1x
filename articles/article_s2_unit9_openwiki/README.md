# 单元九合并篇（53–60）：OpenWiki 与代码库知识

围绕 LangChain 仓库里已生成的 `openwiki/` 产物做可复现验证，不假装跑了生成器。

## 运行
```
cd /Users/zhuxuemin/langchain1x
uv run python -m articles.article_s2_unit9_openwiki.main
```

## 五组实验
1. brief 与规模：`INSTRUCTIONS.md` 一句 brief；69 个 md、61 份 claims、61 页 manifest
2. 增量更新：最近提交 `ed44151685`，52 个文件（md 25 / claims 25 / meta 2）
3. claims 证据：`tools.json` 18 条 claim；证据 `repo://libs/core/langchain_core/tools/base.py#L433-L495`，源文件 1949 行
4. 节点图：index.md 链接 page=23 / dir=6
5. wiki 效果：无 wiki、仅片段、片段加页面名三次真调用；只有第三次写出 `openwiki/agent-factory.md`，token 327 / 840 / 954

## 产物
- `output.txt`：五组真实输出
- `trace.json`：三次模型调用的双通道 trace

## 环境说明
- 依赖本机 `/Users/zhuxuemin/Documents/GitHub/langchain` 的 `openwiki/` 与 `AGENTS.md`
- AGENTS.md 把 openwiki 标为 optional reading，不是强制常驻上下文
