# 单元八合并篇（46–52）：集成生态 Integrations

把换模型、换向量库、接工具包、管密钥放到同一套接口下真跑一遍。

## 运行
```
cd /Users/zhuxuemin/langchain1x
uv run python -m articles.article_s2_unit8_integrations.main
```

## 五组实验
1. `init_chat_model` 解析四家 provider：ChatOpenAI / ChatAnthropic / ChatGoogleGenerativeAI / ChatOpenAI(DeepSeek)
2. 工厂模型真调用：返回 `OK`，prompt=36 / completion=9 / total=45 tok
3. 向量库切换：InMemoryVectorStore 与 FAISS 的 top-2 都是 `notify.py`、`pay.py`
4. 工具包展开：`calc`、`get_order_status` 两张 schema；模型答 `7 + 8 = 15；订单 123 的状态是已发货。`
5. 密钥约定：`SecretStr('**********')`，Authorization 头存在，HTTP 200，响应 `OK`

## 产物
- `output.txt`：五组真实输出
- `trace.json`：工具包调用的双通道 trace

## 环境说明
- 新增依赖：`faiss-cpu 1.16.1`、`langchain-community`（官方已标记 sunset，仅用于 FAISS 对照）
- DeepSeek 兼容端点无 embeddings，使用本地字符 3-gram 哈希向量
- 跨厂商部分只做真实 provider 类解析；未配置密钥的厂商不伪造响应
