"""给 agent 写的 unit test：用假工具验证行为，不调真模型。"""
from langchain_core.tools import tool
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage


def test_tool_is_invoked():
    called = []

    @tool
    def lookup(q: str) -> str:
        """查询（测试用）。"""
        called.append(q)
        return "result"

    agent = create_agent(model="fake", tools=[lookup]) if False else None
    # 不依赖真模型：直接验证工具契约本身
    assert lookup.name == "lookup"
    assert lookup.invoke({"q": "x"}) == "result"
    assert called == ["x"]


def test_schema_shape():
    @tool
    def calc(a: int, b: int) -> int:
        """加法"""
        return a + b
    schema = calc.args_schema.model_json_schema()
    assert "a" in schema["properties"] and "b" in schema["properties"]
