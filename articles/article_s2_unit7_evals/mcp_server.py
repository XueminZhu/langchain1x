"""单元七：一个最小 MCP server（stdio），提供两个工具给实验四接进 agent。"""
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("unit7-demo")


@mcp.tool()
def add(a: int, b: int) -> int:
    """两数相加。"""
    return a + b


@mcp.tool()
def get_order_status(order_id: str) -> str:
    """按订单号查状态（本地假数据）。"""
    return f"订单 {order_id} 状态：已发货"


if __name__ == "__main__":
    mcp.run(transport="stdio")
