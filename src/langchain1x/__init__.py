import os

from dotenv import load_dotenv
from langchain.agents import create_agent


def create_chat_agent():
    load_dotenv()
    model = os.getenv("LANGCHAIN_MODEL", "openai:gpt-4o-mini")
    return create_agent(
        model=model,
        tools=[],
        system_prompt="You are a helpful assistant.",
    )


def main() -> None:
    agent = create_chat_agent()
    response = agent.invoke(
        {"messages": [{"role": "user", "content": "你好！"}]}
    )
    print(response["messages"][-1].content)
