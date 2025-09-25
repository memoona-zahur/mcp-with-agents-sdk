import asyncio
import os

from agents import Agent, OpenAIChatCompletionsModel, Runner, set_tracing_disabled, set_tracing_export_api_key
from agents.mcp import (
    MCPServerStreamableHttp,
    MCPServerStreamableHttpParams,
    create_static_tool_filter,
)
from dotenv import find_dotenv, load_dotenv
from openai import AsyncOpenAI

set_tracing_disabled(False)
load_dotenv(find_dotenv())

MCP_Server_URL = "http://127.0.0.1:8001/mcp/"

gemini_api_key = os.getenv("GEMINI_API_KEY")
openai_api_key = os.getenv("OPENAI_API_KEY")

set_tracing_export_api_key(openai_api_key)

client = AsyncOpenAI(
    api_key=gemini_api_key,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
)

tool_filter = create_static_tool_filter(
    allowed_tool_names=["greet-user", "user-mood"],
    blocked_tool_names=["user-mood", "greet-user"]
)
mcp_params = MCPServerStreamableHttpParams(url=MCP_Server_URL)


async def main():
    async with MCPServerStreamableHttp(
        params=mcp_params, name="BasicServer", tool_filter=tool_filter
    ) as mcp_server_client:
        print(
            f"MCPServerStreamableHttp client '{mcp_server_client.name}' created and entered context."
        )

        try:
            assistant = Agent(
                name="MCPConnectedAssistant",
                mcp_servers=[mcp_server_client],
                model=OpenAIChatCompletionsModel(
                    model="gemini-2.0-flash", openai_client=client
                ),
            )

            print(
                f"Attempting to explicitly list tools from '{mcp_server_client.name}'..."
            )
            tools = await mcp_server_client.list_tools(
                run_context=object(), agent=object()
            )
            print(f"\nTools: {len(tools)}")
            print(f"\nNames: {[tool.name for tool in tools]}")

            print("\n\nRunning a simple agent interaction...")
            result = await Runner.run(
                assistant, "Call the tool of user-mood for Memoona and also greet her."
            )
            print(f"\n\n[AGENT RESPONSE]: {result.final_output}")

        except Exception as e:
            print(f"An error occurred during agent setup or tool listing: {e}")

    print(f"MCPServerStreamableHttp client '{mcp_server_client.name}' context exited.")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except Exception as e:
        print(f"An unhandled error occurred in the agent script: {e}")
