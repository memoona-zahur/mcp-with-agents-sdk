import asyncio
import os

from agents import Agent, AsyncOpenAI, OpenAIChatCompletionsModel, Runner, set_tracing_export_api_key
from agents.mcp import (
    MCPServerStreamableHttp,
    MCPServerStreamableHttpParams,
    ToolFilterContext,
)
from dotenv import find_dotenv, load_dotenv

_: bool = load_dotenv(find_dotenv())

# URL of our standalone MCP server (from shared_mcp_server)
MCP_SERVER_URL = "http://localhost:8001/mcp/"  # Ensure this matches your running server

gemini_api_key = os.getenv("GEMINI_API_KEY")
openai_api_key = os.getenv("OPENAI_API_KEY")

set_tracing_export_api_key(openai_api_key)

# Reference: https://ai.google.dev/gemini-api/docs/openai
client = AsyncOpenAI(
    api_key=gemini_api_key,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
)


def custom_filter(context: ToolFilterContext, tool) -> bool:
    # Only allow tools that start with "greet"
    print(f"\n\nContext: {context}\n\n")
    print(f"Tool: {tool.name}, Is Allowed: {tool.name.startswith("greet")}")
    return tool.name.startswith("greet")


def context_aware_filter(context: ToolFilterContext, tool) -> bool:
    # Only allow tools for a specific agent
    return context.agent.name == "MCPAgent" and tool.name == "user-mood"


async def main():
    mcp_params = MCPServerStreamableHttpParams(url=MCP_SERVER_URL)
    async with MCPServerStreamableHttp(
        params=mcp_params,
        name="BasicServer",
        tool_filter=custom_filter,
        cache_tools_list=True,
    ) as mcp_server_client:
        try:
            assistant = Agent(
                name="MCPAgent",
                mcp_servers=[mcp_server_client],
                model=OpenAIChatCompletionsModel(
                    model="gemini-2.5-flash", openai_client=client
                ),
                instructions="You are a helpful assistant that can use tools to share information.",
            )

            result = await Runner.run(
                assistant, "use the tool of greet-user for the greetings of special user named Memoona"
            )
            print(f"\n\n[AGENT RESPONSE]: {result.final_output}")

        except Exception as e:
            print(f"An error occurred during agent setup or tool listing: {e}")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except Exception as e:
        print(f"An unhandled error occurred in the agent script: {e}")
