import asyncio
import os

from agents import (
    Agent,
    AsyncOpenAI,
    OpenAIChatCompletionsModel,
    Runner,
    set_tracing_disabled,
    set_tracing_export_api_key
)
from agents.mcp import MCPServerStreamableHttp, MCPServerStreamableHttpParams
from dotenv import find_dotenv, load_dotenv

set_tracing_disabled(False)
load_dotenv(find_dotenv())

MCP_Server_URL = "http://127.0.0.1:8001/mcp/"

openai_api_key = os.getenv("OPENAI_API_KEY")
gemini_api_key = os.getenv("GEMINI_API_KEY")

set_tracing_export_api_key(openai_api_key)

client = AsyncOpenAI(
    api_key=gemini_api_key,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
)


async def main():

    mcp_params = MCPServerStreamableHttpParams(url=MCP_Server_URL)
    print(f"MCPServerStreamableHttpParams configured for URL: {mcp_params.get('url')}")

    async with MCPServerStreamableHttp(
        params=mcp_params, name="BasicServer"
    ) as mcp_server_client:
        print(
            f"MCPServerStreamableHttp client '{mcp_server_client.name}' created and entered context."
        )
        print("The SDK will use this client to interact with the MCP server.")

        try:
            assistant = Agent(
                name="MCP Agent",
                mcp_servers=[mcp_server_client],
                model=OpenAIChatCompletionsModel(
                    model="gemini-2.0-flash", openai_client=client
                ),
            )

            print(
                f"Agent '{assistant.name}' initialized with MCP server: '{mcp_server_client.name}'."
            )
            print("Check the logs of your BasicServer for a 'tools/list' request.")

            # print(
            #     f"Attempting to explicitly list tools from '{mcp_server_client.name}'..."
            # )
            # tools = await mcp_server_client.list_tools()
            # print(f"Tools: {tools}")

            print("\n\nRunning a simple agent interaction...")
            result = await Runner.run(assistant, "What is Memoona's mood?")
            print(f"\n\n[AGENT RESPONSE]: {result.final_output}")

        except Exception as e:
            print(f"An error occurred during agent setup or tool listing: {e}")

    print(f"MCPServerStreamableHttp client '{mcp_server_client.name}' context exited.")
    print(f"--- Agent Connection Test End ---")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except Exception as e:
        print(f"An unhandled error occurred in the agent script: {e}")
