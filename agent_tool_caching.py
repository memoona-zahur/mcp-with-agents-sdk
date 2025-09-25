import asyncio
import os

from agents import Agent, OpenAIChatCompletionsModel, Runner, set_tracing_disabled, set_tracing_export_api_key
from agents.mcp import MCPServerStreamableHttp, MCPServerStreamableHttpParams
from dotenv import find_dotenv, load_dotenv
from openai import AsyncOpenAI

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

    async with MCPServerStreamableHttp(
        params=mcp_params, name="BasicServer", cache_tools_list=True
    ) as mcp_server_client:
        print(
            f"MCPServerStreamableHttp client '{mcp_server_client.name}' created and entered context."
        )

        mcp_server_client.invalidate_tools_cache()

        # prompts_result = await mcp_server_client.list_prompts()
        # print("List Prompts", prompts_result)

        call_prompt = await mcp_server_client.get_prompt(name="general-chat",arguments={"name":"Memoona"})
        print("PROMPT", call_prompt.messages[0].content.text)

        try:
            assistant = Agent(
                name="MCP Agent",
                instructions=call_prompt.messages[0].content.text,
                mcp_servers=[mcp_server_client],
                model=OpenAIChatCompletionsModel(
                    model="gemini-2.0-flash", openai_client=client
                ),
            )

            print("INSTRUCTIONS", assistant.instructions)

            print(
                f"Agent '{assistant.name}' initialized with MCP server: '{mcp_server_client.name}'."
            )
            print("Check the logs of your BasicServer for a 'tools/list' request.")

            print(
                f"\n1. Attempting to explicitly list tools from '{mcp_server_client.name}'..."
            )
            tools = await mcp_server_client.list_tools()
            print(f"Tools: {tools}")

            print(
                f"\n2. Attempting AGAIN to explicitly list tools 3 more times from '{mcp_server_client.name}'..."
            )
            tools = await mcp_server_client.list_tools()
            tools = await mcp_server_client.list_tools()
            tools = await mcp_server_client.list_tools()
            print(f"Tools: {tools}")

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
