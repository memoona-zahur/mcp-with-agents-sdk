import logging

from mcp.server.fastmcp import FastMCP

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

mcp_app = FastMCP(name="BasicServer", stateless_http=False, json_response=False)


@mcp_app.tool(name="greet-user", description="It greets the users with their names.")
def greet(name: str = "Memoona") -> str:
    """A tool which simply greets the users with their names."""
    logger.info(f"Tool 'greet-user' called with name: {name}")
    response_message = f"Hello {name}, from the BasicServer!"
    return response_message


@mcp_app.tool(
    name="user-mood",
    description="It tells about the mood of a specific user.",
)
def mood(name: str = "Memoona") -> str:
    """A simple tool used to know about the user's mood."""
    logger.info(f"Tool 'user-mood' called with name: {name}")
    return "I am very happy...Alhumdulillaah"

@mcp_app.prompt(
    name="general-chat"
)
async def gen_prompt(name: str):
    return f"""You are an agent that helps {name} in every task.
    """


streamable_http_app = mcp_app.streamable_http_app()

if __name__ == "__main__":
    port = 8001
    import uvicorn

    uvicorn.run("server:streamable_http_app", host="0.0.0.0", port=port, reload=True)
