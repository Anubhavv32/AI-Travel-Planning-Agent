import os
from pathlib import Path
from dotenv import load_dotenv
load_dotenv()

import asyncio

from langchain_mcp_adapters.client import MultiServerMCPClient;

SERVER_COMMAND = (
    Path(__file__).resolve().parent
    / "aviationstack-mcp" / ".venv" / "Scripts" / "aviationstack-mcp.exe"
)
AVIATIONSTACK_API_KEY = os.getenv("AVIATIONSTACK_API_KEY")

client = MultiServerMCPClient(
    {
        "aviationstack": {
            "transport": "stdio",
            "command": str(SERVER_COMMAND),
            "args": [],
            "env": {
                "AVIATION_STACK_API_KEY": AVIATIONSTACK_API_KEY
            }
        }
    }
)


async def main():
    tools = await client.get_tools()
    print("\n Available MCP tools:")
    for tool in tools:
        print(tool.name)

if __name__ == "__main__":
    asyncio.run(main())
