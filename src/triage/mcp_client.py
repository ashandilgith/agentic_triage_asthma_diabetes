"""Small helper around the MCP client session."""
import json
import sys
from contextlib import asynccontextmanager
from typing import Any

from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client


@asynccontextmanager
async def rules_session():
    """Start the rules server as a subprocess and yield a connected session."""
    params = StdioServerParameters(command=sys.executable, args=["-m", "triage.mcp_server"])
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            yield session


async def call_tool(session: ClientSession, name: str, args: dict[str, Any]) -> Any:
    result = await session.call_tool(name, arguments=args)
    if result.is_error:
        raise RuntimeError(f"Tool {name} failed: {result.content}")
    data = result.structured_content
    if data is not None:
        # tools returning a list/primitive are wrapped as {"result": ...}
        return data["result"] if set(data) == {"result"} else data
    return json.loads(result.content[0].text)
