"""Client wrapper for the ticket tool: auth, timeout, retry and failure handling."""
import asyncio
import os
import sys
import time
import uuid
from collections.abc import Callable
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

ROOT = Path(__file__).resolve().parent.parent


class ToolError(Exception):
    """The tool could not complete the request."""


async def _call(summary: str, request_id: str, token: str) -> str:
    params = StdioServerParameters(
        command=sys.executable, args=["-m", "app.mcp_server"], cwd=str(ROOT),
        env={**os.environ, "TICKET_TOKEN": os.environ.get("TICKET_TOKEN", "")},
    )
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            result = await session.call_tool(
                "create_ticket", {"summary": summary, "request_id": request_id, "token": token})
    if result.isError:
        raise ToolError(result.content[0].text)  # rejected by the server: do not retry
    return result.content[0].text


def mcp_call(summary: str, request_id: str, token: str) -> str:
    try:
        return asyncio.run(asyncio.wait_for(_call(summary, request_id, token), timeout=20))
    except (ToolError, TimeoutError, asyncio.TimeoutError):
        raise
    except Exception as error:  # server crash or broken pipe, possibly in an ExceptionGroup
        raise ConnectionError(str(error)) from error


def create_ticket(summary: str, call: Callable[[str, str, str], str] = mcp_call,
                  attempts: int = 3, delay: float = 0.5) -> str:
    token = os.environ.get("TICKET_TOKEN")
    if not token:
        raise ToolError("TICKET_TOKEN is not set")
    request_id = uuid.uuid4().hex  # reused on retry to avoid duplicate tickets
    for attempt in range(attempts):
        try:
            return call(summary, request_id, token)
        except (TimeoutError, asyncio.TimeoutError, ConnectionError) as error:
            if attempt == attempts - 1:
                raise ToolError(f"ticket service unavailable: {error}") from error
            time.sleep(delay * 2 ** attempt)
    raise ToolError("attempts must be at least 1")
