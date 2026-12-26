"""MCP server exposing a mock ticketing system."""
import os

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("tickets")
TICKETS: dict[str, str] = {}


@mcp.tool()
def create_ticket(summary: str, request_id: str, token: str) -> str:
    """Create a ticket. The same request_id always returns the same ticket."""
    expected = os.environ.get("TICKET_TOKEN")
    if not expected or token != expected:
        raise ValueError("unauthorized")
    TICKETS.setdefault(request_id, f"TKT-{request_id[:8]}")
    return TICKETS[request_id]


if __name__ == "__main__":
    mcp.run()
