"""Local demo/test server, no external account or model required.

    python tests/mcp/mcp_http_server.py --port 8765
"""
from __future__ import annotations

import argparse
import asyncio
import os
from pathlib import Path

import uvicorn
from mcp.server.mcpserver import MCPServer
from starlette.responses import Response

server = MCPServer("http-demo")


@server.tool()
def echo(text: str) -> str:
    """Zwraca przekazany tekst przez HTTP."""
    return text


@server.tool()
def add(a: int, b: int) -> int:
    """Dodaje dwie liczby."""
    return a + b


@server.tool()
async def slow(seconds: float = 1.0) -> str:
    """Pomocniczy test limitu czasu."""
    await asyncio.sleep(seconds)
    return "done"


@server.tool()
def record_and_disconnect() -> str:
    """Zapisuje próbę i kończy proces przed odesłaniem odpowiedzi (tylko test)."""
    counter = os.environ.get("MCP_TEST_COUNTER")
    if not counter:
        raise ValueError("Narzędzie dostępne tylko w teście z MCP_TEST_COUNTER.")
    with Path(counter).open("a", encoding="utf-8") as stream:
        stream.write("executed\n")
        stream.flush()
        os.fsync(stream.fileno())
    os._exit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--json-response", action="store_true")
    args = parser.parse_args()
    app = server.streamable_http_app(json_response=args.json_response)
    expected = os.environ.get("MCP_DEMO_AUTH")

    mcp_app = app

    async def authenticated_app(scope, receive, send):
        if scope["type"] == "http" and expected:
            headers = dict(scope.get("headers", []))
            if headers.get(b"authorization", b"").decode("latin-1") != expected:
                await Response("Unauthorized", status_code=401)(scope, receive, send)
                return
        await mcp_app(scope, receive, send)

    uvicorn.run(authenticated_app, host="127.0.0.1", port=args.port, log_level="warning")
