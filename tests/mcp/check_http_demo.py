"""Read-only smoke test of the local echo/add demo, without an LLM.

Start mcp_http_server.py first, then run this file from the repository root.
Only the fixed local demo and the two harmless tools are called.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from handlers.MCPHandle import MCPHandle
from handlers.ToolHandle import ToolHandle


def main():
    tools = ToolHandle()
    handle = MCPHandle(ROOT / "config/mcp_http.example.json", tools)
    results = []
    try:
        handle.start()
        # Explicit test-only approval of local echo/add; normal agent policy
        # remains ask, tested through the real InteractionBroker separately.
        for name, arguments, expected in (
            ("echo", {"text": "HTTP działa"}, "HTTP działa"),
            ("add", {"a": 19, "b": 23}, "42"),
        ):
            started = time.perf_counter()
            try:
                response = handle.call_tool("http_demo", name, arguments)
                passed = expected in json.dumps(response, ensure_ascii=False)
                results.append({"tool": name, "passed": passed, "response": response,
                                "total_seconds": round(time.perf_counter() - started, 6)})
            except Exception as exc:
                results.append({"tool": name, "passed": False, "error": str(exc),
                                "total_seconds": round(time.perf_counter() - started, 6)})
        report = {"verification": "real_local_http_without_llm", "model": None,
                  "status": handle.status(), "results": results,
                  "passed": all(item["passed"] for item in results)}
    finally:
        handle.close()
    destination = ROOT / "reports/mcp_http_demo.json"
    destination.parent.mkdir(exist_ok=True)
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for result in results:
        print(f"{result['tool']}: {'OK' if result['passed'] else 'BŁĄD'}")
    print(f"Raport: {destination}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
