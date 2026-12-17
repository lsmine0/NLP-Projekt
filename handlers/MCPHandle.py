"""Menedżer serwerów MCP i rejestracja ich narzędzi w ToolHandle."""

from __future__ import annotations

import json
import math
import re
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from mcp import StdioServerParameters

from core import Logger
from core.ToolPolicy import normalize_risk
from handlers.MCPSchema import exposed_tool_name, sanitize_tool_input_schema
from handlers.MCPRuntime import (
    HTTPServerParameters,
    MCPConfigError,
    MCPConnectionError,
    MCPTimeout,
    MCPRuntime,
    MCPToolError,
)
from handlers.ToolHandle import ToolHandle


DEFAULT_MCP_TIMEOUT = 8.0
DEFAULT_MCP_STARTUP_TIMEOUT = 20.0
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Klucze, które wolno zapisywać przez API (rest zapisywanego wpisu serwera MCP).
# `env`/`headers_env` celowo zostają w pliku: API nigdy nie zwraca wartości secretów.
MCP_SERVER_FIELDS: frozenset[str] = frozenset({
    "transport", "command", "args", "cwd", "env", "url", "headers_env",
    "enabled", "timeout_s", "startup_timeout_s", "risk", "tools",
})


def read_servers_raw(path: str | Path | None) -> dict[str, Any]:
    """Zwraca edytowalną postawę `servers` z pliku konfiguracji MCP.

    Nie waliduje pojedynczych wpisów (roboczym `load_servers_config`);
    brak pliku daje pustą dict, a uszkodzony plik - `MCPConfigError`.
    """

    if path is None:
        return {}
    config_path = Path(path).expanduser()
    if not config_path.is_file():
        return {}
    try:
        raw = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise MCPConfigError(
            f"Nie można wczytać konfiguracji MCP '{config_path}': {exc}"
        ) from exc
    if not isinstance(raw, dict):
        raise MCPConfigError("Konfiguracja MCP musi być obiektem JSON.")
    servers_raw = raw.get("servers", raw.get("mcpServers", {}))
    if not isinstance(servers_raw, dict):
        raise MCPConfigError("Pole 'servers' w konfiguracji MCP musi być obiektem.")
    return {str(key): value for key, value in servers_raw.items() if isinstance(value, dict)}


def write_servers_raw(path: str | Path, servers: dict[str, Any]) -> None:
    """Zapisuje konfigurację MCP (atomowo) w formatem `{"servers": {...}}`."""

    config_path = Path(path).expanduser()
    payload = {"servers": servers}
    text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    tmp_path = config_path.with_suffix(config_path.suffix + ".tmp")
    config_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path.write_text(text, encoding="utf-8")
    os.replace(tmp_path, config_path)


@dataclass(frozen=True)
class MCPServerConfig:
    name: str
    command: str
    args: tuple[str, ...]
    env: dict[str, str] | None
    cwd: str | None
    timeout_s: float
    startup_timeout_s: float
    enabled: bool
    allow_all_tools: bool
    allow_tools: frozenset[str]
    deny_tools: frozenset[str]
    ask_tools: frozenset[str]
    risk: frozenset[str]
    transport: str = "stdio"
    url: str | None = None
    headers: dict[str, str] = field(default_factory=dict, repr=False)


def _expand(value: str) -> str:
    """Rozwija ``${PYTHON}``, ``${PROJECT_ROOT}``, zmienne środowiskowe i ``~``."""

    value = value.replace("${PYTHON}", sys.executable)
    value = value.replace("${PROJECT_ROOT}", str(PROJECT_ROOT))
    return os.path.expandvars(os.path.expanduser(value))


def _as_string_list(value: Any, field: str, server_name: str) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise MCPConfigError(
            f"MCP '{server_name}': pole '{field}' musi być listą napisów."
        )
    return [item.strip() for item in value if item.strip()]


def _parse_tools(raw_tools: Any, server_name: str) -> tuple[
    bool, frozenset[str], frozenset[str], frozenset[str]
]:
    if raw_tools is None:
        raw_tools = {}

    if isinstance(raw_tools, list):
        raw_tools = {"allow": raw_tools}
    if not isinstance(raw_tools, dict):
        raise MCPConfigError(
            f"MCP '{server_name}': pole 'tools' musi być obiektem lub listą."
        )

    allow_raw = raw_tools.get("allow", [])
    allow_all = allow_raw == "*" or (
        isinstance(allow_raw, list) and "*" in allow_raw
    )
    allow_tools = (
        frozenset()
        if allow_all
        else frozenset(_as_string_list(allow_raw, "tools.allow", server_name))
    )
    deny_tools = set(
        _as_string_list(raw_tools.get("deny", []), "tools.deny", server_name)
    )

    ask_tools = _as_string_list(
        raw_tools.get("ask", []), "tools.ask", server_name
    )

    return allow_all, allow_tools, frozenset(deny_tools), frozenset(ask_tools)


def _build_server_config(name: str, server_raw: Any) -> MCPServerConfig:
    """Waliduje jeden wpis serwera MCP; rzuca ``MCPConfigError``."""

    if not isinstance(name, str) or not name.strip():
        raise MCPConfigError("Każdy serwer MCP musi mieć niepustą nazwę.")
    if not isinstance(server_raw, dict):
        raise MCPConfigError(f"MCP '{name}': konfiguracja musi być obiektem.")

    transport = str(server_raw.get("transport", "stdio")).strip().lower()
    if transport not in ("stdio", "http", "streamable-http"):
        raise MCPConfigError(f"MCP '{name}': obsługiwane transporty to stdio i http (Streamable HTTP).")
    transport = "http" if transport == "streamable-http" else transport
    url = None
    headers = {}
    if transport == "http":
        url = server_raw.get("url")
        if not isinstance(url, str):
            raise MCPConfigError(f"MCP '{name}': pole 'url' jest wymagane dla HTTP.")
        try:
            parsed = urlsplit(url)
            port = parsed.port
            valid = (parsed.scheme in ("http", "https") and parsed.hostname
                     and not parsed.username and not parsed.password
                     and not parsed.query and not parsed.fragment
                     and not any(c.isspace() for c in url))
        except ValueError:
            valid = False
        if not valid:
            raise MCPConfigError(f"MCP '{name}': nieprawidłowy URL HTTP(S); dane logowania przekaż przez headers_env.")
        if "headers" in server_raw:
            raise MCPConfigError(f"MCP '{name}': użyj headers_env zamiast jawnych nagłówków.")
        mapping = server_raw.get("headers_env", {})
        if not isinstance(mapping, dict):
            raise MCPConfigError(f"MCP '{name}': headers_env musi być obiektem.")
        for header, variable in mapping.items():
            if (not isinstance(header, str) or not re.fullmatch(r"[!#$%&'*+.^_`|~0-9A-Za-z-]+", header)
                    or header.lower() in {"host", "content-length", "connection", "accept", "content-type", "mcp-session-id", "mcp-protocol-version"}
                    or not isinstance(variable, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", variable)):
                raise MCPConfigError(f"MCP '{name}': nieprawidłowa para w headers_env.")
            value = os.environ.get(variable, "")
            if not value or any(ord(c) < 32 or ord(c) == 127 for c in value):
                raise MCPConfigError(f"MCP '{name}': brak lub nieprawidłowa zmienna nagłówka {variable}.")
            headers[header] = value
        command, args = "", []
    else:
        command_raw = server_raw.get("command")
        if not isinstance(command_raw, str) or not command_raw.strip():
            raise MCPConfigError(f"MCP '{name}': pole 'command' jest wymagane.")
        args = [_expand(arg) for arg in _as_string_list(server_raw.get("args", []), "args", name)]
        command = _expand(command_raw.strip())

    env_raw = server_raw.get("env", {})
    if env_raw is None:
        env_raw = {}
    if not isinstance(env_raw, dict) or not all(
        isinstance(key, str) and isinstance(value, str)
        for key, value in env_raw.items()
    ):
        raise MCPConfigError(
            f"MCP '{name}': pole 'env' musi być obiektem napisów."
        )
    env = {key: _expand(value) for key, value in env_raw.items()} or None

    cwd_raw = server_raw.get("cwd")
    cwd: str | None
    if cwd_raw is None:
        cwd = None
    elif isinstance(cwd_raw, str):
        cwd = _expand(cwd_raw)
    else:
        raise MCPConfigError(f"MCP '{name}': pole 'cwd' musi być napisem.")

    timeout_raw = server_raw.get("timeout_s", DEFAULT_MCP_TIMEOUT)
    if isinstance(timeout_raw, bool) or not isinstance(timeout_raw, (int, float)):
        raise MCPConfigError(
            f"MCP '{name}': pole 'timeout_s' musi być liczbą."
        )
    timeout_s = float(timeout_raw)
    if not math.isfinite(timeout_s) or timeout_s <= 0:
        raise MCPConfigError(
            f"MCP '{name}': pole 'timeout_s' musi być większe od zera."
        )

    startup_timeout_raw = server_raw.get(
        "startup_timeout_s", DEFAULT_MCP_STARTUP_TIMEOUT
    )
    if isinstance(startup_timeout_raw, bool) or not isinstance(
        startup_timeout_raw, (int, float)
    ):
        raise MCPConfigError(
            f"MCP '{name}': pole 'startup_timeout_s' musi być liczbą."
        )
    startup_timeout_s = float(startup_timeout_raw)
    if not math.isfinite(startup_timeout_s) or startup_timeout_s <= 0:
        raise MCPConfigError(
            f"MCP '{name}': pole 'startup_timeout_s' musi być większe od zera."
        )

    enabled_raw = server_raw.get("enabled", True)
    if not isinstance(enabled_raw, bool):
        raise MCPConfigError(f"MCP '{name}': pole 'enabled' musi być bool.")

    allow_all, allow_tools, deny_tools, ask_tools = _parse_tools(
        server_raw.get("tools"), name
    )
    try:
        risk = normalize_risk(server_raw.get("risk", ["external"]))
    except ValueError as exc:
        raise MCPConfigError(f"MCP '{name}': nieprawidłowe etykiety ryzyka: {exc}") from exc

    return MCPServerConfig(
        name=name,
        command=command,
        args=tuple(args),
        env=env,
        cwd=cwd,
        timeout_s=timeout_s,
        startup_timeout_s=startup_timeout_s,
        enabled=enabled_raw,
        allow_all_tools=allow_all,
        allow_tools=allow_tools,
        deny_tools=deny_tools,
        ask_tools=ask_tools,
        risk=risk,
        transport=transport, url=url, headers=headers,
    )


def load_servers_config(path: str | Path | None) -> dict[str, MCPServerConfig]:
    """Wczytuje i waliduje plik ``mcp_servers.json``."""

    if path is None:
        return {}
    config_path = Path(path).expanduser()
    if not config_path.is_file():
        return {}

    try:
        raw = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise MCPConfigError(
            f"Nie można wczytać konfiguracji MCP '{config_path}': {exc}"
        ) from exc

    if not isinstance(raw, dict):
        raise MCPConfigError("Konfiguracja MCP musi być obiektem JSON.")

    servers_raw = raw.get("servers", raw.get("mcpServers", {}))
    if not isinstance(servers_raw, dict):
        raise MCPConfigError("Pole 'servers' w konfiguracji MCP musi być obiektem.")

    servers: dict[str, MCPServerConfig] = {}

    for name, server_raw in servers_raw.items():
        servers[name] = _build_server_config(name, server_raw)

    return servers


def load_servers_config_with_errors(
    path: str | Path | None,
) -> tuple[dict[str, MCPServerConfig], dict[str, str]]:
    """Wczytuje MCP per-server, zwracając błędy walidacji jako mapę nazwa -> message.

    Uszkodzony jeden wpis nie blokuje pozostałych - to zachowanie GUI, które
    musi nadal działać, gdy użytkownik źle edytuje konfigurację.
    """

    if path is None:
        return {}, {}
    try:
        raw = read_servers_raw(path)
    except MCPConfigError as exc:
        return {}, {"": str(exc)}
    servers: dict[str, MCPServerConfig] = {}
    errors: dict[str, str] = {}
    for name, server_raw in raw.items():
        try:
            servers[name] = _build_server_config(name, server_raw)
        except MCPConfigError as exc:
            errors[name] = str(exc)
    return servers, errors


class MCPHandle:
    """Zarządza serwerami MCP i mapuje ich narzędzia na ``ToolHandle``."""

    def __init__(
        self,
        config_path: str | Path | None,
        tool_handle: ToolHandle,
    ) -> None:
        self.config_path = Path(config_path).expanduser() if config_path else None
        self.tool_handle = tool_handle
        self._runtime = MCPRuntime()
        self._servers: dict[str, MCPServerConfig] = {}
        self._params: dict[str, StdioServerParameters | HTTPServerParameters] = {}
        self._tools_by_server: dict[str, list[str]] = {}
        self._remote_tools: dict[str, list[str]] = {}
        self._server_tools: dict[str, list[Any]] = {}
        self._exposed: dict[str, tuple[str, str]] = {}
        self._raw: dict[str, Any] = {}
        self._errors: dict[str, str] = {}
        self._connect_errors: dict[str, str] = {}
        self._lock = threading.RLock()
        self._started = False
        self._needs_reconnect: set[str] = set()

    # ------------------------------------------------------------------
    # Start / close
    # ------------------------------------------------------------------
    def start(self) -> None:
        with self._lock:
            if self._started:
                return
            self._started = True

        try:
            self._raw = read_servers_raw(self.config_path)
        except MCPConfigError as exc:
            Logger.printError(str(exc))
            self._raw = {}
        servers, errors = load_servers_config_with_errors(self.config_path)
        with self._lock:
            self._errors = errors
        if any(errors.values()):
            Logger.printWarning(
                "MCP: nieprawidłowe wpisy konfiguracji: "
                + "; ".join(f"{name}: {message}" for name, message in errors.items() if name)
            )

        self._servers = {
            name: config for name, config in servers.items() if config.enabled
        }
        disabled = [name for name, config in servers.items() if not config.enabled]
        if disabled:
            Logger.printInfo(
                f"MCP: pomijam wyłączone serwery: {', '.join(sorted(disabled))}."
            )

        if not self._servers:
            Logger.printInfo("MCP: brak włączonych serwerów.")
            return

        self._runtime.start()

        with ThreadPoolExecutor(max_workers=min(8, len(self._servers))) as executor:
            futures = {
                executor.submit(self._connect_server, name, config): (name, config)
                for name, config in self._servers.items()
            }
            for future in as_completed(futures):
                name, config = futures[future]
                try:
                    tools = future.result()
                except Exception as exc:
                    Logger.printWarning(f"MCP '{name}' niedostępny: {exc}")
                    continue
                try:
                    self._register_server(name, config, tools)
                except Exception as exc:
                    Logger.printWarning(
                        f"MCP '{name}': nie udało się zarejestrować narzędzi: {exc}"
                    )

        if not self._tools_by_server:
            Logger.printWarning("MCP: żaden serwer nie udostępnił narzędzi.")

    def _connect_server(
        self,
        name: str,
        config: MCPServerConfig,
    ) -> list[Any]:
        if config.transport == "http":
            params = HTTPServerParameters(
                url=config.url, headers=config.headers,
                timeout_s=max(config.timeout_s, config.startup_timeout_s),
            )
        else:
            params = StdioServerParameters(
                command=config.command, args=list(config.args),
                env=config.env, cwd=config.cwd,
            )
        with self._lock:
            self._params[name] = params

        init_result, tools = self._runtime.connect(
            name, params, config.startup_timeout_s
        )
        remote_names = [
            getattr(tool, "name", "") for tool in tools if getattr(tool, "name", "")
        ]
        with self._lock:
            self._remote_tools[name] = remote_names
            self._server_tools[name] = list(tools)
        server_info = getattr(init_result, "server_info", None)
        version = getattr(server_info, "version", None)
        suffix = f" (wersja {version})" if version else ""
        Logger.printInfo(
            f"MCP '{name}': połączono{suffix}, narzędzia: {len(tools)}."
        )
        return tools

    def close(self) -> None:
        with self._lock:
            self._started = False
            self._remove_all_tools()
        self._runtime.close()

    # ------------------------------------------------------------------
    # Rejestracja narzędzi
    # ------------------------------------------------------------------
    def _is_allowed(self, config: MCPServerConfig, tool_name: str) -> bool:
        if "*" in config.deny_tools or tool_name in config.deny_tools:
            return False
        if config.allow_all_tools:
            return True
        return tool_name in config.allow_tools or tool_name in config.ask_tools

    def _existing_exposed_name(self, server_name: str, remote_name: str) -> str | None:
        for exposed, pair in self._exposed.items():
            if pair == (server_name, remote_name):
                return exposed
        return None

    def _register_server(
        self,
        name: str,
        config: MCPServerConfig,
        tools: list[Any],
    ) -> None:
        allowed: list[str] = []
        skipped = 0

        with self._lock:
            for tool in tools:
                remote_name = getattr(tool, "name", None)
                if not isinstance(remote_name, str) or not remote_name:
                    skipped += 1
                    continue
                if not self._is_allowed(config, remote_name):
                    skipped += 1
                    continue

                try:
                    existing_names = set(self._exposed)
                    existing_names.update(
                        tool_schema["function"]["name"]
                        for tool_schema in self.tool_handle.get_tools_list()
                    )
                    exposed = self._existing_exposed_name(
                        name, remote_name
                    ) or exposed_tool_name(
                        name, remote_name, existing_names
                    )
                    schema = sanitize_tool_input_schema(
                        getattr(tool, "input_schema", None)
                    )
                    description = getattr(tool, "description", None) or (
                        f"Narzędzie MCP '{name}/{remote_name}'."
                    )
                    executor = self._make_executor(name, remote_name)

                    self.tool_handle.create_tool_from_schema(
                        name=exposed,
                        description=description,
                        parameters=schema,
                        function=executor,
                        overwrite=True,
                        risk=config.risk,
                        # tools.ask is an explicit per-tool policy; otherwise the
                        # registry's risk policy (external -> ask by default) applies.
                        policy="ask" if remote_name in config.ask_tools else None,
                        source="mcp",
                        server=name,
                        remote_name=remote_name,
                    )
                except Exception as exc:
                    Logger.printWarning(
                        f"MCP '{name}': pomijam narzędzie '{remote_name}': {exc}"
                    )
                    skipped += 1
                    continue

                self._exposed[exposed] = (name, remote_name)
                allowed.append(remote_name)

            self._tools_by_server[name] = allowed

        Logger.printInfo(
            f"MCP '{name}': zarejestrowano {len(allowed)} narzędzi"
            + (f", pominięto {skipped}." if skipped else ".")
        )

    def _make_executor(self, server_name: str, remote_name: str):
        def executor(**kwargs):
            return self.call_tool(server_name, remote_name, kwargs)

        executor.__name__ = f"mcp_{server_name}_{remote_name}"
        return executor

    def _remove_server_tools(self, server_name: str) -> None:
        with self._lock:
            for exposed, (server, _tool) in list(self._exposed.items()):
                if server == server_name:
                    self.tool_handle.delete_tool(exposed)
                    self._exposed.pop(exposed, None)
            self._tools_by_server.pop(server_name, None)

    def _forget_server_state(self, server_name: str) -> None:
        """Usuwa cache zdalnych narzędzi dla usuniętego serwera."""

        with self._lock:
            self._server_tools.pop(server_name, None)
            self._remote_tools.pop(server_name, None)

    def _remove_all_tools(self) -> None:
        with self._lock:
            for exposed in list(self._exposed):
                self.tool_handle.delete_tool(exposed)
            self._exposed.clear()
            self._tools_by_server.clear()

    # ------------------------------------------------------------------
    # Wywołanie narzędzia
    # ------------------------------------------------------------------
    def call_tool(
        self,
        server_name: str,
        remote_name: str,
        arguments: dict[str, Any],
    ) -> dict[str, Any]:
        config = self._servers.get(server_name)
        if config is None:
            raise MCPConnectionError(
                f"Nieznany serwer MCP '{server_name}'."
            )
        if not self._is_allowed(config, remote_name):
            raise MCPToolError(
                f"Narzędzie MCP '{server_name}/{remote_name}' jest zablokowane "
                "przez politykę."
            )

        # Reconnect only before a NEW call. A lost response does not imply
        # that the remote action did not run; replaying it could duplicate writes.
        # (Flaga jest czyszczona w _reconnect(); ponawiamy też, gdy runtime
        # padł bez flagi - np. po crashu procesów serwera.)
        with self._lock:
            needs_reconnect = server_name in self._needs_reconnect
        # is_alive istnieje w prawdziwym MCPRuntime; atrapy w testach mogą go
        # nie mieć, więc sprawdzanie jest obronne (getattr + callable).
        is_alive = getattr(self._runtime, "is_alive", None)
        if needs_reconnect or (callable(is_alive) and not is_alive(server_name)):
            self._reconnect(server_name, config)
        try:
            result = self._runtime.call_tool(
                server_name, remote_name, arguments, config.timeout_s,
            )
            return self._normalize_result(server_name, remote_name, result)
        except (MCPConnectionError, MCPTimeout) as exc:
            with self._lock:
                self._needs_reconnect.add(server_name)
            raise MCPConnectionError(
                f"Połączenie MCP przerwane lub przekroczono limit czasu ({exc}). "
                "Wynik operacji jest nieznany; nie ponawiaj automatycznie "
                "działań zmieniających dane."
            ) from None

    def _reconnect(self, name: str, config: MCPServerConfig) -> None:
        with self._lock:
            params = self._params.get(name)
            if params is None:
                raise MCPConnectionError(
                    f"Brak parametrów połączenia dla serwera MCP '{name}'."
                )
            _init_result, tools = self._runtime.restart(
                name, params, config.startup_timeout_s
            )
            self._remove_server_tools(name)
            self._register_server(name, config, tools)
            self._needs_reconnect.discard(name)

    @staticmethod
    def _normalize_result(
        server_name: str,
        remote_name: str,
        result: Any,
    ) -> dict[str, Any]:
        if getattr(result, "result_type", "complete") == "input_required":
            raise MCPToolError(
                f"Narzędzie MCP '{server_name}/{remote_name}' wymaga dodatkowego "
                "wejścia od klienta, co nie jest jeszcze obsługiwane."
            )

        text_parts: list[str] = []
        attachments: list[dict[str, Any]] = []

        for block in getattr(result, "content", None) or []:
            block_type = getattr(block, "type", "")
            if block_type == "text":
                text = getattr(block, "text", "")
                if text:
                    text_parts.append(text)
            elif block_type in ("image", "audio"):
                attachments.append(
                    {
                        "type": block_type,
                        "mime_type": getattr(block, "mime_type", None),
                        "data_chars": len(getattr(block, "data", "") or ""),
                    }
                )
            elif block_type == "resource_link":
                attachments.append(
                    {
                        "type": "resource_link",
                        "name": getattr(block, "name", None),
                        "uri": getattr(block, "uri", None),
                        "mime_type": getattr(block, "mime_type", None),
                        "size": getattr(block, "size", None),
                    }
                )
            elif block_type == "resource":
                resource = getattr(block, "resource", None)
                text = getattr(resource, "text", None)
                if isinstance(text, str):
                    text_parts.append(text)
                else:
                    attachments.append(
                        {
                            "type": "resource",
                            "uri": getattr(resource, "uri", None),
                            "mime_type": getattr(resource, "mime_type", None),
                            "blob_chars": len(getattr(resource, "blob", "") or ""),
                        }
                    )

        payload: dict[str, Any] = {}
        if text_parts:
            payload["text"] = "\n".join(text_parts)

        structured = getattr(result, "structured_content", None)
        if structured is not None:
            payload["structured"] = structured

        if attachments:
            payload["attachments"] = attachments

        if not payload:
            payload["text"] = ""

        if getattr(result, "is_error", False):
            message = payload.get("text") or (
                f"Narzędzie MCP '{server_name}/{remote_name}' zwróciło błąd."
            )
            raise MCPToolError(message)

        return payload

    # ------------------------------------------------------------------
    # Diagnostyka
    # ------------------------------------------------------------------
    def status(self) -> list[dict[str, Any]]:
        """Włączone (live) serwery MCP i ich stan połączenia."""

        with self._lock:
            return [
                {
                    "name": name,
                    "enabled": config.enabled,
                    "transport": config.transport,
                    "connected": self._runtime.is_alive(name),
                    "tools": list(self._tools_by_server.get(name, [])),
                    "tool_count": len(self._tools_by_server.get(name, [])),
                    "risk": list(config.risk),
                    "ask": list(config.ask_tools),
                }
                for name, config in self._servers.items()
            ]

    def config_status(self) -> list[dict[str, Any]]:
        """Kartoteka wszystkich serwerów z pliku: również wyłączone i błędne."""

        servers, errors = load_servers_config_with_errors(self.config_path)
        with self._lock:
            self._errors = errors
            connect_errors = dict(self._connect_errors)
            rows: list[dict[str, Any]] = []
            for name, config in servers.items():
                rows.append({
                    "name": name,
                    "enabled": config.enabled,
                    "transport": config.transport,
                    "connected": self._runtime.is_alive(name),
                    "tools": list(self._tools_by_server.get(name, [])),
                    "tool_count": len(self._tools_by_server.get(name, [])),
                    "risk": list(config.risk),
                    "ask": list(config.ask_tools),
                    "allow": [] if config.allow_all_tools else sorted(config.allow_tools),
                    "allow_all_tools": config.allow_all_tools,
                    "deny": sorted(config.deny_tools),
                    "timeout_s": config.timeout_s,
                    "startup_timeout_s": config.startup_timeout_s,
                    "command": config.command or "",
                    "args": list(config.args),
                    "url": config.url or "",
                    "cwd": config.cwd or "",
                    "env_keys": sorted((config.env or {}).keys()),
                    "header_keys": sorted(config.headers.keys()),
                    "remote_tools": list(self._remote_tools.get(name, [])),
                    "error": errors.get(name) or connect_errors.get(name) or "",
                })
            for name, message in errors.items():
                if not name or name in servers:
                    continue
                rows.append({
                    "name": name,
                    "enabled": False,
                    "transport": "",
                    "connected": False,
                    "tools": [],
                    "tool_count": 0,
                    "risk": [],
                    "ask": [],
                    "allow": [],
                    "allow_all_tools": False,
                    "deny": [],
                    "timeout_s": DEFAULT_MCP_TIMEOUT,
                    "startup_timeout_s": DEFAULT_MCP_STARTUP_TIMEOUT,
                    "command": "",
                    "args": [],
                    "url": "",
                    "cwd": "",
                    "env_keys": [],
                    "header_keys": [],
                    "remote_tools": [],
                    "error": message,
                })
            return rows

    def file_error(self) -> str:
        """Czytelny blad levelu pliku (np. uszkodzony JSON), pustý gdy OK."""

        _servers, errors = load_servers_config_with_errors(self.config_path)
        return errors.get("", "")

    def config_summary(self) -> dict[str, Any]:
        """Metainformacje o pliku konfiguracji MCP (decyzje UI)."""

        path = self.config_path
        from_env = bool(os.environ.get("NLP_MCP_CONFIG"))
        return {
            "path": str(path) if path else "",
            "exists": bool(path and Path(path).is_file()),
            "writable": bool(path and (Path(path).is_file() or Path(path).parent.is_dir())),
            "editable": bool(path),
            "source": "NLP_MCP_CONFIG" if from_env else "data/mcp_servers.json",
        }

    # ------------------------------------------------------------------
    # Edycja konfiguracji (GUI: zakładka "MCP / Tools")
    # ------------------------------------------------------------------
    def read_entry(self, name: str) -> dict[str, Any]:
        """Zwraca edytowalny wpis serwera z pliku (wartości secretów zamaskowane)."""

        raw = read_servers_raw(self.config_path)
        entry = raw.get(name)
        if entry is None:
            raise MCPConfigError(f"Nie znaleziono serwera MCP '{name}'.")
        return self._mask_secrets(dict(entry))

    @staticmethod
    def _mask_secrets(entry: dict[str, Any]) -> dict[str, Any]:
        """Zachowuje klucze `env`/`headers_env`, ale nie ujawnia wartości przez API."""

        for key in ("env", "headers_env"):
            mapping = entry.get(key)
            if isinstance(mapping, dict):
                entry[key] = {str(k): "" for k in mapping}
        return entry

    def _write_config(self, servers: dict[str, Any]) -> None:
        write_servers_raw(self.config_path, servers)
        with self._lock:
            self._raw = servers

    def upsert_server(
        self,
        name: str,
        entry: dict[str, Any],
        *,
        connect: bool = True,
    ) -> dict[str, Any]:
        """Zapisuje (tworzy lub aktualizuje) wpis serwera MCP i (re)konfiguruje polaczenie.

        Najpierw waliduje wpis - nie zapisujemy niekompletnych zmian. Wpis
        `env`/`headers_env` jest zachowany, gdy przychodzi pusty dict, żeby
        edycja w GUI nie zatarła wartości zmiennych środowiskowych.
        """

        if not isinstance(name, str) or not name.strip():
            raise MCPConfigError("Każdy serwer MCP musi mieć niepustą nazwę.")
        name = name.strip()
        if not isinstance(entry, dict):
            raise MCPConfigError("Konfiguracja serwera MCP musi być obiektem JSON.")
        unknown = sorted(set(entry) - MCP_SERVER_FIELDS)
        if unknown:
            raise MCPConfigError(
                "Nieznane pola konfiguracji MCP: " + ", ".join(unknown)
            )

        raw = read_servers_raw(self.config_path)
        previous = dict(raw.get(name) or {})
        merged = dict(previous)
        for key, value in entry.items():
            if key in ("env", "headers_env") and value in ({}, None, "") and previous.get(key):
                # pusta mapa = "nie zmieniam" (GUI wysyła tylko edytowane pola)
                continue
            merged[key] = value
        # Serializujemy tylko znane pola, żeby nie przenosić śmieci z pliku.
        cleaned = {key: value for key, value in merged.items() if key in MCP_SERVER_FIELDS}
        _build_server_config(name, cleaned)  # walidacja: rzuca MCPConfigError przy błędach
        raw[name] = cleaned
        self._write_config(raw)

        if connect:
            self._apply_server(name, cleaned)
        return self._mask_secrets(cleaned)

    def remove_server(self, name: str) -> bool:
        """Usuwa wpis z pliku i odregisteruje jego narzędzia."""

        raw = read_servers_raw(self.config_path)
        if name not in raw:
            return False
        del raw[name]
        self._write_config(raw)
        with self._lock:
            self._servers.pop(name, None)
            self._params.pop(name, None)
            self._errors.pop(name, None)
            self._needs_reconnect.discard(name)
            self._remove_server_tools(name)
            self._server_tools.pop(name, None)
            self._remote_tools.pop(name, None)
        try:
            self._runtime.stop(name)
        except Exception as exc:
            Logger.printWarning(f"MCP '{name}': przerwanie połączenia: {exc}")
        return True

    def set_enabled(self, name: str, enabled: bool) -> dict[str, Any]:
        """Włącza/wyłącza serwer (zapis w pliku) i natychmiast (od)łączuje."""

        raw = read_servers_raw(self.config_path)
        entry = raw.get(name)
        if entry is None:
            raise MCPConfigError(f"Nie znaleziono serwera MCP '{name}'.")
        updated = dict(entry, enabled=bool(enabled))
        _build_server_config(name, updated)
        raw[name] = updated
        self._write_config(raw)
        self._apply_server(name, updated)
        return updated

    def set_tool_policy(
        self,
        server_name: str,
        remote_tool: str,
        *,
        allow: bool = False,
        deny: bool = False,
        ask: bool = False,
    ) -> dict[str, Any]:
        """Przesuwa zdalne narzędzie między bucketami allow/deny/ask w pliku."""

        flags = {"allow": allow, "deny": deny, "ask": ask}
        selected = [key for key, value in flags.items() if value]
        if len(selected) != 1:
            raise MCPConfigError(
                "Dokładnie jedna z allow/deny/ask musi być true (bucket polityki)."
            )
        bucket = selected[0]
        remote_tool = str(remote_tool or "").strip()
        if not remote_tool:
            raise MCPConfigError("Nazwa narzędzia MCP nie może być pusta.")

        entry = self._entry_for(server_name)
        tools_raw = entry.get("tools") or {}
        if isinstance(tools_raw, list):
            tools_raw = {"allow": list(tools_raw)}
        if not isinstance(tools_raw, dict):
            raise MCPConfigError(
                f"MCP '{server_name}': pole 'tools' musi być obiektem lub listą."
            )
        lists = {
            key: [str(item) for item in (tools_raw.get(key) or []) if str(item).strip()]
            for key in ("allow", "deny", "ask")
        }
        wildcard = [key for key, items in lists.items() if "*" in items]
        if wildcard and wildcard[0] != "allow":
            raise MCPConfigError(
                f"MCP '{server_name}': '*' jest dozwolony tylko w tools.allow."
            )
        for key in ("deny", "ask"):
            lists[key] = [item for item in lists[key] if item != remote_tool]
        if bucket == "allow":
            if remote_tool not in lists["allow"] and "*" not in lists["allow"]:
                lists["allow"].append(remote_tool)
        else:
            lists["allow"] = [item for item in lists["allow"] if item != remote_tool]
            if bucket == "ask":
                lists["deny"] = [item for item in lists["deny"] if item != remote_tool]
            lists[bucket].append(remote_tool)
        entry["tools"] = {key: lists[key] for key in ("allow", "deny", "ask") if lists[key]}

        raw = read_servers_raw(self.config_path)
        raw[server_name] = entry
        self._write_config(raw)
        self._apply_server(server_name, entry)
        return entry

    def _entry_for(self, name: str) -> dict[str, Any]:
        raw = read_servers_raw(self.config_path)
        entry = raw.get(name)
        if entry is None:
            raise MCPConfigError(f"Nie znaleziono serwera MCP '{name}'.")
        return dict(entry)

    def _apply_server(self, name: str, entry: dict[str, Any]) -> None:
        """Konfiguruje stan jednego serwera (polaczenie/narzędzia) po zmianie w pliku."""

        try:
            config = _build_server_config(name, entry)
        except MCPConfigError as exc:
            with self._lock:
                self._errors[name] = str(exc)
                self._servers.pop(name, None)
                self._params.pop(name, None)
                self._remove_server_tools(name)
            self._runtime.stop(name)
            Logger.printWarning(f"MCP '{name}': nieprawidłowa konfiguracja: {exc}")
            return

        with self._lock:
            self._errors.pop(name, None)
            self._connect_errors.pop(name, None)
            was_enabled = name in self._servers
            self._servers[name] = config

        if not config.enabled:
            if was_enabled:
                with self._lock:
                    self._remove_server_tools(name)
                    self._params.pop(name, None)
                self._runtime.stop(name)
                Logger.printInfo(f"MCP '{name}': serwer wyłączony.")
            return

        # Zmiana konfiguracji = nowy transport. Stare połączenie (poprzednych
        # parametrów/narzędzi) musi zamknąć się przed ponownym connect.
        if self._runtime.is_alive(name):
            self._runtime.stop(name)
        try:
            self._runtime.start()
        except MCPConnectionError as exc:
            Logger.printWarning(f"MCP '{name}': nie udało się uruchomić runtimeu: {exc}")
            with self._lock:
                self._connect_errors[name] = str(exc)
            return
        try:
            tools = self._connect_server(name, config)
        except Exception as exc:
            Logger.printWarning(f"MCP '{name}': nie udało się połączyć: {exc}")
            with self._lock:
                self._connect_errors[name] = str(exc)
            return
        with self._lock:
            self._remove_server_tools(name)
        self._register_server(name, config, tools)
        Logger.printInfo(f"MCP '{name}': konfiguracja zastosowana.")

    def reload(self) -> dict[str, Any]:
        """Ponownie wczytuje plik i (re)konfiguruje wszystkie serwery."""

        servers, errors = load_servers_config_with_errors(self.config_path)
        try:
            raw = read_servers_raw(self.config_path)
        except MCPConfigError:
            raw = {}
        with self._lock:
            self._raw = raw
            self._errors = errors
            self._servers = {
                name: config for name, config in servers.items() if config.enabled
            }
            for name in list(self._tools_by_server):
                if name not in self._servers:
                    self._remove_server_tools(name)
                    self._runtime.stop(name)
        started: list[str] = []
        failed: dict[str, str] = {}
        for name, config in self._servers.items():
            try:
                if self._runtime.is_alive(name):
                    self._runtime.stop(name)
                self._runtime.start()
                tools = self._connect_server(name, config)
                with self._lock:
                    self._remove_server_tools(name)
                self._register_server(name, config, tools)
                started.append(name)
            except Exception as exc:
                failed[name] = str(exc)
                Logger.printWarning(f"MCP '{name}': reload nieudany: {exc}")
                with self._lock:
                    self._connect_errors[name] = str(exc)
        return {"ok": True, "started": started, "failed": failed, "errors": errors}

