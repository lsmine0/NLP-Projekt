"""Small structural contract matching the methods consumed by AgentFlow."""
from typing import Any, Iterable, Mapping, Protocol
from core.RuntimeConfig import RuntimeConfig
from handlers.ToolHandle import ToolHandle


def get_model_names(models: Any) -> list[str]:
    """Normalize the return value of `GetModels()` into a list of names.

    Ollama and llama-server (and test fakes) may return any of:
      - an OpenAI-compatible page object with `.data` (SyncPage)
      - a plain list of model objects (`.id` or `.name`)
      - a dict with `.data`/`.models`/`.items`
      - a plain list of dicts (`{"id": ...}` or `{"name": ...}`)
      - a plain list of strings
    Non-unique and empty names are skipped; order is preserved.
    """
    if models is None:
        return []
    if isinstance(models, str):
        return [models.strip()] if models.strip() else []
    if isinstance(models, Mapping):
        for key in ("data", "models", "items", "entries"):
            if key in models:
                return get_model_names(models[key])
        return []
    data = getattr(models, "data", models)
    if not isinstance(data, Iterable):
        try:
            data = list(data)
        except TypeError:
            return []
    names: list[str] = []
    for item in data:
        if isinstance(item, str):
            name = item
        elif isinstance(item, Mapping):
            name = item.get("id") or item.get("name")
        else:
            name = getattr(item, "id", None) or getattr(item, "name", None)
        name = str(name or "").strip()
        if name and name not in names:
            names.append(name)
    return names


class ModelProvider(Protocol):
    model: str | None
    base_url: str
    ToolsHandle: ToolHandle | None
    def GetModels(self) -> Any: ...
    def SetModel(self, name: str) -> bool: ...
    def GetNumCtx(self) -> int: ...
    def EnsureContextBudget(self, messages, **kwargs) -> Any: ...
    def Chat(self, messages, **kwargs) -> Any: ...
    def ChatStream(self, messages, **kwargs) -> Any: ...
    def ChatNoTools(self, messages, **kwargs) -> Any: ...
    def close(self) -> None: ...


def create_provider(config: RuntimeConfig, tools: ToolHandle) -> ModelProvider:
    # Lazy import: fake providers do not require the OpenAI SDK.
    from handlers.OllamaHandle import OllamaHandler
    return OllamaHandler(base_url=config.endpoint, key=config.api_key,
                         tool_handle=tools, request_timeout=config.request_timeout)
