"""Fallback reasoning levels: thinking-capable models that do not list values."""
from core.WebGui import _reasoning_levels


def _handler_with_thinking(info):
    class H:
        model = "m"
        def GetThinking(self):
            return info
    return H()


def test_values_returned_are_list_of_strings():
    handler = _handler_with_thinking({"supported": True, "values": ["low", "medium"]})
    assert _reasoning_levels(handler) == ["low", "medium"]


def test_supported_model_without_values_gets_fallback_ladder():
    handler = _handler_with_thinking({"supported": True})
    assert _reasoning_levels(handler) == ["low", "medium", "high"]


def test_enabled_thinking_without_values_gets_fallback_ladder():
    handler = _handler_with_thinking({"enabled": True})
    assert _reasoning_levels(handler) == ["low", "medium", "high"]


def test_model_without_thinking_returns_empty():
    handler = _handler_with_thinking({"supported": False})
    assert _reasoning_levels(handler) == []


def test_non_dict_thinking_info_returns_empty():
    handler = _handler_with_thinking(True)
    assert _reasoning_levels(handler) == []


def test_missing_get_thinking_returns_empty():
    class H:
        model = "m"
    assert _reasoning_levels(H()) == []
