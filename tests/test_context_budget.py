import json
import pytest
from types import SimpleNamespace as NS

from core.AgentFlow import AgentFlow, _extract_literal_search_path, _extract_literal_search_query, _is_file_content_search_request
from core.ChatStore import DEFAULT_SYSTEM_PROMPT
from core.PromptBuilder import build_system_prompt, build_tool_prompt
from handlers.OllamaHandle import OllamaHandler
from handlers.ToolHandle import ToolHandle
from tools.ToolBuilder import build_tools


class ContextProvider:
    def __init__(self, tools, num_ctx=4096):
        self.ToolsHandle = tools
        self.model = "test"
        self.base_url = "http://fake/v1"
        self.num_ctx = num_ctx
        self.chat_calls = []
        self.stream_calls = []

    def GetNumCtx(self):
        return self.num_ctx

    def EnsureContextBudget(self, *args, **kwargs):
        return None

    def Chat(self, *args, **kwargs):
        self.chat_calls.append(kwargs)
        return NS(choices=[NS(message=NS(content="ok", tool_calls=None))])

    def ChatStream(self, *args, **kwargs):
        self.stream_calls.append(kwargs)
        yield NS(choices=[NS(delta=NS(content="ok", tool_calls=None, reasoning=None, reasoning_content=None))])

    def close(self):
        pass


def test_small_context_reserve_does_not_exceed_window():
    tools = ToolHandle()
    agent = AgentFlow(provider=ContextProvider(tools, 4096), tool_handle=tools)
    agent.RefreshModelContext()
    assert agent.num_ctx == 4096
    assert 256 <= agent.reserve_tokens <= 1024
    assert agent.max_context_tokens >= 2048


def test_compact_tool_schemas_fit_small_context():
    tools = build_tools(workspace_dir=".")
    handler = OllamaHandler(tool_handle=tools)
    full = tools.get_tools_list()
    compact = handler._CompactTools(full)

    full_tokens = len(json.dumps(full, ensure_ascii=False)) // 4
    compact_tokens = len(json.dumps(compact, ensure_ascii=False)) // 4
    assert compact_tokens < full_tokens
    # 42 tools with 18 peripherals need a slightly larger compact schema budget.
    assert compact_tokens < 3000
    assert all(len(item["function"]["description"]) <= 81 for item in compact)
    for item in compact:
        for schema in item["function"]["parameters"].get("properties", {}).values():
            assert "description" not in schema


def test_system_prompt_does_not_duplicate_tool_catalogue():
    """Katalog opisów jest wyłącznie w schemie tools, nie w promptcie systemowym."""
    tools = build_tools(workspace_dir=".")
    tool_prompt = build_tool_prompt(tools, {})
    system_prompt = build_system_prompt(DEFAULT_SYSTEM_PROMPT, tool_prompt, {})

    for item in tools.get_tools_list():
        function = item["function"]
        if function["name"] == "list_tools":
            continue  # prompt wspomina tylko samo meta-narzędzie po nazwie
        assert function["description"][:40] not in system_prompt
    # Stały kontekst (Mermaid + data/hora + list_tools + zasady) musi mieścić się
    # w oknie 4096 razem ze zwartą schemą narzędzi (<2500 tokenów).
    assert len(system_prompt) < 3000
    assert "Aktualna data i hora:" in system_prompt


def test_search_prompt_scopes_workspace_and_grounded_results(tmp_path):
    tools = build_tools(workspace_dir=tmp_path)

    prompt = build_tool_prompt(tools, {})

    assert str(tmp_path.resolve()) in prompt
    assert "`search_in_files`" in prompt
    assert "fakty o kodzie/konfiguracji" in prompt
    assert "podaną ścieżkę" in prompt
    assert "nie wymyślaj treści" in prompt


def test_literal_search_identifies_quoted_path_and_explicit_drive(tmp_path):
    path = tmp_path / "directory with spaces" / "note.txt"
    prompt = f'Znajdź w pliku "{path}" tekst "needle"'
    assert _extract_literal_search_query(prompt) == "needle"
    assert _extract_literal_search_path(prompt, "needle") == str(path)
    drive_prompt = "Znajdź `needle` na dysku C:"
    assert _is_file_content_search_request(drive_prompt)
    assert _extract_literal_search_path(drive_prompt, "needle") == "C:\\"
    with pytest.raises(ValueError, match="cudzysłów"):
        _extract_literal_search_path(
            r"Znajdź `needle` w C:\Users\John Doe\file.txt", "needle"
        )


def test_interrupted_search_result_is_not_reported_as_complete():
    raw = json.dumps({
        "success": True,
        "result": {
            "matches": [], "searched_files_count": 1,
            "skipped_files_count": 0, "truncated": True,
        },
    })
    assert "nie zostało ukończone" in AgentFlow._FormatLiteralSearchResult(raw, "needle")
    assert not AgentFlow._SearchResultHasNoMatches(raw)


def test_search_result_preserves_windows_paths_in_markdown():
    path = r"C:\Users\Simon\.copilot\my_folder\test`file.txt"
    raw = json.dumps({
        "success": True,
        "result": {
            "matches": [{"path": path, "line_number": 3, "line": "needle"}],
        },
    })
    answer = AgentFlow._FormatLiteralSearchResult(raw, "needle")
    assert f"`` {path}:3 ``" in answer


def test_search_error_preserves_windows_path_in_markdown():
    error = r"File not found: C:\Users\Simon\.copilot\my_folder\missing`file.txt"
    raw = json.dumps({
        "success": False,
        "error": error,
    })
    answer = AgentFlow._FormatLiteralSearchResult(raw, "needle")
    assert f"`` {error} ``" in answer


def test_search_without_explicit_literal_forces_search_tool_on_first_call():
    tools = build_tools(workspace_dir=".")
    provider = ContextProvider(tools)
    agent = AgentFlow(provider=provider, tool_handle=tools)

    assert agent.Run("Znajdź frazę dotyczącą domyślnego limitu w plikach projektu") == "ok"

    assert provider.chat_calls[0]["tool_choice"] == {
        "type": "function",
        "function": {"name": "search_in_files"},
    }
    assert [
        tool["function"]["name"] for tool in provider.chat_calls[0]["tools"]
    ] == ["search_in_files"]
    assert provider.chat_calls[0]["thinking"] is False


def test_filename_search_does_not_force_content_search():
    for prompt in ("Znajdź plik testAgentFlow.py", "Znajdź plik `testAgentFlow.py`"):
        tools = build_tools(workspace_dir=".")
        provider = ContextProvider(tools)
        agent = AgentFlow(provider=provider, tool_handle=tools)

        assert agent.Run(prompt) == "ok"

        assert "tool_choice" not in provider.chat_calls[0]


def test_project_fact_questions_force_content_search():
    prompts = (
        "Która zmienna ustawia maksymalną liczbę tokenów odpowiedzi?",
        "Jak ustawić limit czasu oczekiwania na narzędzie?",
        "Jak dodać dodatkowy katalog dozwolony do zapisu?",
        "Jak wyszukiwanie tekstowe pokazuje miejsce znalezienia dopasowania?",
        "W którym miejscu konfiguracji ustawia się timeout narzędzia?",
    )

    for prompt in prompts:
        tools = build_tools(workspace_dir=".")
        provider = ContextProvider(tools)
        agent = AgentFlow(provider=provider, tool_handle=tools)

        assert agent.Run(prompt) == "ok"
        assert provider.chat_calls[0]["tool_choice"] == {
            "type": "function",
            "function": {"name": "search_in_files"},
        }
        assert [
            tool["function"]["name"] for tool in provider.chat_calls[0]["tools"]
        ] == ["search_in_files"]


def test_unrelated_question_does_not_force_content_search():
    tools = build_tools(workspace_dir=".")
    provider = ContextProvider(tools)
    agent = AgentFlow(provider=provider, tool_handle=tools)

    assert agent.Run("Jaka będzie jutro pogoda?") == "ok"

    assert "tool_choice" not in provider.chat_calls[0]


def test_literal_identifier_search_runs_without_model_selection(tmp_path):
    readme = tmp_path / "README.md"
    readme.write_text(
        "NLP_OUTSIDE_READ_POLICY=ask (default)\n",
        encoding="utf-8",
    )
    tools = build_tools(workspace_dir=tmp_path)
    provider = ContextProvider(tools)
    agent = AgentFlow(provider=provider, tool_handle=tools)

    answer = agent.Run(
        "Wskaż w README domyślną wartość NLP_OUTSIDE_READ_POLICY"
    )

    assert f"- ` {readme.resolve()}:1 `\n  NLP_OUTSIDE_READ_POLICY=ask (default)" in answer
    assert provider.chat_calls == []


def test_search_without_explicit_literal_forces_search_tool_on_first_stream_call():
    tools = build_tools(workspace_dir=".")
    provider = ContextProvider(tools)
    agent = AgentFlow(provider=provider, tool_handle=tools)

    assert "".join(agent.RunStream("Przeszukaj pliki tekstowe projektu pod kątem unikalnego wyrażenia")) == "ok"

    assert provider.stream_calls[0]["tool_choice"] == {
        "type": "function",
        "function": {"name": "search_in_files"},
    }
    assert [
        tool["function"]["name"] for tool in provider.stream_calls[0]["tools"]
    ] == ["search_in_files"]
    assert provider.stream_calls[0]["thinking"] is False


def test_search_tool_request_overrides_model_thinking_mode():
    tools = build_tools(workspace_dir=".")
    handler = OllamaHandler(tool_handle=tools)
    handler.model = "test"
    handler.thinking = "high"

    _, extra_body, kwargs = handler._Prepare(
        {"thinking": False, "tool_choice": {"type": "function"}}
    )

    assert extra_body == {"think": False, "reasoning_effort": "none"}
    assert "thinking" not in kwargs
    assert kwargs["tool_choice"] == {"type": "function"}


def test_provider_preserves_explicit_search_tool_filter():
    tools = build_tools(workspace_dir=".")
    handler = OllamaHandler(tool_handle=tools)
    handler.model = "test"
    search_tool = next(
        item for item in tools.get_tools_list()
        if item["function"]["name"] == "search_in_files"
    )

    _, _, kwargs = handler._Prepare({"tools": [search_tool]})

    assert [item["function"]["name"] for item in kwargs["tools"]] == ["search_in_files"]


def test_missing_relative_search_path_reports_error(tmp_path):
    tools = build_tools(workspace_dir=tmp_path)
    provider = ContextProvider(tools)
    agent = AgentFlow(provider=provider, tool_handle=tools)
    call = {
        "name": "search_in_files",
        "args": {"path": "README", "text": "needle"},
    }

    result = json.loads(tools.execute_tool(call["name"], call["args"]))
    assert result["success"] is False
    assert "README" in result["error"]


def test_literal_search_returns_exact_tool_matches_without_model_rewrite(tmp_path):
    source = tmp_path / "note.txt"
    source.write_text("needle lives here\n", encoding="utf-8")
    tools = build_tools(workspace_dir=tmp_path)
    provider = ContextProvider(tools)
    agent = AgentFlow(provider=provider, tool_handle=tools)

    answer = agent.Run("Znajdź w projekcie dokładny tekst `needle`")

    assert f"- ` {source.resolve()}:1 `\n  needle lives here" in answer
    assert provider.chat_calls == []
    assert agent._total_tool_calls_count == 1


def test_natural_question_retries_with_literal_terms_after_no_matches(tmp_path):
    source = tmp_path / "README.md"
    source.write_text("NLP_MAX_RESPONSE_TOKENS=0\n", encoding="utf-8")
    tools = build_tools(workspace_dir=tmp_path)

    class SearchQueryProvider(ContextProvider):
        def Chat(self, *args, **kwargs):
            self.chat_calls.append(kwargs)
            arguments = json.dumps({
                "text": "maksymalna liczba tokenów odpowiedzi",
            })
            tool_call = NS(
                id="call-search",
                type="function",
                function=NS(
                    name="search_in_files",
                    arguments=arguments,
                ),
            )
            call_payload = {
                "id": "call-search",
                "type": "function",
                "function": {
                    "name": "search_in_files",
                    "arguments": arguments,
                },
            }
            message = NS(
                content=None,
                tool_calls=[tool_call],
                reasoning_content=None,
                model_dump=lambda exclude_none=True: {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [call_payload],
                },
            )
            return NS(choices=[NS(message=message)])

    provider = SearchQueryProvider(tools)
    agent = AgentFlow(provider=provider, tool_handle=tools)

    answer = agent.Run(
        "Która zmienna ustawia maksymalną liczbę tokenów odpowiedzi?"
    )

    assert f"- ` {source.resolve()}:1 `\n  NLP_MAX_RESPONSE_TOKENS=0" in answer
    assert agent._last_search_query == "token"
    assert agent._total_tool_calls_count > 1


def test_literal_search_stream_returns_exact_tool_matches(tmp_path):
    source = tmp_path / "note.txt"
    source.write_text("needle lives here\n", encoding="utf-8")
    tools = build_tools(workspace_dir=tmp_path)
    provider = ContextProvider(tools)
    agent = AgentFlow(provider=provider, tool_handle=tools)

    answer = "".join(agent.RunStream("Znajdź w projekcie dokładny tekst `needle`"))

    assert f"- ` {source.resolve()}:1 `\n  needle lives here" in answer
    assert provider.stream_calls == []


def test_literal_search_formats_no_matches_from_tool_result():
    raw_result = json.dumps({
        "success": True,
        "error": None,
        "result": {
            "matches_count": 0,
            "matches": [],
            "searched_files_count": 2,
            "skipped_files_count": 0,
        },
    })

    answer = AgentFlow._FormatLiteralSearchResult(raw_result, "missing")

    assert answer == (
        "Brak dokładnych dopasowań dla 'missing' "
        "(liczba przeszukanych plików: 2)."
    )


def test_context_budget_keeps_user_message_with_compact_prompt():
    tools = build_tools(workspace_dir=".")
    handler = OllamaHandler(tool_handle=tools)
    handler.model = "test"
    handler.GetNumCtx = lambda: 4096
    tool_prompt = build_tool_prompt(tools, {})
    system_prompt = build_system_prompt(DEFAULT_SYSTEM_PROMPT, tool_prompt, {})
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": "Jaka jest aktualna cena dolara?"},
    ]

    handler.EnsureContextBudget(messages, summarizer=None, reserve_tokens=1024)

    assert [message["role"] for message in messages] == ["system", "user"]
    assert messages[-1]["content"] == "Jaka jest aktualna cena dolara?"
    assert handler._EstimateToolTokens() < 3000
