# Weryfikacja HTTP MCP — #94

Data: 13 grudnia 2026. Baza: `main` / `9a035023ca2ef4d74551d9304085fd24c0527ff0`.
Środowisko: macOS, Python 3.12.16, MCP SDK 2.3.0.

## Wykonane testy

```sh
python -m pytest tests/test_mcp_http.py tests/test_mcp_handle.py tests/test_headless_api.py tests/test_main.py tests/test_agent_approvals.py tests/test_prompt_builder.py -q
```

Rzeczywisty wynik: **107 passed in 17.47s**.
To wybrane testy związane ze zmianą, nie deklaracja przejścia całego projektu.

| Zestaw | Zaliczono |
| --- | ---: |
| Nowe HTTP MCP | 27 |
| Dotychczasowe stdio / schematy / konfiguracja MCP | 19 |
| Headless API | 25 |
| Uruchomienie i zamykanie runtime | 9 |
| Zgody w AgentFlow | 13 |
| Budowanie promptów | 14 |

Nowe testy otwierają **prawdziwe połączenia HTTP z lokalnym serwerem**:
initialize, tools/list, tools/call, odpowiedzi JSON i SSE, mieszane stdio + HTTP,
allowlist/denylist, nagłówek autoryzacji i odrzucenie bez niego, timeout, zamknięcie
zasobów, odzyskanie połączenia przy nowym zapytaniu. Test awarii zapisuje jeden
wiersz do pliku i kończy proces przed odpowiedzią; klient nie powtarza tego zapisu.

Pętla AgentFlow jest rzeczywista, wraz z InteractionBroker i zgodą/odmową.
**Model w tych testach jest atrapowy**: deterministycznie żąda narzędzia.
Nie jest to pomiar jakości ani wydajności Qwen/Ollamy.

## Osobny pokaz

Uruchomiono lokalny `tests/mcp/mcp_http_server.py` oraz
`tests/mcp/check_http_demo.py`. Oba wywołania zakończyły się poprawnie:

- `echo`: tekst `HTTP działa`;
- `add(19, 23)`: wynik `42`.

Rzeczywiste odpowiedzi i czasy są w [mcp_http_demo.json](mcp_http_demo.json).
Pokaz korzysta ze wspólnej obsługi MCPHandle, bez modelu LLM. Lokalna zgoda
w skrypcie jest ograniczona do przykładowych echo/add; zasady normalnego agenta
pozostają bez zmian. Testy osobno sprawdzają zgodę i odmowę w AgentFlow.

Nie łączono się z kontami usług zewnętrznych. OAuth oraz stary transport `/sse`
nie zostały zaimplementowane. Nie zmieniono modelu projektu.

## Zmiana zachowania po błędzie

Wcześniejszy MCPHandle ponawiał bieżące wywołanie po zerwaniu połączenia.
Teraz wywołanie kończy się błędem bez automatycznego ponowienia, również dla stdio.
Połączenie może zostać odnowione przed następnym zapytaniem. To zapobiega
podwójnemu wykonaniu operacji, której serwer zdążył dokonać przed utratą odpowiedzi.
