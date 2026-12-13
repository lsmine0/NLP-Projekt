# HTTP MCP — Issue #94

Agent może teraz korzystać z narzędzi MCP przez Streamable HTTP, obok dotychczasowego
`stdio`. Nie zmieniono modelu ani sposobu rozmowy z Ollamą. HTTP w tym zadaniu
łączy aplikację Jarvis z serwerem narzędzi MCP; nie zastępuje połączenia z modelem.

## Szybkie sprawdzenie na Macu

Polecenia wpisuj w Terminalu, w głównym folderze pobranego projektu.

1. Przygotuj środowisko (Python 3.12):

   ```sh
   python3.12 -m venv .venv
   source .venv/bin/activate
   python -m pip install -r requirements-mcp.txt
   ```

   Ten zestaw nie pobiera modeli audio, Dockera ani nowego modelu LLM.
   Jeśli korzystasz z istniejącego środowiska, wystarczy je aktywować i doinstalować
   ten zestaw zależności.

2. Uruchom testy. Same uruchamiają lokalne serwery i sprzątają je po zakończeniu:

   ```sh
   python -m pytest tests/test_mcp_http.py tests/test_mcp_handle.py -q
   ```

3. Opcjonalnie zobacz osobny pokaz. W pierwszym oknie Terminala:

   ```sh
   python tests/mcp/mcp_http_server.py --port 8765
   ```

   Zostaw to okno otwarte. W drugim oknie, w tym samym folderze i aktywnym `.venv`:

   ```sh
   python tests/mcp/check_http_demo.py
   ```

   Oczekiwane komunikaty to `echo: OK` i `add: OK`.
   Rzeczywiste odpowiedzi oraz czas wywołań zapisują się w
   `reports/mcp_http_demo.json`. Pokaz **nie używa modelu LLM** — sprawdza realne
   połączenie HTTP oraz wykonanie dwóch nieszkodliwych narzędzi lokalnego serwera.
   Zatrzymaj serwer przez Ctrl+C.

## Użycie z agentem

Jeśli masz już środowisko desktop/CLI projektu (pełne `requirements.txt`), zostaw
serwer demonstracyjny włączony i uruchom:

```sh
python -m core.main --no-audio --mcp-config config/mcp_http.example.json
```

Wybierz dotychczasowy model projektu. Przykładowe polecenie w czacie:
„Użyj mcp_http_demo_add, aby dodać 19 i 23. Podaj wynik narzędzia”.
Zatwierdź wywołanie, gdy aplikacja zapyta o zgodę.

API bez okna uruchomisz z dodatkowymi zależnościami `requirements-mcp.txt`:

```sh
NLP_MCP_CONFIG=config/mcp_http.example.json python -m uvicorn core.api:create_app --factory --host 127.0.0.1 --port 8000
```

API używa istniejących endpointów rozmów i zatwierdzeń. Import `core.api` nie
nawiązuje połączenia z MCP; dzieje się to przy starcie runtime w lifespan.
Bez `NLP_MCP_CONFIG` headless pozostaje bez MCP. Desktop/CLI używa istniejącego
`--mcp-config` albo domyślnego `data/mcp_servers.json`. Nie dodano edytora URL w GUI.

## Konfiguracja serwera zewnętrznego

```json
{
  "servers": {
    "remote": {
      "transport": "http",
      "url": "https://example.org/mcp",
      "headers_env": {"Authorization": "REMOTE_MCP_AUTH"},
      "timeout_s": 15,
      "startup_timeout_s": 30,
      "tools": {"allow": ["search"], "ask": ["search"]},
      "risk": ["external"]
    }
  }
}
```

To schemat, nie działająca usługa. Wstaw faktyczny endpoint i nazwy narzędzi danego
serwera. Zmienna `REMOTE_MCP_AUTH` ma zawierać cały nagłówek, np. `Bearer …`.
Nie wpisuj tokenów do repozytorium ani do URL. Brak wymaganej zmiennej zatrzymuje
wczytanie konfiguracji; komunikat wskazuje nazwę zmiennej, bez jej wartości.
Po zmianie tokenu uruchom Jarvisa ponownie.

Transport `streamable-http` jest aliasem `http`. `command` i `args` są wymagane
wyłącznie dla `stdio`. Jeden plik może zawierać oba typy serwerów.
`tools.allow` działa tak samo jak wcześniej: brak listy oznacza brak dostępnych
narzędzi. `tools.deny` blokuje rejestrację, `tools.ask` wymaga zgody, a domyślna
etykieta `external` również korzysta z istniejącej polityki bezpieczeństwa.

## Zachowanie i ograniczenia

- SDK MCP wykonuje initialize, tools/list (z paginacją) i tools/call. Rejestracja,
  prefiks `mcp_<serwer>_<narzędzie>`, schematy i wyniki są wspólne ze `stdio`.
- Przy starcie i wykonaniu obowiązują osobne limity czasu. Klient HTTP ma własny
  limit sieciowy; sesja, transport i klient zamykają się razem z runtime.
- Utrata odpowiedzi lub timeout nie oznacza, że operacja nie została wykonana.
  Bieżące wywołanie nie jest automatycznie powtarzane. Nowe zapytanie może odnowić
  zerwane połączenie; użytkownik powinien sprawdzić wynik wcześniejszego zapisu.
- Obsługiwany jest Streamable HTTP z odpowiedziami JSON i SSE. Stary osobny
  transport `sse` (endpoint `/sse`) nie jest częścią tej zmiany.
- Obsługa tokenu/nagłówka z otoczenia nie jest pełnym OAuth. Serwery wymagające
  interaktywnego logowania OAuth potrzebują osobnej integracji.
- Zewnętrznie używaj HTTPS. Zwykłe HTTP jest przydatne do lokalnego testu.
  URL pochodzi z konfiguracji operatora, nie z argumentów modelu. Niedozwolone są
  dane logowania, query i fragment w URL. Klient nie korzysta z proxy z otoczenia.
  SDK dopuszcza tylko przekierowania zachowujące origin (oraz HTTP→HTTPS na tym
  samym hoście przy domyślnych portach), a dla POST także metodę 307/308.
- Nie przetestowano kont zewnętrznych usług ani OAuth. Testy pętli agenta używają
  modelu atrapowego, ale połączenia z lokalnym serwerem HTTP są rzeczywiste.

## Źródła interfejsu SDK

Projekt wymaga `mcp>=2.3,<3`; SDK 2.x używa `httpx2` wewnątrz transportu.
Zwykły `httpx` pozostaje osobną zależnością testów/API.

- [Dokumentacja transportów Python SDK](https://github.com/modelcontextprotocol/python-sdk/blob/main/docs/client/transports.md)
- [Klient Streamable HTTP w SDK](https://github.com/modelcontextprotocol/python-sdk/blob/main/src/mcp/client/streamable_http.py)
