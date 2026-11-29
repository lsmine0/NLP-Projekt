# Integracje aplikacji — zadanie #71

## Co zostało dodane

Agent otrzymuje narzędzia aplikacji w istniejącym `ToolHandle`. Nadal używa tej samej pętli `AgentFlow`, modelu, zgód, zdarzeń API oraz GUI/CLI. Adapter aplikacji nie jest providerem modelu.

Pierwszy adapter łączy się z **GitHub REST API**: odczytuje Issue oraz opcjonalnie tworzy nowe Issue. Repozytorium określa konfiguracja hosta; model nie może wybrać innego repozytorium ani podać adresu serwera lub tokenu. Nowe aplikacje można podłączać przez wspólny kontrakt. Implementacje testowe notatek i kalendarza pokazują dwa różne schematy oraz identyczną nazwę operacji bez kolizji.

## Uruchomienie na macOS — krok po kroku

Polecenia wykonuj w głównym folderze projektu, w którym są katalogi `core`, `config`, `integrations` oraz plik `requirements-api.txt`.

1. Otwórz Terminal i wejdź do folderu projektu. Dla dostarczonej paczki rozpakowanej w Pobranych:

   ```sh
   cd ~/Downloads/NLP-zadanie71
   ```

2. Utwórz i włącz środowisko Pythona:

   ```sh
   python3.12 -m venv .venv
   source .venv/bin/activate
   python -m pip install -r requirements-api.txt pytest httpx
   ```

   W już przygotowanym środowisku wystarczy je aktywować. GitHub nie wymaga nowej biblioteki: adapter korzysta z `requests`, obecnego w zależnościach projektu. Dla testu opcjonalnego MCP zainstaluj wersję projektu: `python -m pip install 'mcp>=2.3,<3'`.

3. Sprawdź testy integracji aplikacji:

   ```sh
   python -m pytest tests/test_applications.py -q
   ```

   Z MCP: 31 zaliczonych testów. Bez MCP: test dotyczący jego połączenia zostaje pominięty. Te testy nie wysyłają prawdziwych zmian do GitHuba.

4. Sprawdź pełną demonstrację z prawdziwym modelem i publicznym GitHubem:

   ```sh
   ollama list
   python -m integrations.demo --model qwen3:4b --approve-read --output reports/integration_demo.json
   ```

   `--approve-read` oznacza zgodę na jednorazowy odczyt publicznego Issue #71 w tej demonstracji. Bez flagi program pyta w terminalu. Demonstracja udostępnia tylko odczyt oraz sprawdzenie połączenia. Nie tworzy Issue i nie odczytuje tokenu z otoczenia.

   Prawidłowy wynik zawiera tytuł zadania, link oraz `Odczyt potwierdzony: True`. Raport zawiera faktyczne zdarzenia i wynik narzędzia. Brak modelu lub połączenia daje błąd, bez udawanego sukcesu.

5. Uruchom czat w przeglądarce z integracją:

   ```sh
   export NLP_APPLICATIONS_CONFIG="$PWD/config/applications.example.json"
   export NLP_MODEL=qwen3:4b
   python -m uvicorn core.api:create_app --factory --host 127.0.0.1 --port 8000
   ```

   Otwórz http://127.0.0.1:8000 i wpisz:

   > Odczytaj Issue numer 71 w repozytorium lsmine0/NLP-Projekt. Użyj app_github_read_issue. Podaj tytuł i link.

   Zatwierdź odczyt przyciskiem „Zezwól raz”. Zatrzymanie serwera: Ctrl+C w Terminalu. Zmiana konfiguracji integracji wymaga restartu procesu. Ustawienia i historia czatu nie służą do przechowywania tokenów.

Desktop i CLI korzystają z tej samej zmiennej `NLP_APPLICATIONS_CONFIG` przy swoim standardowym uruchomieniu przez `core/main.py`. Wymagają zależności desktopowych projektu; do demonstracji wystarcza tryb API opisany powyżej.

## Co robią poszczególne pliki

- `integrations/base.py`: kontrakt `ApplicationAdapter`, opis operacji `Operation`, spójny wynik `ApplicationResult`.
- `integrations/registry.py`: wczytanie jawnej konfiguracji, wybór znanego adaptera, walidacja parametrów, rejestracja nazw `app_<id>_<operacja>`, przekazanie `chat_id`, zamykanie zasobów. Nie tworzy drugiej pętli agenta ani drugiego systemu zgód.
- `integrations/github.py`: żądania HTTPS do GitHuba, odczyt Issue i opcjonalne tworzenie. Obsługuje brak tokenu, błędy dostępu, brak zadania, błędną odpowiedź i timeout. Nie wykonuje ponowień i nie podąża za przekierowaniami.
- `integrations/demo.py`: demonstracja na prawdziwym modelu i usłudze; raport JSON.
- `config/applications.example.json`: konfiguracja publicznego repozytorium bez sekretów; publikowanie domyślnie wyłączone.
- `core/main.py` / `RuntimeConfig.py`: rejestracja przy uruchomieniu desktopu/CLI/API i zamknięcie przy shutdown. Import modułów nie otwiera połączenia.
- `ToolHandle.py`: walidacja schematu adaptera przed pytaniem o zgodę; dotychczasowe `allow`/`ask`/`deny` i format `success/error/result`.
- `AgentFlow.py`, `Interactions.py`, `Cli.py`, `frontend/index.html`: jednorazowe zgody na operacje zmieniające dane, opis aplikacji i parametrów w dotychczasowym oknie zgody.
- `MCPHandle.py`: po utracie połączenia zgłasza niepewny wynik, bez automatycznego odtworzenia bieżącej operacji; ponowne połączenie następuje dopiero przed nowym wywołaniem.

Przepływ: użytkownik → model → `app_github_read_issue(number=71)` → walidacja/polityka → ewentualna zgoda → adapter → GitHub → wynik narzędzia → odpowiedź modelu.

## Opcjonalne tworzenie Issue

Przykładowa konfiguracja ma `allow_create: false`. Aby udostępnić tworzenie, przygotuj lokalną kopię konfiguracji z `allow_create: true` i przekaż przez środowisko `NLP_GITHUB_TOKEN`. Token musi mieć dostęp do wybranego repozytorium oraz uprawnienie Issues: write. Nie wklejaj tokenu do czatu, pliku JSON, ustawień aplikacji, logów ani commita. Nie korzystaj z klucza modelu jako tokenu GitHuba.

Narzędzie `app_github_create_issue(title, body)` publikuje prawdziwe zadanie. Repozytorium jest widoczne w opisie operacji, a tytuł i opis w argumentach okna zgody. W tej wersji tytuł ma do 150 znaków, opis do 250 — mieszczą się w istniejącym podglądzie zgody. Dłuższe dane są odrzucane, zamiast publikowania tekstu niewidocznego w podglądzie. Typowa polityka to `ask`; można jawnie zablokować narzędzie przez `deny`. Zapisana zgoda „w sesji” nie obejmuje tych operacji. Każde nowe wywołanie przy `ask`, także ze zmienionymi parametrami, otrzymuje oddzielną zgodę. API odrzuca `allow_session`, GUI i CLI nie proponują tej opcji dla operacji `application_action`.

Jawne ustawienie `allow` dla konkretnego narzędzia przez administratora pozostaje świadomym nadpisaniem polityki; nie należy go używać do demonstracji interaktywnych zgód.

Po utracie odpowiedzi na publikację wynik jest nieznany: sprawdź stan aplikacji przed ręcznym ponowieniem. Testy tworzenia korzystają z atrap odpowiedzi HTTP. W dołączonej demonstracji online sprawdzono odczyt; prawdziwego tworzenia Issue nie uruchamiano.

## Dodanie kolejnej aplikacji

1. Dodaj moduł adaptera implementujący `ApplicationAdapter`: `id`, `operations()`, `check_connection()`, `execute(..., chat_id=...)`, `close()`.
2. Dla każdej operacji określ nazwę, opis efektu, parametry i `changes_state`. Podawaj zrozumiały opis docelowej aplikacji/zasobu. Dane połączenia i dane dostępowe pochodzą z konfiguracji hosta, nie z argumentów modelu.
3. Adapter musi używać ograniczonego czasu I/O, zwracać `ApplicationResult` i stabilne kody błędów. Nie zwracaj surowych wyjątków, nagłówków ani sekretów. Nie ponawiaj operacji zmieniającej dane. `close()` zwalnia posiadane zasoby. Nie przechowuj globalnego bieżącego `chat_id`: otrzymujesz je przy każdym wywołaniu.
4. Dodaj zaufaną fabrykę do mapy w `build_applications`. Konfiguracja nie pozwala na dowolny import modułów lub uruchomienie polecenia.
5. Dodaj wpis w `applications`: identyfikator, typ adaptera, `enabled`, `config`. Nazwa narzędzia obejmuje identyfikator aplikacji, dzięki czemu operacje o tej samej nazwie nie kolidują.
6. Sprawdź kontrakt, parametry, zgodę/odmowę, timeout i izolację czatów. Wzory: niezależne `NotesAdapter` i `CalendarAdapter` w `tests/test_applications.py`. Dodanie adaptera nie wymaga modyfikacji pętli agenta.

Obecny kontrakt natywnych adapterów obsługuje płaskie parametry string/integer/boolean, wymagane pola, enum i granice długości/liczb. Nieobsługiwany schemat jest odrzucany przy rejestracji. Zagnieżdżone struktury wymagają rozszerzenia walidatora z testami lub użycia istniejącej ścieżki MCP. Docelowa aplikacja i zakres danych powinny być czytelne w podglądzie zgody; nie oznaczaj operacji zmieniającej dane jako odczytu.

## Aplikacje udostępniające MCP

Zachowano istniejący mechanizm `mcp_servers.json`, jego allow/ask/deny, przestrzeń nazw `mcp_<serwer>_<narzędzie>` i zamykanie klientów. Desktop: dotychczasowe `--mcp-config` / `--no-mcp`. API: **opcjonalnie** ustaw `NLP_MCP_CONFIG` na pełną ścieżkę pliku i zainstaluj MCP zgodnie z `requirements.txt`. Bez tej zmiennej API nie uruchamia serwerów MCP. Plik konfiguracji wskazuje zaufane programy uruchamiane przy starcie runtime; nigdy nie pochodzi od modelu ani z treści pobranego Issue.

Natywne adaptery i MCP korzystają z jednego rejestru i pętli. MCP zachowuje swój dotychczasowy kontrakt schematów i podglądu zgód; mechanizm `application_action` dotyczy nowych natywnych adapterów. Integracja MCP wymagająca dokładnego podglądu dłuższej treści powinna dostać odpowiednio zaprojektowany podgląd, zamiast wyłączania globalnego maskowania.

## Wynik i ograniczenia

Szczegóły wykonanych sprawdzeń: `reports/INTEGRATIONS_VALIDATION.md`. Rzeczywisty odczyt: `reports/integration_demo.json`.

To podstawa do podłączania aplikacji, z jednym działającym adapterem GitHuba. Poczta, Messenger i inne aplikacje wymagają własnych adapterów/serwerów MCP oraz właściwych uprawnień. Nie dodano uniwersalnego sterowania ekranem ani automatycznego logowania do kont. Ręczna ocena wyglądu w przeglądarce pozostaje krokiem demonstracji; testy API nie zastępują takiej oceny.

Dokumentacja API usługi: https://docs.github.com/en/rest/issues/issues#get-an-issue oraz https://docs.github.com/en/rest/issues/issues#create-an-issue.
