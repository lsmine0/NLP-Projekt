# NLP-Projekt
Projekt z Przetwarzanie języka naturalnego

## GUI: Markdown i diagramy

GUI używa lokalnie bundlowanych bibliotek Marked, DOMPurify i Mermaid, więc
renderowanie Markdown i diagramów działa bez połączenia z CDN. Zamknięte bloki
fenced `mermaid` są renderowane jako diagramy; każdy blok ma przełącznik widoku
diagramu i kodu źródłowego. Niepoprawny diagram pozostaje dostępny jako kod z
komunikatem o błędzie, a renderowany Markdown i SVG są sanitizowane. Gdy
użytkownik prosi o diagram bez wskazania innego formatu, model otrzymuje
instrukcję, by odpowiedzieć blokiem Mermaid.

## API bez okna i audio (zadanie #55)

Wymagany Python 3.10 lub nowszy (sprawdzono 3.12). Tryb headless nie wymaga pywebview, mikrofonu, modeli STT/TTS ani MCP. Dotychczasowy desktop/CLI nadal korzysta z `core/main.py` i pełnego `requirements.txt`.

```sh
python -m venv .venv
# macOS/Linux:
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements-api.txt
python -m uvicorn core.api:create_app --factory --host 127.0.0.1 --port 8000
```

Polecenia wykonuj z głównego folderu repozytorium. Import modułu i utworzenie aplikacji nie uruchamiają modelu, audio, okna ani serwerów MCP. `lifespan` buduje `AppRuntime` i zamyka jego zasoby przy wyłączeniu API. Dostępność modelu jest sprawdzana przez readiness lub przy zapytaniu do modelu, a nie przy imporcie. Każda instancja aplikacji ma własne sesje, magazyn załączników i runtime.

### Konfiguracja procesu

| Zmienna | Znaczenie / domyślna wartość |
|---|---|
| `NLP_ENDPOINT` | Adres API modelu, np. `http://127.0.0.1:11434/v1` |
| `NLP_MODEL` | Nazwa modelu; pusty wybiera pierwszy dostępny |
| `NLP_PROVIDER` | `ollama` (domyślnie), `local` lub `openai`; obecny adapter korzysta z OllamaHandler i API zgodnego z OpenAI |
| `OPENAI_API_KEY` / `OLLAMA_API_KEY` | Klucz wyłącznie w środowisku; pierwszeństwo ma `OPENAI_API_KEY`; dla lokalnej Ollamy bez klucza używane jest `ollam` |
| `NLP_REQUEST_TIMEOUT` | Dodatni timeout pojedynczej operacji sieciowej, domyślnie 60 s; brak ponowień klienta SDK |
| `NLP_MAX_RESPONSE_TOKENS` | Maks. tokenów jednej odpowiedzi modelu, domyślnie `0`; `0` oznacza automatyczne `reserve_tokens` |
| `NLP_RESPONSE_TIMEOUT` | Łączny czas jednego strumienia odpowiedzi, domyślnie 300 s |
| `NLP_STREAM_IDLE_TIMEOUT` | Maks. cisza między chunkami strumienia, domyślnie 30 s |
| `NLP_TOOL_TIMEOUT` | Czas oczekiwania agenta na narzędzie/późnego workera, domyślnie 10 s |
| `NLP_OUTSIDE_READ_POLICY` | Odczyt poza workspace: `ask` (domyślnie), `allow` lub `deny` |
| `NLP_WORKSPACE` | Główny katalog dla ścieżek względnych, zapisu i kodu, domyślnie bieżący katalog |
| `NLP_ALLOWED_DIRS` | Dodatkowe dozwolone katalogi robocze, oddzielone separatorem systemowym (`:` / `;`) |
| `NLP_APPROVAL_TIMEOUT` | Timeout oczekiwania na zgodę/pytanie użytkownika w sekundach, domyślnie 300 |
| `CHAT_DATA_DIR` | Katalog ustawień, czatów, logów, audytu i załączników, domyślnie `data/` w repozytorium |
| `NLP_LOG_FILE` | Opcjonalna ścieżka pliku logu; domyślnie `$CHAT_DATA_DIR/logs/app.log` |

Dla endpointu/modelu headless zachowuje odczyt istniejącego `settings.json`, jeśli nie ustawiono `NLP_ENDPOINT`/`NLP_MODEL`. Obsługiwane są też dotychczasowe `OLLAMA_ENDPOINT`/`OLLAMA_MODEL` jako wartości domyślne ustawień. Endpoint i model w trybie headless można zmieniać przez `/api/settings` — zmiana jest kasowana od razu (sesje/providery są przebudowane) i zapisywana w `settings.json`. Env (`NLP_ENDPOINT`/`NLP_MODEL`) nadal pozostaje twardym przypineniem i ma pierwszeństwo. Klucze API nigdy nie są zapisywane w `settings.json`; ustawiane są w pamięci sesji przez `/api/settings` (`api_key`) albo `/api/setup/api-key`. Endpoint nie może zawierać loginu, hasła ani parametrów query; klucz podawaj nagłówkiem przez konfigurację providera, nigdy w adresie URL.

Przykład macOS/Linux:

```sh
export NLP_ENDPOINT=http://127.0.0.1:11434/v1
export NLP_MODEL=qwen3:4b
export NLP_REQUEST_TIMEOUT=30
export NLP_MAX_RESPONSE_TOKENS=1024
export NLP_RESPONSE_TIMEOUT=120
export NLP_STREAM_IDLE_TIMEOUT=15
export NLP_OUTSIDE_READ_POLICY=ask
export NLP_WORKSPACE="$PWD"
python -m uvicorn core.api:create_app --factory --host 127.0.0.1 --port 8000
```

### Limity odpowiedzi i odzyskiwanie czatu

Limity można ustawić zmiennymi środowiskowymi albo w `data/settings.json`. Zmienna środowiskowa ma pierwszeństwo przed plikiem; pusta zmienna nie nadpisuje zapisanej wartości. Te same pola są dostępne w GUI: **Ustawienia → Limity odpowiedzi**. Zmiana limitu zamyka aktywne sesje czatu, żeby nowe wartości zadziałały od następnej wiadomości.

| settings.json | Domyślnie | Znaczenie |
|---|---:|---|
| `max_response_tokens` | `0` | maks. tokenów odpowiedzi; `0` = automatycznie (`reserve_tokens`) |
| `response_timeout` | `300` | łączny czas jednego strumienia modelu |
| `stream_idle_timeout` | `30` | maks. cisza między chunkami |
| `tool_timeout` | `10` | czas oczekiwania na narzędzie / późnego workera |
| `max_tool_calls` | `15` | limit wywołań narzędzi w jednej odpowiedzi (1–1000) |
| `tool_char_limit` | `2000` | limit znaków wyników narzędzi przed truncatem (500–100000) |
| `allowed_directories` | `[]` | dodatkowe katalogi zapisu i edycji plików |
| `outside_read_policy` | `ask` | odczyt poza workspace: `allow`, `ask`, `deny` |

```sh
export NLP_MAX_RESPONSE_TOKENS=1024
export NLP_RESPONSE_TIMEOUT=120
export NLP_STREAM_IDLE_TIMEOUT=15
export NLP_TOOL_TIMEOUT=8
```

Po przekroczeniu `stream_idle_timeout` albo `response_timeout` serwer kończy strumień zdarzeniem `error`, a następnie `stream_end` z powodem (`idle_timeout` albo `timeout`). Odpowiedź `done` również zawiera `reason`, gdy zakończenie nie było normalne. Częściowa odpowiedź jest zapisywana z istniejącym znacznikiem `<stopped/>`, wpisy narzędzi pozostawione w stanie `running` zmieniają się na `error`, a GUI/CLI wracają do stanu gotowości. Kolejna wiadomość tworzy spójny kontekst; historia wczytywana z pliku nie wysyła znacznika `<stopped/>` do modelu.

GUI pokazuje po przerwaniu przycisk **„Ponów odpowiedź”**. Ponowienie używa ostatniej wiadomości użytkownika i jej załączników, usuwa z historii przerwaną odpowiedź (`<stopped/>`) i nie dopisuje drugiej wiadomości użytkownika. Ten sam przycisk pojawia się po ponownym otwarciu czatu, jeśli ostatnia odpowiedź została przerwana. API robi to samo przez `POST /api/chat` z `{"chat_id": "...", "retry": true}`; brak przerwanej odpowiedzi kończy się `409 retry_unavailable`.

Odrębne limity mają:

- `NLP_REQUEST_TIMEOUT` — pojedyncza operacja sieciowa klienta SDK,
- `NLP_RESPONSE_TIMEOUT` — cały strumień jednej odpowiedzi modelu,
- `NLP_STREAM_IDLE_TIMEOUT` — cisza między chunkami,
- `NLP_APPROVAL_TIMEOUT` — oczekiwanie na zgodę/pytanie użytkownika,
- `NLP_TOOL_TIMEOUT` — wykonanie narzędzia; późny worker działa w tle jako daemon, ale jego wynik nie trafia do kontekstu.

Zachowanie po timeoucie, urwanym strumieniu, pustej odpowiedzi, timeoucie zgody i późnym workerze pokrywa `tests/test_chat_recovery.py`. Surowy wynik ostatniego przebiegu znajduje się w `reports/chat_recovery_pytest.txt`.

Workspace nie zmienia bieżącego katalogu procesu. Ścieżki względne i `run_python` używają workspace; zapis oraz `edit_file` mogą używać także dodanych katalogów, a odczyt absolutny może wykraczać poza workspace zgodnie z `outside_read_policy`. Nie jest to pełna izolacja systemowa ani mechanizm autoryzacji użytkowników.

### Status API

```sh
curl http://127.0.0.1:8000/health/live
curl -i http://127.0.0.1:8000/health/ready
```

- `/health/live`: 200 i `{"status":"alive"}`. Nie odpytuje providera.
- `/health/ready`: 200, gdy runtime i fabryka agenta są gotowe, a provider zwraca dostępny wybrany model (lub jakikolwiek model przy automatycznym wyborze). Inaczej 503. Zwraca wyłącznie statusy komponentów, bez kluczy, ścieżek i treści wyjątków. Sprawdzenie modelu jest operacją sieciową ograniczoną skonfigurowanym timeoutem. Gotowość fabryki nie jest testem jakości odpowiedzi modelu.
- Przy wyłączonej Ollamie API nadal startuje i liveness działa, readiness ma 503, a błąd czatu jest zwracany jako zdarzenie strumienia.
- Endpointy audio w headless zwracają 503. Nie otwierają urządzeń ani nie pobierają modeli audio.

## Ryzyko, polityki i zgody narzędzi

Każde narzędzie ma w rejestrze zestaw etykiet ryzyka. Etykiety **nie wykluczają się**:

| Etykieta | Znaczenie |
|---|---|
| `read` | odczyt danych, bez zmian |
| `write` | tworzenie lub modyfikacja plików/stanu |
| `destructive` | usunięcie, nadpisanie albo uruchomienie kodu |
| `external` | dostęp do sieci lub zewnętrznego serwera/MCP |

Domyślne polityki (`allow`, `ask`, `deny`) są ustalane per etykieta, a następnie mogą być nadpisane per narzędzie:

```json
{
  "tool_risk_policies": {
    "read": "allow",
    "write": "ask",
    "destructive": "ask",
    "external": "ask"
  },
  "tool_policies": {
    "read_file": "allow",
    "delete_file": "deny",
    "mcp_echo_echo": "ask"
  }
}
```

Przy wielu etykietach wygrywa najbardziej restrykcyjna polityka (`deny > ask > allow`). Jawne `tool_policies` dla narzędzia ma pierwszeństwo. Polityki można zmieniać w GUI (Ustawienia → Narzędzia), przez `PUT /api/tools/policies` albo w `data/settings.json`.

Dla funkcji narzędzi bez `**kwargs` nieznane pola argumentów są pomijane (np. dodatkowe `region` w `search_web`), ale brak wymaganego argumentu nadal kończy się czytelnym `invalid_arguments`.

### Odczyt, zapis i katalogi robocze

Narzędzia plikowe normalizują każdą ścieżkę (`~`, `..`, symlinki) i rozdzielają uprawnienia odczytu od zapisu:

- **Odczyt** może wskazywać dowolną ścieżkę dostępną dla użytkownika systemu. Ścieżki względne nadal liczą się od `NLP_WORKSPACE`. Odczyt poza workspace domyślnie wymaga zgody (`ask`); można ustawić `allow` lub `deny` przez `outside_read_policy` / `NLP_OUTSIDE_READ_POLICY`.
- **Zapis, usuwanie, przenoszenie i `edit_file`** działają wyłącznie w `NLP_WORKSPACE` oraz katalogach z `allowed_directories` / `NLP_ALLOWED_DIRS`. Poza nimi narzędzie dostaje `path_outside_allowed`.
- **`run_python`** startuje w workspace; nie jest pełnym sandboxem OS.

Katalogi zapisu można dodawać i usuwać w GUI (**Ustawienia → Katalogi robocze**). Lista jest zapisywana w `data/settings.json` i działa bez restartu. Jeśli ustawiono `NLP_ALLOWED_DIRS` lub `NLP_OUTSIDE_READ_POLICY`, zmienna środowiskowa ma pierwszeństwo, a GUI pokazuje tylko informację o blokadzie.

Dodatkowo narzędzia plikowe nie mogą odczytywać ani zmieniać `data/settings.json`, `data/mcp_servers.json`, `data/audit/**`, `data/logs/**`, `data/chats/**` ani `data/attachments/**` — nawet po zgodzie użytkownika.

To nie jest pełna izolacja systemowa: `run_python` nadal wykonuje kod w podprocesie (z oczyszczonym środowiskiem z typowych sekretów) i nie zastępuje sandboxa OS. `allow_session` dla odczytu działa per narzędzie, nie per katalog.

### Dokładne wyszukiwanie tekstu w plikach

`search_in_files` wyszukuje dosłowny tekst w plikach — bez embeddingów,
parafraz i zależności od Ollamy. Wystarczy podać fragment tekstu; katalog jest
domyślnie ustawiony na workspace, a opcjonalną ścieżką względną można ograniczyć
wyszukiwanie, np. do `tests`. Można też wskazać bezwzględną ścieżkę pliku lub
katalogu poza projektem albo dysk `C:`; ścieżki ze spacjami ujmij w cudzysłów.
Każde wyszukiwanie poza workspace wymaga osobnej zgody, również przy polityce
`allow`; polityka `deny` nadal blokuje dostęp. Wyniki zawierają ścieżkę pliku, numer wiersza i
treść pasującego wiersza.

Gdy prośba o wyszukiwanie zawiera cytowany tekst albo jednoznaczny identyfikator
(np. `NLP_OUTSIDE_READ_POLICY`), agent wykonuje to wyszukiwanie bezpośrednio,
bez polegania na wyborze narzędzia przez model. Odpowiedź jest składana z
dokładnych trafień, więc model nie dopisuje interpretacji ani nie zmienia cytatu.

Pytania o fakty z kodu, konfiguracji lub dokumentacji projektu również kierują
agenta do `search_in_files`. Przy pytaniu opisowym model wybiera krótkie terminy
do wyszukania, ale nadal jest to wyszukiwanie dosłowne — synonimy i parafrazy
nie zostaną dopasowane automatycznie. Jeśli nie ma trafień, podaj dokładny
identyfikator lub fragment tekstu.

Wyszukiwanie pomija katalogi generowane/vendorowe, systemowe katalogi Windows,
dowiązania i punkty reparse, chronione pliki, nieobsługiwane rozszerzenia i pliki większe niż 2 MiB.
Obsługiwane są typowe rozszerzenia tekstowe; wynik jest ograniczony do 100
trafień. Błędy odczytu pliku są zwracane jako pominięte pliki, zamiast przerywać
całe wyszukiwanie. Obowiązuje limit czasu narzędzia; w razie jego osiągnięcia
wyniki są oznaczone jako niepełne. Skanowanie dysku może trwać dłużej niż limit.

### Narzędzia peryferyjne (jasność, screenshot, głośność, powiadomienia, schowek, media, sesja, druk)

Grupa `peripherals` jest domyślnie włączona w `build_tools`. Wszystkie zależności opcjonalne są importowane leniwie — brak pakietu nie blokuje startu aplikacji, tylko daje czytelny błąd z podpowiedzią.

| Narzędzie | Ryzyko | Opis |
|---|---|---|
| `get_peripheral_capabilities` | read | Dostępne backendy i komendy systemowe na tej maszynie. |
| `list_displays` | read | Monitory, indeksy i geometria (przydatne do screenshotów). |
| `get_brightness` | read | Jasność monitorów w procentach. |
| `set_brightness` | write | Jasność bezwzględna (0–100) albo `delta`. |
| `take_screenshot` | write | Zapis PNG/JPEG do workspace; opcjonalnie załącznik czatu. |
| `get_volume` | read | Głośność domyślnego wyjścia i mute. |
| `set_volume` | write | Głośność bezwzględna, `delta` albo mute. |
| `list_audio_outputs` | read | Lista urządzeń wyjściowych audio i domyślne. |
| `set_audio_output` | write | Ustawia domyślne urządzenie wyjściowe. |
| `send_notification` | write (allow) | Powiadomienie systemowe (Linux/Windows). |
| `get_clipboard` | read (ask) | Odczyt tekstu ze schowka z limitem znaków. |
| `set_clipboard` | write (ask) | Zapis tekstu do schowka z limitem znaków. |
| `get_media_status` | read | Status odtwarzania i metadane. |
| `media_control` | write | play, pause, play-pause, next, previous, stop. |
| `lock_screen` | write | Blokada bieżącej sesji pulpitu. |
| `list_printers` | read | Drukarki i status (CUPS / Windows). |
| `print_document` | write | PDF/TXT/PNG/JPEG; bez konwersji DOC/DOCX. |
| `cancel_print_job` | write | Anulowanie zlecenia druku. |

Zależności pip: `screen-brightness-control`, `mss` oraz `pycaw` tylko na Windows. Głośność na Linuksie korzysta z systemowych `pactl` → `wpctl` → `amixer`, a lista/wybór wyjścia z `pactl`. Druk na Linuksie używa CUPS (`lp`, `lpstat`, `cancel`), a na Windows PowerShell (`Start-Process -Verb Print`, `Remove-PrintJob`).

Wsparcie systemowe nowych narzędzi:

- **Powiadomienia:** Linux `notify-send` (pakiet `libnotify-bin`/`libnotify`), Windows toast przez Windows PowerShell (WinRT `ToastNotificationManager`). Limit: tytuł 200 znaków, treść 2000 znaków.
- **Schowek:** Linux Wayland (`wl-copy`/`wl-paste`) lub X11 (`xclip`/`xsel`), Windows PowerShell `Set-Clipboard`/`Get-Clipboard`. Limit odczytu: domyślnie 2000 znaków (`max_chars`, maks. 10000), zapis maks. 100000 znaków. Obie operacje domyślnie pytają o zgodę (`ask`).
- **Media:** Linux `playerctl` (MPRIS), Windows SMTC przez Windows PowerShell (Windows 10 1809+). `get_media_status` zwraca listę sesji/playerów.
- **Wyjście audio:** Linux `pactl`, Windows `pycaw` (lista) + COM `IPolicyConfig` przez PowerShell jako domyślny endpoint.
- **Blokada ekranu:** Linux `loginctl lock-session` → `xdg-screensaver lock` → `gnome-screensaver-command -l`, Windows `LockWorkStation`.
- **Powiadomienia** mają politykę `allow`; można ją zmienić w `data/settings.json` (`tool_policies`).

Ograniczenia v1:

- **Screenshot** domyślnie zapisuje plik `screenshots/screenshot-<timestamp>.png`. Obraz nie jest automatycznie przekazywany do modelu — `attach_to_chat=true` dodaje go do czatu, żeby zobaczył go użytkownik w GUI. Na Wayland `mss` może zwrócić czarny obraz; używany jest wtedy fallback `grim` / `gnome-screenshot` / `spectacle`.
- **Jasność** wymaga `screen-brightness-control`; na Linuksie zewnętrzne monitory przez DDC/CI wymagają dostępu do `i2c-dev` — patrz sekcja niżej. Gdy backend nie znajdzie monitorów, narzędzie sprawdza `/sys/class/backlight`, `/dev/i2c-*` i grupę `i2c` i zwraca konkretną podpowiedź.
- **Druk** obsługuje wyłącznie PDF, TXT, PNG i JPEG. `.doc`/`.docx` trzeba najpierw zapisać jako PDF. Na Windows v1 drukuje tylko na drukarce domyślnej, bez `copies`/`pages`/`duplex`; wywołanie może pokazać okno dialogowe aplikacji.
- **Głośność** na Linuksie wymaga jednego z `pactl`/`wpctl`/`amixer`; na Windows `pycaw`.
- **Media i blokada ekranu** na Windows wymagają Windows PowerShell; SMTC wymaga Windows 10 1809 lub nowszego. Weryfikacja toastów/SMTC/COM jest zależna od wersji Windows i wymaga testu na docelowej maszynie.

#### Dostęp do DDC/CI na Linuksie (grupa `i2c`)

Na Linuksie `ddcutil` i `screen_brightness_control` sterują zewnętrznymi monitorami przez `/dev/i2c-*`. Domyślnie te urządzenia są dostępne tylko dla roota, dlatego `get_brightness` może zwrócić `no displays found` mimo włączonego DDC/CI w monitorze.

Wystarczy jednorazowa konfiguracja — po niej aplikacja działa bez roota:

```bash
# 1. Grupa (jeśli nie istnieje)
sudo groupadd -f i2c

# 2. Reguła udev
echo 'SUBSYSTEM=="i2c-dev", KERNEL=="i2c-[0-9]*", GROUP="i2c", MODE="0660"' | \
  sudo tee /etc/udev/rules.d/60-i2c.rules

# 3. Przeładowanie reguł
sudo udevadm control --reload-rules
sudo udevadm trigger --subsystem-match=i2c-dev

# 4. Dodanie bieżącego użytkownika do grupy
sudo usermod -aG i2c "$USER"
```

Następnie **wyloguj się i zaloguj ponownie** (restart samej aplikacji nie wystarczy — nowa grupa jest przypisywana przy logowaniu). Weryfikacja:

```bash
ls -l /dev/i2c-*
# crw-rw---- root i2c /dev/i2c-...

id
# powinno zawierać i2c

ddcutil detect
# powinno wypisać podłączone monitory

.venv/bin/python -c "import screen_brightness_control as sbc; print(sbc.list_monitors()); print(sbc.get_brightness())"
```

Po tej konfiguracji `get_brightness` i `set_brightness` powinny działać bez `sudo`. Jeśli `ddcutil detect` nadal nic nie widzi, sprawdź:

- czy DDC/CI jest włączone w OSD monitora,
- czy kabel/dock/KVM przepuszcza DDC/CI,
- czy reguła udev została zastosowana: `udevadm info -a -n /dev/i2c-0`.

Na Windowsie ten krok nie jest potrzebny — `screen_brightness_control` używa WMI/VCP przez sterownik grafiki.

Zmiana głośności i jasności domyślnie prosi o zgodę (`write` → `ask`). Aby uniknąć pytania przy każdej zmianie, można dodać allowlistę w `data/settings.json`:

```json
{
  "tool_policies": {
    "set_volume": "allow",
    "set_brightness": "allow"
  }
}
```

### Zgody i pytania agenta

Gdy polityka narzędzia to `ask`, agent zatrzymuje wykonanie i wysyła zdarzenie `approval_required` z:

- `id` zgody,
- nazwą narzędzia i źródłem (`builtin`/MCP),
- etykietami ryzyka,
- bezpiecznymi argumentami (sekrety są maskowane, a treść plików/kodu nie jest pokazywana — tylko długość i liczba linii),
- czasem wygaśnięcia.

GUI pokazuje modal z wyborem „Odmów” / „Zezwól raz” / „Zezwól w sesji”. Dodatkowo w bąbelku pojawia się inline karta zgody, więc decyzję można podjąć nawet gdyby modal nie został zauważony. CLI robi to samo w terminalu. `allow_session` obowiązuje dla danego narzędzia do końca sesji czatu (reset czatu/modelu lub restart aplikacji).

Obok bloku „Proces myślenia” GUI pokazuje trwałe badge użytych narzędzi/MCP z etykietami ryzyka i statusem (oczekuje / wykonano / błąd / odmowa). Przy odmowie lub błędzie badge pokazuje też kod przyczyny (np. `invalid_arguments`, `user_denied`). Badge są zapisywane w historii czatu bez argumentów wywołania.

Po odmowie, timeoucie albo rozłączeniu klienta agent dostaje ustrukturyzowany wynik toola (`success=false`, `result.denied=true`, kod np. `user_denied`, `approval_timeout`, `client_disconnected`) i może kontynuować rozmowę bez prób obejścia odmowy.

Jeśli model po wyniku narzędzia zwróci tylko proces myślenia albo pustą treść, agent wykonuje jedną próbę ponowienia przez `ChatNoTools` z instrukcją odpowiedzi. Pusta wiadomość assistant nie trafia do kontekstu. Gdy ponowienie też nic nie zwróci, GUI pokazuje czytelny komunikat zamiast ciszy.

Jeśli model zapisze wywołanie narzędzia jako JSON w treści zamiast użyć `tool_calls`, agent loguje ostrzeżenie, czyści wersję roboczą odpowiedzi w GUI i wykonuje jedną korektę z prośbą o prawdziwy `tool_calls`. JSON nie jest automatycznie wykonywany. Jeśli korekta też się nie uda, GUI pokazuje błąd.

Diagnostyka w logach serwera pokazuje `Tool prepare` (polityka, wymagana zgoda, kod odmowy), `Approval required`, `Approval decision` oraz `Tool result` — bez argumentów wywołania i sekretów.

Agent może też użyć narzędzia `ask_user`, aby zadać pytanie z 2–6 opcjami. Domyślnie GUI i CLI pozwalają też dopisać własną odpowiedź (`allow_custom`); timeout/rozłączenie zwraca wynik `cancelled`.

### Logi i audit

Logi diagnostyczne trafiają do `data/logs/app.log` (`$CHAT_DATA_DIR/logs/app.log`) lub do ścieżki z `NLP_LOG_FILE`. Plik jest rotowany (5 MB × 3) i ma uprawnienia `0600`. Zawiera m.in. start runtime, `Context budget` (rozmiar kontekstu, rezerwa, tokeny narzędzi), `Tool prepare`, `Approval required`, `Approval decision`, `Tool result`, timeouty i informację o tekstowym tool callu — bez argumentów i sekretów. Samo „thinking” nie jest zapisywane do pliku.

Dla małych okien modelu (np. 4096 tokenów) schematy narzędzi i prompt narzędziowy są automatycznie kompaktowane: model dostaje skrócone opisy i strukturę parametrów, a pełne opisy pozostają w rejestrze i GUI. Można też uruchomić Ollamę z większym kontekstem, np. `OLLAMA_CONTEXT_LENGTH=8192 ollama serve`.

Decyzje oraz operacje `destructive` są zapisywane osobno w `data/audit/tool_audit.jsonl` (JSONL, uprawnienia `0600`). Wpis zawiera m.in. czas UTC, narzędzie, ryzyko, decyzję, `chat_id` i `approval_id`. **Nie zawiera argumentów, treści plików, kodu ani wyników narzędzi.**

### Nowe endpointy API

- `GET /api/tools` — publiczne metadane narzędzi (ryzyko, polityka, źródło) i dozwolone katalogi;
- `PUT /api/tools/policies` — zapis `tool_policies` i `tool_risk_policies`;
- `POST /api/approvals/{id}` — `{"decision": "allow_once" | "allow_session" | "deny"}`;
- `POST /api/questions/{id}` — odpowiedź na `ask_user` (`answer`, opcjonalnie `option_index`, `cancelled`).

Kody błędów: `404` dla nieznanego ID, `409` dla już rozstrzygniętego, `410` dla wygasłego.

### Konfiguracja MCP

Serwer MCP może mieć `risk` (domyślnie `["external"]`) oraz `tools.ask`. Narzędzia z `tools.ask` są rejestrowane, ale wymagają zgody; `tools.deny` nadal blokuje rejestrację.

Obsługiwane transporty: dotychczasowe `stdio` oraz `http` / `streamable-http`
(Streamable HTTP, endpoint np. `/mcp`). Przykład lokalny:
`config/mcp_http.example.json`. Oba transporty mogą występować w jednym pliku.
Instrukcja, uwierzytelnianie i ograniczenia: [HTTP MCP](docs/HTTP_MCP.md).
API headless włącza MCP jawnie przez `NLP_MCP_CONFIG=/ścieżka/do/mcp.json`;
bez tej zmiennej nadal uruchamia się bez MCP.

### Wstrzykiwanie zależności i testy

`ModelProvider` jest strukturalnym interfejsem metod konsumowanych przez `AgentFlow`. Obecny `OllamaHandler` realizuje ten kontrakt i udostępnia `close()`. `create_provider` buduje adapter z konfiguracją czasu i klucza. `AgentFlow`/`OllamaAgent` przyjmują `provider`; domyślna ścieżka dla dotychczasowych wywołań używa fabryki zamiast tworzenia konkretnego handlera wewnątrz flow. Runtime dostarcza fabrykę osobnych providerów dla sesji agenta, aby rozmowy nie nadpisywały sobie wyboru modelu. Każdy korzysta z tego samego rejestru narzędzi co jego flow.

```python
from core.api import create_app
from core.main import build_api_runtime
from core.RuntimeConfig import RuntimeConfig
from handlers.ToolHandle import ToolHandle

# fake_provider_factory(config, tools) zwraca obiekt zgodny z ModelProvider.
app = create_app(runtime_factory=lambda: build_api_runtime(
    RuntimeConfig(),
    provider_factory=fake_provider_factory,
    tool_factory=ToolHandle,
))
```

API zamyka runtime utworzony przez własny lifespan. Jeśli dostanie istniejący `runtime=...`, jego właściciel (np. desktopowy main) zamyka go sam. `AppRuntime.close()` jest idempotentne. Klienci providera są przechowywani do końca życia runtime i wtedy zamykani; długotrwałe serwery z bardzo dużą liczbą sesji mogą wymagać późniejszego usprawnienia usuwania nieaktywnych klientów.

```sh
python -m pip install pytest httpx
python -m pytest tests -q
```

Testy headless używają atrapy providera i rzeczywistej pętli AgentFlow oraz ASGI/TestClient. Nie wymagają działającej Ollamy ani bibliotek audio. Testują m.in. lifespan, zamykanie, dwie niezależne aplikacje, niedostępny model, ochronę sekretów, timeout adaptera, workspace i import bez opcjonalnych bibliotek GUI/audio. `tests/test_chat_recovery.py` pokrywa dodatkowo wyłączony/milczący model, urwany strumień, timeout zgody, późnego workera, ponowienie odpowiedzi oraz odzyskanie GUI/CLI po timeoucie. `tests/test_path_scopes.py` sprawdza odczyt poza workspace, zapis tylko w dozwolonych katalogach i zarządzanie listą katalogów przez API.

## Integracje aplikacji (#71)

Konfigurowalne adaptery aplikacji współpracują z obecnym agentem i zgodami.
Pierwsza integracja: odczyt GitHub Issues i opcjonalne tworzenie po zatwierdzeniu.
Konfiguracja bez sekretów: `config/applications.example.json`; aktywacja przez
`NLP_APPLICATIONS_CONFIG`. MCP pozostaje dostępne przez istniejący mechanizm,
również opcjonalnie w API przez `NLP_MCP_CONFIG`.

[Instrukcja uruchomienia i dodania aplikacji](docs/INTEGRATIONS.md) ·
[Wyniki sprawdzenia i ograniczenia](reports/INTEGRATIONS_VALIDATION.md) ·
[Rzeczywista demonstracja JSON](reports/integration_demo.json)

## Weryfikacja mówcy (#106)

Opcjonalny `core/VoiceAuth.py` porównuje głos z lokalnie zarejestrowanym profilem
(CAM++ / Sherpa-ONNX na CPU). Instalacja, rejestracja, test własnego głosu i
ograniczenia: [docs/VOICE_AUTH.md](docs/VOICE_AUTH.md). Włączenie w GUI/CLI:
`NLP_VOICE_AUTH=1`; model i profil muszą być przygotowane wcześniej. Moduł nie
wykrywa odtwarzania nagrań/deepfake i nie zastępuje silnego uwierzytelniania.
