# Raport checklisty GUI: konfiguracja modeli i przepływy czatu

## Środowisko

- System: Windows 11 Pro, wersja `10.0.26200`, build `26200`.
- Python: `3.15.0`; pytest: `9.2.0`.
- GUI/API: `http://127.0.0.1:8765/`, uruchomione z `--no-audio`.
- Lokalny provider Ollama był dostępny; sprawdzane modele: `qwen3:4b` i
  `llama3.2:latest`.
- Przepływy vision i zgód na narzędzia sprawdzono również z deterministycznym
  providerem testowym. Wyników tych nie należy traktować jako walidacji
  zachowania prawdziwego modelu.

## Testy automatyczne

Wykonano:

```text
python -m pytest tests/testContextTrim.py -q
5 passed

python -m pytest tests/test_context_budget.py -q
4 passed

python -m pytest tests/testContextTrim.py tests/test_context_budget.py tests/test_headless_api.py tests/test_webgui_tools.py tests/test_webgui_attachments.py tests/test_main.py tests/test_agent_vision.py tests/test_mermaid_diagrams.py tests/test_prompt_builder.py tests/testAgentFlow.py -q
97 passed

py -3.12 -X utf8 -m pytest tests/test_agent_vision.py tests/test_main.py tests/test_headless_api.py tests/test_mermaid_diagrams.py -q
49 passed
```

`git diff --check` nie zgłosił błędów.

## Wyniki ręcznej checklisty

| Scenariusz | Wynik | Warunki i uwagi |
|---|---|---|
| Wybór modelu A → B, zapis, nowe zapytanie, odświeżenie | **Zaliczone** | W trybie desktopowym zapisano `llama3.2:latest` po `qwen3:4b`. Nowe zapytanie zwróciło odpowiedź, a log backendu potwierdził `Sending request to llama3.2:latest`. Po odświeżeniu selektor nadal wskazywał `llama3.2:latest`; potwierdzono to ponownie po ostatnim odświeżeniu strony. |
| Zablokowana konfiguracja | **Zaliczone** | W trybie headless GUI wyłącza selektory i pokazuje powód blokady; API odrzuca zmianę. Reguła backendu nie jest obchodzona. |
| Model zapisany, ale niedostępny na liście; pusta lista | **Zaliczone** | Zachowano model z ustawień, dodano go do selektora i pokazano informację o niedostępności. Pusta lista ma stan objaśniający zamiast pustego/niejednoznacznego wyboru. |
| Utrata połączenia z providerem | **Zaliczone** | GUI pokazuje błąd pobierania modeli; nie przedstawia niepowodzenia jako poprawnej pustej listy. |
| Odrzucona zmiana modelu | **Zaliczone** | Po zasymulowanym błędzie HTTP 400 oba selektory wracają do aktualnego modelu backendu, a komunikat błędu pozostaje widoczny. |
| Zwykły tekst | **Zaliczone** | Na `llama3.2:latest` nowe zapytanie „Odpowiedz jednym słowem: gotowe” zwróciło `gotowe`. |
| Narzędzie — odmowa i akceptacja | **Zaliczone** | GUI z deterministycznym providerem: odmowa zwróciła `user_denied`, jednorazowa zgoda wykonała testową operację. Rzeczywisty `qwen3:4b` wygenerował też poprawny `tool_calls` po zwiększeniu timeoutu do 300 s. |
| Załącznik z modelem bez vision | **Zaliczone** | Lokalny model bez vision zwrócił HTTP 415; GUI pokazało czytelny komunikat o braku obsługi vision. |
| Załącznik z modelem vision | **Zaliczone** | Pobranie i test modelu `llava:7b` przeszły przez Ollama API: obraz został odebrany i model odpowiedział po polsku. `llama3.2-vision:11b` wykrywa vision, ale lokalna wersja Ollamy nie uruchamia architektury `mllama`. |
| Diagram Mermaid | **Zaliczone** | Dodano tolerancję odpowiedzi i fallback dla bezpośredniego źródła Mermaid. Rzeczywisty `llama3.2:latest` przez aplikacyjny adapter zwrócił poprawny blok ` ```mermaid` z `flowchart LR`. |
| Stop | **Zaliczone** | Zatrzymanie generowania w GUI pokazało „Zatrzymałeś tę odpowiedź”. |
| Przełączenie i usunięcie czatu | **Zaliczone** | Przełączono czaty i usunięto testowy czat po potwierdzeniu. |
| Zapis ustawień | **Zaliczone** | Zmieniono i zapisano motyw, a następnie przywrócono poprzednią wartość; oba zapisy zwróciły HTTP 200. |
| Głos (STT/TTS) | **Zaliczone częściowo** | Pod Pythonem 3.12 mikrofon USB/Realtek został uruchomiony przez `RealSTT`; 2-sekundowe nagranie ciszy poprawnie zakończyło się `SilenceDetectedError`. Piper pobrał model Gosia i odtworzył polską próbkę TTS. Faster-Whisper przetworzył plik WAV po pinie `av<13`. Pełny test słownego polecenia użytkownika przez mikrofon nie był wykonywany. |

## Pozostałe problemy i kroki odtworzenia

### Mermaid: naprawiony

Naprawiono ekstrakcję obiektów JSON otoczonych prose, tagami `<think>` oraz bloki
z bezpośrednim źródłem Mermaid. Rzeczywiste żądanie do `llama3.2:latest`
zakończyło się poprawnym blokiem `flowchart LR`.

### Timeout narzędzia przez `qwen3:4b`: naprawiony

Domyślny timeout providera został zwiększony z 60 s do 300 s i pozostaje
konfigurowalny przez `NLP_REQUEST_TIMEOUT`. Rzeczywista próba z `qwen3:4b`
zakończyła się poprawnym `tool_calls` z nazwą `search_web` i argumentem JSON.

### Zatrzymanie TTS w trybie `--no-audio`: naprawione

`POST /api/tts/stop` zwraca teraz `200 {"ok": true, "audio_enabled": false}`.
Frontend nie wysyła żądania TTS, gdy audio jest zablokowane. Testy API dla
`/api/stt/start`, `/api/stt/stop`, `/api/tts/speak` i `/api/tts/stop` przechodzą.
