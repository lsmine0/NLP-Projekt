# Sprawdzenie zadania #71 — 29.11.2026

Podstawa: `main` **8ccf8b1**, osobna gałąź `issue-71-app-integrations`. macOS, Python 3.12, MCP 2.3.0, lokalna Ollama `qwen3:4b`. Zależności testowe w osobnym środowisku; testy offline nie wysyłają zmian do GitHuba.

## Nowa funkcja

```sh
python -m pytest tests/test_applications.py -q
```

**31 passed.** Sprawdzono: dwa niezależne adaptery testowe, konfigurację, nazwy bez kolizji, walidację przed zgodą, standardowy wynik, rzeczywisty AgentFlow, przekazanie wyniku modelowi, odmowę, timeout i anulowanie zgody, nowe parametry i izolację czatów, odrzucenie zgody sesyjnej na zapis, brak ponawiania, błędy HTTP i brak tokenu. Testy API wykonują `/api/chat` oraz rozstrzygają zgodę przez `/api/approvals/...` w czasie trwania strumienia; potwierdzają wykonanie raz albo brak wykonania po odmowie. Zmiany GitHuba w testach mają atrapowy transport.

## Regresja

```sh
python -m pytest tests --ignore=tests/testSTTHandle.py --ignore=tests/testTTSHandle.py --ignore=tests/tts -k 'not test_webgui_streams_search_web_approval_and_drops_extra_args' -q
```

**233 passed, 2 skipped, 1 deselected.** Dwa pominięcia to istniejące próby zależne od `OLLAMA_TEST_MODEL`. Testy/manualne programy audio pominięto. Wyłączony test `search_web` ma znany problem z rozstrzyganiem zgody po zbuforowaniu całego strumienia przez TestClient; repozytorium ma osobną poprawkę w PR #76. Nie deklarujemy pełnego przejścia wszystkich testów repozytorium.

Dodatkowo uruchomiono starsze pliki, których nazwy nie pasują do domyślnego wzorca `test_*.py`:

```sh
python -m pytest tests/testCodeTools.py tests/testContextTrim.py tests/testFileTools.py tests/testMathTools.py tests/testAudioAdapters.py -q
```

**73 passed, 1 failed.** `tests/testContextTrim.py::test_ensure_context_budget` zgłasza `AttributeError: '_FakeOllama' object has no attribute '_EstimateToolTokens'`. Osobne uruchomienie tego samego testu na czystym **main 8ccf8b1** odtworzyło identyczny błąd. Jest to wcześniej opisany problem zadania #67; nie zmieniano tego testu ani implementacji budżetu w ramach #71.

## Prawdziwy model i prawdziwa aplikacja

```sh
python -m integrations.demo --model qwen3:4b --approve-read --output reports/integration_demo.json
```

**Kod wyjścia 0, `read_verified: true`, brak błędów.** Pełny przebieg trwał **55,031 s**, wykonanie narzędzia według zdarzenia AgentFlow **435 ms**. To pojedyncza próba, nie benchmark wydajności.

Model wybrał `app_github_read_issue(number=71)`, odczyt przeszedł istniejący mechanizm zgody i prawdziwe API GitHuba. Wynik narzędzia miał `success: true`. Odpowiedź:

> Tytuł: Mechanizm integracji agenta z aplikacjami zewnętrznymi
> Link: https://github.com/lsmine0/NLP-Projekt/issues/71

Demonstracja korzystała wyłącznie z publicznego odczytu, bez tokenu; zapis był wyłączony. Rzeczywistego tworzenia Issue nie wykonywano. Plik JSON zawiera faktyczne zdarzenia, wynik oraz odpowiedź, nie wygenerowane przykładowe rezultaty. W demonstracji flaga `--approve-read` stanowiła zgodę na wskazany odczyt.

## Granice sprawdzenia

Nie wykonano ręcznej oceny okna zgody w GUI ani próby na innym systemie operacyjnym. Automatycznie sprawdzono zgodę, jej podgląd i odmowę przez API/AgentFlow. Odtworzenie lokalne i instrukcja dodania aplikacji: `docs/INTEGRATIONS.md`.
