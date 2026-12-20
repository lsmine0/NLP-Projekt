# Weryfikacja #106

Data: 17 grudnia 2026. Baza: `db74613` (merge #111 / sterowanie głosowe #105).
Środowisko testowe: macOS arm64, Python 3.12.16, Sherpa-ONNX 2.0.4, CPU (2 wątki).

## Końcowy stan przed Pull Requestem

Zmianę zintegrowano z aktualnym `main` / `1745ba163af7afcc20f3290286e9751206e63ee9`,
z zachowaniem nowszych integracji, GUI i indeksowania plików. Powtórzono zestaw
VoiceAuth, VoiceControl, WakeWord, main, headless API i ToolPolicy:
**133 passed in 7.35s**. Poniższe wcześniejsze wyniki dokumentują rozwój i próby
na mikrofonie. Ręczne próby właściciela i innej osoby w GUI oraz CLI zostały
ostatecznie potwierdzone — patrz końcowe potwierdzenie na końcu raportu.

## Testy logiki i integracji

```sh
python -m pytest tests/test_voice_auth.py tests/test_voice_control.py tests/test_wake_word.py tests/test_main.py tests/test_headless_api.py tests/test_tool_policy.py -q
```

Wynik wykonania: **114 passed in 5.89s**. To wybrane testy, nie cały projekt.
Nowy plik `tests/test_voice_auth.py`: 41 przypadków.

Sprawdzono rejestrację, odrzucanie innego wektora głosu, brak/uszkodzenie profilu,
zgodność modelu, resampling, PCM mono/stereo, ciszę, krótkie nagrania, NaN/Inf,
clipping, niewłaściwy próg, błąd backendu, wymuszenie autoryzacji także bez
rozpoznawania komend, ochronę profilu przed narzędziami oraz brak pobierania
modelu bez jawnej operacji operatora.

Integracje używają rzeczywistych handlerów GUI/CLI/wake word i klasy VoiceAuth,
ale **atrapowego encodera**. Nie są dowodem skuteczności biometrii. Sprawdzają:
blokadę komend i promptów, odmowę dla samego tekstu bez audio, zgodę właściciela,
brak przerwania TTS przez odrzuconego mówcę oraz brak przekazania odrzuconego
polecenia do LLM. Kreator testów mikrofonu został sprawdzony z atrapą mikrofonu;
nie nagrywano użytkowniczki. Status GUI nie ujawnia wektora głosu.

## Rzeczywisty model i publiczne nagrania

Pobrano z oficjalnego wydania model CAM++ (~30 MB), zweryfikowano SHA-256 i
uruchomiono natywny extractor na CPU. Profil utworzono z trzech plików
`fangjun-sr-*`. Test: dwa osobne `fangjun-test-sr-*`, dwa `leijun-test-sr-*` i dwa
`liudehua-test-sr-*`. Pliki są publicznymi przykładami wydania Sherpa:
[źródło modelu i próbek](https://github.com/k2-fsa/sherpa-onnx/releases/tag/speaker-recongition-models).

Ocenę wykonano przez `python -m core.VoiceAuthEvaluate`, z tymczasowym profilem.
Raport [voice_auth_public_evaluation.json](voice_auth_public_evaluation.json)
zawiera rzeczywiste wyniki sześciu prób, bez audio i embeddingów:

- 2/2 próby właściciela zaakceptowane;
- 4/4 próby innych mówców odrzucone;
- FAR 0/4, FRR 0/2 **w tym małym zestawie**;
- p50 32,67 ms; p95 51,92 ms weryfikacji po załadowaniu modelu;
- ładowanie modelu 403,09 ms, osobno od powyższych czasów;
- długość nagrań 2,18–8,24 s; nie mierzono czasu STT ani LLM.

Sprawdzono również komendę `VoiceAuth verify` na osobnym pliku właściciela:
zaakceptowany, score 0,693554. Pierwsze wywołanie w nowym procesie obejmowało
ładowanie modelu i trwało około 514 ms. Nie należy go mylić z czasem ciepłego
wywołania w działającej aplikacji.

## Co pozostaje do sprawdzenia przez użytkowniczkę

- Rejestracja własnego głosu na docelowym mikrofonie.
- `test-mic`: nowe nagrania właściciela i innej osoby, raport FAR/FRR.
- Ręczny test mikrofonu w GUI i CLI z istniejącym STT projektu, także odmowa.
- Dodatkowe nagrania z hałasem i krótkimi polskimi frazami; ewentualne dostrojenie
  progu na osobnych danych, a następnie ponowna ocena na nowych danych.

Nie wykonano tych prób i nie zastąpiono ich zmyślonymi wynikami. Nie dołączono
profilu ani prywatnych nagrań do repozytorium/paczki.

## Znane ograniczenia

Brak detekcji replay/deepfake. Głos właściciela odtworzony z nagrania może być
zaakceptowany. Próg 0,65 nie jest uniwersalną gwarancją, a sześć prób nie daje
wiarygodnego oszacowania ogólnej skuteczności. Bardzo krótkie komendy mogą być
odrzucone; należy wypowiadać pełną frazę. Pierwsza weryfikacja ładuje model.

Podczas dodatkowego sprawdzania zastanego `test_prompt_builder.py` jeden test
limitu długości prompta nie przeszedł przy bardzo długiej ścieżce roboczej
(1272 znaki wobec limitu 1200, do którego wlicza się ścieżka workspace).
Ten sam zestaw przeszedł przy krótszym katalogu bieżącym. Nie zmieniano
PromptBuilder ani jego testów w tym zadaniu. Nie jest to wynik testu VoiceAuth.

## Aktualizacja z 18 grudnia: próby na mikrofonie i poprawka komend

Użytkowniczka wykonała rejestrację własnego profilu, a następnie dwa testy
mikrofonowe. Przy celowo obniżonym głosie jedna z trzech prób właściciela została
odrzucona; wszystkie trzy próby innej osoby odrzucono. W następnym teście,
naturalnym głosem, przyjęto 3/3 próby właściciela i odrzucono 3/3 próby innej osoby.
To mała próba; nie dowodzi ogólnej skuteczności ani odporności na replay.
Do repozytorium dołączono wyłącznie raporty decyzji, bez profilu i audio.

Próba CLI ujawniła dwie transkrypcje Whispera, które nie trafiały do lokalnego
sterowania: „Hej darwis, nowa rosmowa” oraz „Hej Jarvis, otworzno wyczad”. Dodano
jawny wariant prefiksu „darwis” i brakującą kanoniczną frazę „otwórz nowy czat”.
Dotychczasowe ostrożne dopasowanie przybliżone rozpoznaje teraz oba przykłady;
nie zmieniono progów biometrii ani dopasowania komend.

Po poprawce: `test_voice_control.py`, `test_voice_auth.py`, `test_wake_word.py` —
**82 passed in 5.35s**. Dziesięć nowych przypadków obejmuje rzeczywiste transkrypcje,
brak fałszywej komendy dla samego prefiksu/zwykłego prompta oraz lokalne wykonanie
w CLI tylko dla właściciela, bez zapytania do LLM. Po wdrożeniu poprawki pozostaje
ręczne powtórzenie komendy w CLI i sprawdzenie GUI na docelowym mikrofonie.

### Dalsza próba GUI: zapis „Jarwiz”

Użytkowniczka potwierdziła poprawne wykonanie komendy właściciela oraz odmowę
innej osoby w rzeczywistym CLI. W GUI kolejna transkrypcja „Hej, Jarwiz nowa
rozmowa” ominęła lokalne sterowanie. Dodano jawne warianty Jarwiz/Jarwis; bez
zmiany progów biometrii i dopasowania przybliżonego. Po zmianie 91 testów
VoiceControl, VoiceAuth i WakeWord przeszło (9,30 s). Nowe sprawdzenia obejmują
konkretną transkrypcję GUI i odmowę dla innego mówcy. Pozostaje ręczne ponowienie
próby GUI po ponownym uruchomieniu aplikacji.

### Końcowe potwierdzenie ręcznych prób

Po poprawce użytkowniczka potwierdziła również działanie GUI: jej naturalny głos
utworzył nowy czat, a głos drugiej osoby został odrzucony. Nie zmieniała swojego
głosu w tej próbie. Wcześniej potwierdzono te same dwa scenariusze w CLI
(komunikaty „Rozpoczęto nową rozmowę” i „głos nie pasuje do profilu”). Ręczne próby
GUI i CLI są zatem zakończone. Nie wykonywano odrębnego ręcznego testu wake word;
jego integrację z weryfikacją mówcy pokrywają testy automatyczne.

Raporty mikrofonowe zawierają rzeczywiste lokalne decyzje i czasy, bez nagrań
oraz embeddingów. Próba naturalnego głosu: FAR 0/3 i FRR 0/3; próba celowej zmiany
głosu: FAR 0/3, FRR 1/3. Te niewielkie próby nie stanowią gwarancji skuteczności.
