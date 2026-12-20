# Weryfikacja mówcy — #106

Moduł sprawdza **kto mówi**, a STT nadal rozpoznaje **co powiedziano**.
Model LLM projektu pozostaje bez zmian. Wybrano lokalny CAM++ (3D-Speaker)
przez Sherpa-ONNX na CPU. Po jednorazowym pobraniu modelu do weryfikacji głosu
nie potrzeba sieci, konta ani GPU. Model ma około 30 MB.

## Instalacja i pierwsze sprawdzenie na Macu

W Terminalu, w folderze projektu:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-api.txt -r requirements-voice-auth.txt pytest httpx
python -m pytest tests/test_voice_auth.py tests/test_voice_control.py tests/test_wake_word.py -q
```

Te testy sprawdzają logikę, profil i integrację z GUI/CLI/wake word. Wektory głosu,
mikrofon i model językowy w testach integracyjnych są atrapowe. Rzeczywisty model
mówcy sprawdzono osobno — zobacz raport walidacji.

Pobierz model mówcy (jednorazowo, około 30 MB):

```sh
python -m core.VoiceAuth download-model
```

Plik jest instalowany atomowo po sprawdzeniu przypiętej sumy SHA-256. Aplikacja
nie pobiera go samoczynnie przy imporcie, uruchomieniu ani pierwszej komendzie.

## Rejestracja własnego głosu

```sh
python -m core.VoiceAuth enroll
```

Program poprosi o trzy nagrania po sześć sekund. Każde rozpoczyna się dopiero po
naciśnięciu Enter. Na macOS zaakceptuj dostęp Terminala do mikrofonu, jeśli pojawi
się pytanie. Mów własnym głosem, różne pełne zdania, w cichym miejscu. W każdej
próbce powinno być przynajmniej 1,5 sekundy wyraźnej mowy; zalecane jest mówienie
przez większość sześciu sekund. Próbki muszą pochodzić od tej samej osoby.

Zapisywany jest uśredniony, znormalizowany wektor głosu w
`data/voice_auth/owner.json`, wraz z identyfikatorem modelu i liczbą próbek.
**Surowe nagrania nie są zapisywane.** Katalog ma uprawnienia 700, profil 600.
Profil jest danymi biometrycznymi: pozostaje lokalnie i nie powinien trafić na GitHub.
Katalog jest ignorowany przez Git i chroniony przed narzędziami plikowymi agenta.

Dostępna jest również rejestracja z własnych osobnych plików WAV/FLAC:

```sh
python -m core.VoiceAuth enroll probka1.wav probka2.wav probka3.wav
```

Zastąpienie istniejącego profilu wymaga lokalnej opcji `enroll --replace`.
Profil można usunąć przez `python -m core.VoiceAuth delete-profile`.
Żadna z tych operacji nie jest zarejestrowana jako narzędzie agenta ani komenda
głosowa. Konfiguracji autoryzacji nie można zmienić wypowiedzianą komendą.

## Test własnego głosu i innej osoby

```sh
python -m core.VoiceAuth test-mic
```

Potrzebne są dwie osoby: właściciel profilu i inna osoba, świadomie biorąca udział
w teście. Program poprosi o trzy **nowe** wypowiedzi właściciela, a potem trzy
wypowiedzi drugiej osoby. Nie udawaj innego głosu i nie odtwarzaj próbek użytych
przy rejestracji. Powiedz pełną frazę, np. „Hej Jarvis, otwórz nowy czat i poczekaj
na moje polecenie”. Program nagrywa po cztery sekundy, każdorazowo po Enter.

Do `reports/voice_auth_microphone.json` trafiają tylko decyzje, wyniki podobieństwa,
czasy i oczekiwana etykieta próby — bez dźwięku i wektora profilu.

- FAR: odsetek prób innej osoby błędnie zaakceptowanych.
- FRR: odsetek prób właściciela błędnie odrzuconych.

Nie poprawiaj ręcznie wyników. Odrzucenie właściciela też jest wynikiem testu.
Domyślny próg 0,65 jest punktem startowym, nie gwarancją. Jeśli dostrajasz próg,
użyj osobnych nagrań do strojenia i kolejnych, niewidzianych nagrań do oceny.
Obniżenie progu zwiększa ryzyko przyjęcia obcego głosu.

## Włączenie w GUI i CLI

Sama instalacja i rejestracja nie włączają automatycznie blokowania głosu.
Uruchom aplikację z jawną flagą środowiska:

```sh
NLP_VOICE_AUTH=1 python -m core.main --cli
# albo GUI:
NLP_VOICE_AUTH=1 python -m core.main --gui
```

To uruchomienie wymaga istniejącego środowiska audio projektu z zadania #105.
Gdy nie masz STT, doinstaluj `faster-whisper`; GUI dodatkowo wymaga `pywebview`.
Wake word nadal wymaga dotychczasowych zależności `openwakeword` i jego modelu.
Moduł VoiceAuth nie zmienia tych komponentów ani nie zastępuje STT/wake word.
Pierwsze uruchomienie STT może osobno pobrać model transkrypcji.

W CLI użyj `/voice`, nagraj pełną frazę i naciśnij Enter; `/listen` korzysta
z istniejącego nasłuchiwania. W GUI użyj mikrofonu lub wake word. W ustawieniach
sekcja „Głos” pokazuje stan weryfikacji. Autoryzacja dotyczy zarówno lokalnych
komend („nowy czat”, „zezwól”), jak i wypowiadanych zapytań do LLM.

Próg można jawnie ustawić przy uruchomieniu:

```sh
NLP_VOICE_AUTH=1 NLP_VOICE_AUTH_THRESHOLD=0.65 python -m core.main --cli
```

Polecenia modułu używają `--threshold 0.65` **przed** podkomendą.
Katalog danych można wskazać przez `CHAT_DATA_DIR` w aplikacji oraz przez
`--data-dir` przed podkomendą narzędzia; w obu miejscach musi być ten sam.

## Zachowanie przy odmowie i błędzie

- Brak profilu, modelu, audio, uszkodzony profil/model lub błąd inferencji blokują
  polecenie przy włączonej autoryzacji. Nie ma awaryjnego przepuszczania komend.
- Wyłączenie `voice_control_enabled` wyłącza tylko dopasowywanie komend, a nie
  sprawdzanie tożsamości. Wypowiedziane zapytanie do LLM nadal wymaga weryfikacji.
- Endpoint `/api/voice/command` z samym tekstem nie dostarcza próbki głosu i przy
  aktywnej autoryzacji nie może zastąpić zweryfikowanego audio.
- W trybie wake word używany jest bufor komendy z poprzedzającym ją nagraniem.
  Samo wykrycie wake word nie przerywa TTS przed potwierdzeniem głosu.
- Odrzucone nagranie nie wykonuje akcji i nie jest przekazywane jako polecenie
  do LLM. Zgody na narzędzia pozostają częścią dotychczasowego brokera.
- Próbki krótsze niż 1 sekunda lub z mniej niż około 0,7 s wyraźnego sygnału są
  odrzucane. Zamiast bardzo krótkiego „stop” powiedz „Hej Jarvis, zatrzymaj mowę”.
  Długość wejścia jest ograniczona do 30 sekund.
- Tekst wpisany klawiaturą działa jak wcześniej. Biometria zabezpiecza ścieżkę
  mikrofonową, nie służy do logowania do systemu ani ochrony przed lokalnym
  administratorem, który może zmienić pliki/zmienne środowiskowe.

## Ograniczenia biometrii

To eksperymentalna weryfikacja podobieństwa mówcy, **bez detekcji odtwarzania
nagrania i deepfake**. Nagranie prawdziwego właściciela może zostać zaakceptowane.
Nie należy traktować tego modułu jako samodzielnego silnego uwierzytelnienia.
Próg, mikrofon, hałas, język i długość wypowiedzi wpływają na wynik. Pomiar energii
odrzuca ciszę i część słabych nagrań, ale nie jest detektorem żywego człowieka.

## Ocena na własnym zestawie plików

`core.VoiceAuthEvaluate` używa prawdziwego modelu, tworzy tymczasowy profil i nie
nadpisuje profilu użytkownika. Manifest z relatywnymi ścieżkami:

```json
{
  "enrollment": ["owner_train_1.wav", "owner_train_2.wav", "owner_train_3.wav"],
  "trials": [
    {"file": "owner_new.wav", "expected": true},
    {"file": "other_new.wav", "expected": false}
  ]
}
```

```sh
python -m core.VoiceAuthEvaluate voice_auth_private/manifest.json --model-dir data/voice_auth --output reports/voice_auth_evaluation.json
```

Nagrania testowe nie mogą być nagraniami rejestracji (sprawdzana jest suma pliku).
Opcjonalne `max_seconds` przy próbie pozwala jawnie przetestować krótszy początek
wypowiedzi. Raport obejmuje FAR/FRR, odrzucenia jakościowe, czas ładowania modelu,
p50/p95 czasu weryfikacji i wyniki poszczególnych prób. Nie obejmuje czasu STT.

Research: [VOICE_AUTH_RESEARCH.md](research/VOICE_AUTH_RESEARCH.md).
Wyniki wykonanych sprawdzeń: [VOICE_AUTH_VALIDATION.md](../reports/VOICE_AUTH_VALIDATION.md).
