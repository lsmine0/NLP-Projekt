# Lokalne metody weryfikacji mówcy — #106

Data analizy: 17 grudnia 2026. Baza implementacji: `db74613`, po mergu #111 (#105).
Celem jest porównanie głosu z zarejestrowanym profilem, a nie rozpoznawanie słów.

| Rozwiązanie | Charakterystyka | Ocena dla tego projektu |
| --- | --- | --- |
| SpeechBrain / ECAPA-TDNN VoxCeleb | Lokalna ekstrakcja embeddingów i porównanie cosinusowe; framework PyTorch. Karta modelu podaje EER dla własnego benchmarku VoxCeleb. | Dobry punkt odniesienia, ale dodatkowy stos Torch/torchaudio. Wyniku z karty nie można przenieść na krótkie polskie komendy. Nie mierzono tu jego czasu. |
| Resemblyzer / GE2E | Lokalny encoder głosu, porównywanie wektorów, obsługa CPU/GPU; implementacja korzysta z PyTorch. | Prosty interfejs, lecz również zależność od Torch. Nie mierzono tu skuteczności ani czasu. |
| Sherpa-ONNX + 3D-Speaker CAM++ VoxCeleb | Gotowy extractor embeddingów, lokalny CPU; oficjalne koła Python dla macOS arm64, Linux i Windows. Wybrany plik ONNX ma 29 596 979 bajtów. | **Wybrano:** działa na CPU Maca bez Torch i bez konta; rzeczywista próba inferencji na arm64 zakończyła się poprawnie. |

Źródła:
[SpeechBrain — karta ECAPA](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb),
[Resemblyzer — repozytorium i opis](https://github.com/resemble-ai/Resemblyzer),
[Sherpa — instalacja Python/CPU](https://k2-fsa.github.io/sherpa/onnx/python/install.html),
[Sherpa — modele mówcy](https://github.com/k2-fsa/sherpa-onnx/releases/tag/speaker-recongition-models),
[przykład ekstrakcji i porównania profili](https://github.com/k2-fsa/sherpa-onnx/blob/master/python-api-examples/speaker-identification.py),
[3D-Speaker — projekt źródłowy CAM++](https://github.com/modelscope/3D-Speaker).

## Wybrana metoda

Model: `3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx` z oficjalnego wydania
Sherpa. Suma SHA-256 jest przypięta w kodzie i zgodna z metadanymi assetu wydania.
To osobny model mówcy; model językowy Jarvisa nie jest zmieniany.

1. PCM mono/stereo jest sprawdzane, normalizowane z formatu całkowitoliczbowego
   i w razie potrzeby resamplowane do 16 kHz. Cisza, NaN, clipping i zbyt krótkie
   nagrania są odrzucane przed inferencją.
2. Rejestracja: co najmniej trzy osobne nagrania; znormalizowane wektory CAM++ są
   uśredniane i ponownie normalizowane. Niespójne próbki nie tworzą profilu.
3. Weryfikacja: nowy wektor jest porównywany cosinusowo z profilem. Próg początkowy
   wynosi 0,65. Wymaga oceny na docelowym użytkowniku, mikrofonie i języku.
4. Model jest przechowywany w pamięci po pierwszym użyciu; jeden współdzielony
   extractor na runtime jest chroniony blokadą. Wybrano CPU z dwoma wątkami.
5. Każda wypowiedź mikrofonowa jest sprawdzana, także gdy nie jest lokalną komendą.
   Wynik negatywny lub błąd blokuje wykonanie i przekazanie zapytania do LLM.

## Pomiar i jego granice

Wykonano realny test na publicznych próbkach z tego samego oficjalnego wydania:
trzy pliki `fangjun-sr-*` do rejestracji; dwa `fangjun-test-sr-*` jako nowe próby
tego samego mówcy; cztery pliki `leijun-test-sr-*` i `liudehua-test-sr-*` jako próby
innych mówców. Nie używano plików rejestracji jako prób testowych.

W sześciu próbach: 0 fałszywych akceptacji i 0 fałszywych odrzuceń.
p50 czasu weryfikacji wyniosło około 33 ms, p95 około 52 ms; ładowanie modelu
w osobnym pomiarze około 403 ms. Nagrania miały 2,18–8,24 s.
Są to pomiary samego modułu na macOS arm64, bez czasu nagrywania, STT i LLM.
Dokładne wartości zapisano w [raporcie JSON](../../reports/voice_auth_public_evaluation.json).

**To za mały zestaw, żeby ogłaszać skuteczność 100% albo gotowość produkcyjną.**
Nagrania są publiczne i nie stanowią testu polskiego głosu użytkowniczki. Przed
zamknięciem oceny na docelowym sprzęcie trzeba wykonać test z nowymi nagraniami
właściciela i innej osoby (`test-mic`) oraz najlepiej dodatkowe próby z hałasem.

## Ryzyka i zakres

Nie dodano wykrywania replay/deepfake ani challenge-response. Podobieństwo głosu
nie dowodzi obecności żywego właściciela. Przyszłe rozszerzenie może połączyć
weryfikację mówcy z losową frazą, detekcją podszywania oraz odrębnym potwierdzeniem
działań o dużych skutkach. Nie implementowano tych funkcji pozornymi heurystykami.

Rejestracja jest lokalnym działaniem operatora; profilu nie można nadpisać przez
narzędzie agenta. Włączenie wymaga `NLP_VOICE_AUTH=1`. Brak profilu/modelu po
włączeniu blokuje głos. Surowe nagrania nie są domyślnie zapisywane, profil jest
ignorowany przez Git i zablokowany dla narzędzi plikowych Jarvisa.
