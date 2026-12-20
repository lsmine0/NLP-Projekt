# Wycinanie ze zdjęć: inne modele i osobny detektor (#108)

Kontynuacja [#98](OCENA_WYCINANIA_98.md). Te same zdjęcia, ramki wzorcowe i próg trafienia (IoU ≥ 0,5).

## Wynik

| `qwen3.5:9b` jako agent, 3 próby | #98: ramkę szuka model | #108: ramkę szuka detektor |
|---|---|---|
| Zdjęcia oryginalne | 39/42 | **40/42** |
| Zdjęcia 1000×1000 | 39/42 | **41/42** |
| Cały obiekt w wycinku, oryginalne | 0,69 | **0,83** |
| Średnie IoU, oryginalne | 0,85 | **0,89** |
| Średnie IoU, 1000×1000 | 0,86 | **0,91** |
| C07 (kot obok psa), oryginalne | 0/3 | **3/3** |
| C14 (psa nie ma), 1000×1000 | 2/3 | **3/3** |
| Średni czas przebiegu, oryginalne | 4,8 s | 5,3 s |

Wszystkie 3 chybienia z detektorem to błąd agenta, a nie detektora: do `crop_image` trafił zły opis („cały mężczyzna” zamiast twarzy, literówka „pes”, „cała osoba po lewej”). Ten sam rodzaj błędu opisano już w #98.

Szczegóły: [oryginalne](crop_108_qwen3.5-9b_detector.md), [1000×1000](crop_108_qwen3.5-9b_1000x1000_detector.md).

## 1. Czy rozwiązanie z #98 działa na innych modelach?

Nie. `LOCATE_PROMPT` prosi o `bbox_2d` w skali 0–1000, czyli o format, na którym trenowano modele Qwen3. Sam krok szukania ramki ([pomiar](locate_108_model.md), opis obiektu stały, jedna próba, temperatura 0):

| Model | Trafienia | Co zwraca |
|---|---|---|
| `qwen3.5:9b` | 13/14 | 0–1000, czyli nasz format |
| `qwen2.5vl:7b` | 2/14 | piksele obrazu przeskalowanego przez Ollamę |
| `gemma3:12b` | 0/14 | okrągłe liczby typu [100, 100, 899, 899], niezależne od zdjęcia |
| `moondream` | 0/14 | ułamki 0–1, ale ramki są złe także w tym układzie |

- **qwen2.5vl:** po ręcznym przeliczeniu (małe zdjęcia Ollama powiększa do ok. 800 tys. pikseli w wielokrotnościach 28 px) trafień jest 8/14, a przedmioty i zwierzęta (C06–C12) mają IoU 0,91–0,99. Twarze nadal są złe, bo model zaznacza całą osobę. Regułę przeskalowania odtworzono z tych samych danych, a nie z kodu Ollamy. Prompt bez narzuconej skali dał ten sam wynik.
- **gemma3:** z promptem bez skali też 0/14.
- **moondream:** z angielskim promptem zwraca puste odpowiedzi. To stara wersja z biblioteki Ollamy.
- `qwen2.5vl`, `gemma3` i `moondream` w Ollamie nie obsługują narzędzi, więc nie mogą być agentem, najwyżej samym lokalizatorem.

Wniosek: profile formatu pomogłyby tylko rodzinie Qwen. Zwykłe modele wizyjne spoza niej nie umieją wskazywać ramek.

## 2. Zabezpieczenie przed cichymi błędami

Przed #108 ramka w złym formacie kończyła się na jeden z dwóch sposobów. Piksele powyżej 1000 dawały „Nie znaleziono”, mimo że obiekt był na zdjęciu. Ułamki 0–1 przechodziły sprawdzenie i powstawał kilkupikselowy wycinek bez żadnego ostrzeżenia: na `moondream` w 14 z 14 przypadków.

Teraz `_ParseBox` zgłasza `LocateFormatError` dla ramek, w których wszystkie liczby są ≤ 1, krawędzie są odwrócone, wartości przekraczają skalę 0–1000 albo krótszy bok ma poniżej 0,5% obrazu. `crop_image` zwraca wtedy osobny komunikat i nic nie zapisuje. Zgadywanych ramek `gemma3` nie da się w ten sposób odróżnić, bo wyglądają jak poprawne.

## 3. Osobny detektor

Grounding DINO tiny (`IDEA-Research/grounding-dino-tiny`, przez `transformers`) dostaje zdjęcie i angielską nazwę obiektu, a zwraca ramki w pikselach. Format nie zależy od modelu czatu.

- **Opis po angielsku.** Model czatu dostaje sam opis, bez obrazu (`DETECTOR_QUERY_PROMPT`), i zwraca np. `{"object": "face", "position": "left"}`. Przez agenta z polskimi opisami detektor trafiał tylko 5/14.
- **Kierunek.** Detektor nie rozumie „po lewej”. Z całym zdaniem „face of the person on the left” gubił lewą twarz. Z samym „face.” widzi wszystkie trzy twarze grupy (wyniki 0,47–0,57), a kod wybiera skrajną ramkę (`pick_box`: left, right, top, bottom, center, largest).
- **Kolor.** Bez wyraźnej zasady model zamieniał „czerwony kubek” na „cup” i detektor brał inny kubek (C08: 0/3). Pomogła zasada „zachowaj cechy obiektu, np. kolor”.

Sam krok szukania ramki ([pomiar](locate_108_detector.md), tłumaczenie przez `qwen3.5:9b`): **14/14**, średnie IoU 0,93, ok. 0,3 s na zdjęcie razem z tłumaczeniem (pierwsze wywołanie ok. 8 s). Detektor zajmuje ok. 2 GB pamięci karty obok modelu czatu. Wczytanie trwa ok. 15 s, a pierwsze pobranie z Hugging Face to ok. 0,7 GB.

## Co zmieniono w aplikacji

- `handlers/DetectorHandle.py`: detektor wczytywany przy pierwszym użyciu, jeden na proces. Wczytywanie w tle rusza przy pierwszym zdjęciu w rozmowie.
- Ustawienie `crop_locator` z polem „Wycinanie ze zdjęć: kto szuka obiektu” w GUI:
  - `auto` (domyślnie): detektor, jeśli `torch` i `transformers` są zainstalowane. Po błędzie detektora (np. brak internetu przy pierwszym pobraniu) pyta model jak w #98.
  - `detector`: zawsze detektor. Gdy go brak, narzędzie zwraca komunikat z nazwami brakujących pakietów.
  - `model`: jak w #98.
- `requirements-detector.txt`: `torch` i `transformers` jako pakiety opcjonalne. Bez nich aplikacja działa jak przed #108.
- `CropBenchmark.py --locator` (domyślnie `model`, dla porównania z #85 i #98) oraz `benchmarks/locate_benchmark.py` do pomiaru samego lokalizatora. Pole `object` w `crop_cases.json` to opisy, które `qwen3.5:9b` przekazywał do `crop_image` w #98.

## Ograniczenia

- 15 przypadków. W pełnym przebiegu 3 próby, w pomiarze samego lokalizatora jedna próba.
- **Prompt był poprawiany na tych samych zdjęciach.** Pierwsza wersja `DETECTOR_QUERY_PROMPT` miała przykłady pokrywające się z testami („twarz osoby po lewej”, „czerwony kubek”) i dała 42/42. Ten wynik odrzucono, a przykłady zmieniono na spoza zestawu. Zasadę o kolorze dopisano po obejrzeniu C08. Na nowych zdjęciach wynik może być niższy.
- Tłumaczenie opisu sprawdzono tylko z `qwen3.5:9b`. Słabszy model czatu może tłumaczyć gorzej.
- `pick_box` wybiera według położenia środka ramki. Złożonych opisów („drugi kubek od lewej”, „pies za kotem”) nie obsługuje.
- Benchmark omija GUI i pytanie o zgodę. Ręczne sprawdzenie w GUI opisano niżej.
- Ścieżki bez pakietów `torch`/`transformers` i bez internetu przy pierwszym pobraniu sprawdzają tylko testy automatyczne (`tests/test_crop_locator.py`), nie GUI.

## Sprawdzenie w GUI

Jedna próba na każdy punkt, osobny katalog danych, `qwen3.5:9b`:

- Pole „Wycinanie ze zdjęć: kto szuka obiektu” pokazuje domyślnie „Automatycznie”. Wybór „Detektor obiektów” zapisuje się w `settings.json` jako `crop_locator: detector`.
- Zdjęcie grupy i „Wytnij twarz osoby po lewej.”: pytanie o zgodę dla `crop_image(object="twarz osoby po lewej")`, po zgodzie wycinek z twarzą osoby po lewej (ramka 862, 342, 994, 539). W logu: „Detektor obiektów … wczytany (cuda)”. Pierwsza odpowiedź przyszła po ok. 15 s, bo detektor się wczytywał.
- „Wytnij kota.” w tej samej rozmowie: model odpowiedział, że kota na zdjęciu nie ma, i nie wywołał narzędzia.

## Jak powtórzyć

Surowe wyniki (JSON z wywołaniami narzędzi i odpowiedziami modeli) nie są w repozytorium. Powstają przy każdym uruchomieniu obok raportów `.md`. Z nich pochodzą m.in. opisy, które agent przekazał do `crop_image` przy chybieniach, i surowe ramki modeli przytoczone wyżej.

```sh
python CropBenchmark.py --model qwen3.5:9b --images ../test_zdjecia --locator detector
python CropBenchmark.py --model qwen3.5:9b --images ../test_zdjecia --locator detector --square 1000
python benchmarks/locate_benchmark.py --images ../test_zdjecia --locator model --model qwen3.5:9b --model qwen2.5vl:7b --model gemma3:12b --model moondream
python benchmarks/locate_benchmark.py --images ../test_zdjecia --locator detector --model qwen3.5:9b
```

`CropBenchmark.py` zapisuje `reports/crop_qwen3.5-9b_detector*`; w repozytorium te raporty mają przedrostek `crop_108_`.

## Środowisko

`qwen3.5:9b` (Q4_K_M), Ollama 0.40.17, RTX 5070 Ti 16 GB, Windows 11, Python 3.11, torch 2.11.0+cu128, transformers 5.2.0, gałąź `108-cropowanie`.
