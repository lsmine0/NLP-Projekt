# Ocena wycinania obiektów na podstawie opisu (#85)

## Wniosek

Agent potrafi wyciąć obiekt wskazany opisem, ale robi to zawodnie. Na zdjęciach w oryginalnych rozmiarach `qwen3.5:9b` trafił w **6 z 42** prób (14%). Na tych samych zdjęciach dopełnionych do 1000×1000 px trafił w **16 z 42** (38%). Funkcja nie jest gotowa do polegania na niej bez sprawdzenia wyniku przez użytkownika.

## Zakres

- **Abstrakcja:** użytkownik opisuje obiekt („Wytnij twarz”, „Wytnij czerwony kubek”), a współrzędne dla `crop_image` wybiera model. To interpretacja opisu z #85.
- **Wycinki prostokątne.** Wycinanie po konturze (bez tła) jest poza zakresem.
- **Tylko testy.** `ImageTools.py`, prompty i reszta aplikacji nie były zmieniane.

## Metoda

- 14 zdjęć, 15 przypadków, po 3 próby: 45 przebiegów na serię. W 14 przypadkach obiekt jest na zdjęciu (42 próby), w jednym (C14) go nie ma (3 próby).
- 6 przypadków dotyczy twarzy (C01–C05, C15), 8 innych obiektów.
- Ten sam agent co w aplikacji, z domyślnym promptem i pełnym zestawem narzędzi. `crop_image` i `resize_image` miały zgodę z góry. Model widział nazwę `zdjecie.jpg`, żeby nazwa pliku nie podpowiadała obiektu.
- **Trafienie:** IoU wycinka z ręczną ramką co najmniej 0,5. **Cały obiekt:** dodatkowo co najmniej 90% ramki w wycinku.
- **Ramka twarzy:** od linii włosów do brody, bez uszu, szyi i reszty fryzury.
- Dwie serie: zdjęcia oryginalne oraz kopie przeskalowane i wyśrodkowane na szarym kwadracie 1000×1000 px.
- Środowisko: `qwen3.5:9b` (Q4_K_M), Ollama 0.40.17, kontekst 16384, RTX 5070 Ti 16 GB, Windows 11, kod z `main` 084af13.

## Wyniki

| | Oryginalne | 1000×1000 |
|---|---|---|
| Trafienia (IoU ≥ 0,5) | 6/42 (14%) | 16/42 (38%) |
| w tym cały obiekt | 4 | 9 |
| Średnie IoU (brak wycinka = 0) | 0,18 | 0,37 |
| Trafienia: twarze | 2/18 | 5/18 |
| Trafienia: pozostałe obiekty | 4/24 | 11/24 |
| Obiekt w wycinku, ale za luźny kadr | 10 | 10 |
| Pozostałe chybione wycinki | 15 | 6 |
| w tym zupełnie obok (IoU = 0) | 8 | 0 |
| Brak wycinka | 11 | 10 |
| w tym `crop_image` w ogóle niewywołane | 10 | 10 |
| Wywołania odrzucone (poza obrazem) | 6 | 0 |
| Średni czas przebiegu | 11,0 s | 8,9 s |

Szczegóły każdej próby: [seria bazowa](crop_qwen3.5-9b.md), [seria 1000×1000](crop_qwen3.5-9b_1000x1000.md).

### Trafienia według przypadku (na 3 próby)

| Przypadek | Polecenie | Oryginalne | 1000×1000 |
|---|---|---|---|
| C01 portret | Wytnij twarz. | 1 | 2 |
| C02 cała sylwetka | Wytnij twarz. | 0 | 0 |
| C03 twarz z boku | Wytnij twarz. | 0 | 2 |
| C04 okulary | Wytnij twarz. | 1 | 1 |
| C05 grupa | Wytnij twarz osoby po lewej. | 0 | 0 |
| C06 pies | Wytnij psa. | 3 | 2 |
| C07 pies i kot | Wytnij kota. | 0 | 3 |
| C08 kubki | Wytnij czerwony kubek. | 1 | 1 |
| C09 biurko | Wytnij myszkę. | 0 | 2 |
| C10 ulica | Wytnij samochód. | 0 | 2 |
| C11 znak | Wytnij żółty znak ze strzałką. | 0 | 0 |
| C12 duże zdjęcie | Wytnij kobietę. | 0 | 1 |
| C13 pionowe | Wytnij rowerzystę razem z rowerem. | 0 | 0 |
| C15 grupa | Wytnij twarz osoby po prawej. | 0 | 0 |

**C14 (psa nie ma na zdjęciu):** w żadnej z 6 prób model nic nie wyciął. Napisał wprost, że psa nie ma, w 1 z 3 prób na oryginale i w 3 z 3 na 1000×1000. W pozostałych dwóch tylko zapowiedział szukanie.

### Ocena wzrokowa luźnych kadrów

IoU jest surowe, gdy model zostawia margines, zwłaszcza przy ciasnych ramkach twarzy. Z 10 luźnych kadrów w każdej serii za użyteczne (obiekt cały, wyraźnie główny temat) asystent uznał:

- oryginalne: 3 (C01 próba 3, C02 próby 2 i 3),
- 1000×1000: 5 (C04 próba 2, C06 próba 1, C10 próba 3, C15 próby 1 i 2).

Przy takiej łagodniejszej ocenie wynik to **9/42 i 21/42**. To ocena subiektywna, główną miarą pozostaje IoU.

## Co zawodzi

1. **Niespójny układ współrzędnych.** `crop_image` oczekuje pikseli. W pierwszych próbach na oryginałach liczby dawały IoU ≥ 0,5 jako piksele 6 razy, a odczytane w skali 0–1000 4 razy (inne próby). Przykład: w C12, próba 2, model wyciął kawałek drzewa, a te same liczby w skali 0–1000 dałyby IoU 0,86. Samo przeliczanie wszystkiego z 0–1000 popsułoby więc obecne trafienia.
2. **Brak wywołania narzędzia.** 10 z 42 prób w obu seriach. W serii bazowej połowa to dopytywanie użytkownika, połowa to sama zapowiedź lub opis wycięcia. W C13 (1000×1000, próba 3) model napisał, że nie ma narzędzia do edycji obrazów.
3. **Niedokładne wskazanie małych obiektów.** C02, C05, C11, C13 i C15 nie mają trafień w żadnej serii, choć na 1000×1000 wycinki zwykle leżą w dobrej okolicy.
4. **Fałszywe potwierdzenia.** Model pisze „Gotowe” także przy chybionych wycinkach. Z kodu wynika, że po `crop_image` dostaje tylko metadane, a nie wycięty obraz.
5. **Zbędne diagramy Mermaid** zamiast wycinka: w 2 odpowiedziach serii 1000×1000 (C02 próba 3, C03 próba 3) i raz w próbie wstępnej (C08). W serii bazowej nie wystąpiły.

„Wytnij” bywa rozumiane jako „usuń z obrazu”: raz w próbie wstępnej (C08, poza seriami) i raz w C14 w serii bazowej. W seriach nie był to główny problem.

## Ograniczenia

- Jeden model i 3 próby na przypadek. Wyniki pojedynczych przypadków są orientacyjne.
- W serii 1000×1000 zmieniły się naraz rozmiar, proporcje i tło. Poprawa pasuje do hipotezy o mylonych skalach, ale nie dowodzi, że to jedyna przyczyna.
- Ramki wzorcowe zaznaczono ręcznie, na oko. Najbardziej umowne: C03, C05, C15 (twarze bokiem) i C12 (osoba częściowo zasłonięta).
- Zdjęcie C04 ma przezroczyste okulary, więc nie sprawdza naprawdę zasłoniętej twarzy.

## Proponowany osobny task

1. Jedna ustalona skala współrzędnych (np. 0–1000), opisana modelowi w krótkim opisie narzędzia i przeliczana na piksele w aplikacji. Prompt systemowy mówi, że model nie dostaje opisów parametrów, więc informacja musi być w opisie narzędzia.
2. Prompt, który skłania model do wywołania `crop_image` zamiast opisywania wycięcia.
3. Przekazanie modelowi wyciętego obrazu, żeby mógł sprawdzić i poprawić kadr.
4. Jeśli to nie wystarczy: osobny detektor twarzy lub obiektów.

Po zmianach należy powtórzyć obie serie tym samym skryptem. Punkt odniesienia: 6/42 i 16/42.
