# Poprawa wycinania obiektów ze zdjęć (#98)

Kontynuacja [oceny z #85](OCENA_WYCINANIA.md). Te same zdjęcia, ramki wzorcowe, model i skrypt.

## Wynik

| `qwen3.5:9b`, trafienie = IoU ≥ 0,5 | Przed | Po |
|---|---|---|
| Zdjęcia oryginalne | 6/42 (14%) | **39/42 (93%)** |
| Zdjęcia 1000×1000 | 10/42 (24%) | **39/42 (93%)** |
| Twarze, oryginalne | 3/18 | 18/18 |
| Twarze, 1000×1000 | 3/18 | 17/18 |
| Średnie IoU, oryginalne (brak wycinka = 0) | 0,19 | 0,85 |
| Średnie IoU, 1000×1000 | 0,28 | 0,86 |
| Brak wycinka, oryginalne | 13/42 | 0/42 |
| Brak wycinka, 1000×1000 | 15/42 | 0/42 |
| Zły wycinek, oryginalne | 23/42 | 3/42 |
| Zły wycinek, 1000×1000 | 17/42 | 3/42 |
| Średni czas przebiegu, oryginalne | 12,7 s | 4,8 s |

„Przed” to `main` c040ae5 zmierzony ponownie 12.12.2026, bo od #85 zmienił się zestaw narzędzi. W #85 było 6/42 i 16/42.

Szczegóły ostatniej wersji: [oryginalne](crop_98_qwen3.5-9b.md), [1000×1000](crop_98_qwen3.5-9b_1000x1000.md).

## Przyczyny błędów

1. **Model zgadywał współrzędne w środku rozmowy.** Ten sam model, zapytany osobno tylko o ramkę obiektu, trafił w 13 z 14 zdjęć oryginalnych i 14 z 14 w wersji 1000×1000 (po jednej próbie). Widzi więc dobrze, przeszkadzał kontekst agenta.
2. **Model nie znał skali.** Do modelu trafia tylko 60 pierwszych znaków opisu narzędzia, a informacja o pikselach była dalej.
3. **Zapowiedź zamiast działania.** Domyślny prompt każe potwierdzać polecenia słowami „Oczywiście, już się tym zajmuję”. Model często na tym kończył turę.

## Co zmieniono

- `crop_image` ma nowy parametr `object` (co wyciąć). Ramkę ustala osobne, krótkie zapytanie do tego samego modelu (`AgentFlow.LocateObject`). Gdy obiektu nie ma, narzędzie zwraca błąd i nie tworzy pliku.
- Wycinanie po pikselach działa jak dotąd, gdy użytkownik sam poda współrzędne.
- Zasada „od razu wywołaj `crop_image`” jest doklejana do prompta tylko wtedy, gdy w rozmowie są obrazy.
- Ta sama zasada każe przekazać opis w całości. Wcześniej model skracał „całego kota” do „kot” i ramka obejmowała tylko część zwierzęcia.
- Jeśli model mimo to tylko zapowie wycięcie i nie wywoła `crop_image`, agent raz mu o tym przypomina (`_OnlyAnnouncedCrop` w `AgentFlow`). Nie robi tego po odmowie, pytaniu do użytkownika ani nieudanym `crop_image`.
- Gdy model przy wycinaniu po opisie pominie albo przekręci `attachment_id`, a zdjęcie jest tylko jedno (w bieżącej wiadomości albo w całym czacie), narzędzie samo je bierze. Przy kilku zdjęciach nadal zwraca błąd.
- Limit czasu dla `crop_image(object=...)` to co najmniej 60 s zamiast 10 s, bo narzędzie czeka na model.

Przypomnienie jest wysyłane jako wiadomość użytkownika. W osobnym teście z zapowiedzią podstawioną na sztywno (30 prób na wariant) wiadomość systemowa zawiodła w 6 próbach, w tym 4 razy model odesłał pustą odpowiedź, a wiadomość użytkownika w żadnej. Przypomnienia nie ma w historii rozmowy.

Sprawdzona i odrzucona wersja pośrednia: skala 0–1000 w argumentach i podgląd wycinka z jedną poprawką. Dała 15/42 i 17/42, a poprawki w serii oryginalnej nie podnosiły IoU (średnio 0,24 przed i po).

### Polecenie „Wytnij całego kota” (C07, oryginał)

| Polecenie | Przed zmianą zasady | Po |
|---|---|---|
| „Wytnij kota.” | 0/3 | 1/10 |
| „Wytnij całego kota.” | 0/3 | 9/10 |
| „Wytnij całego kota, razem z tułowiem i ogonem.” | 2/3 | 9/10 |
| „Wytnij całego kota od uszu po ogon, nie tylko głowę.” | 1/3 | 10/10 |

Te próby zrobiono osobno i nie są wliczone do głównej tabeli na początku raportu.

## Osobne modele (YOLO, detektor twarzy)

Nie dodano. Wycinek był trafny w 39 z 42 prób na oryginałach i w 39 z 42 na 1000×1000. Na oryginałach wszystkie 3 złe wycinki to ten sam przypadek (C07), a na 1000×1000 zawiódł opis przekazany do narzędzia, nie samo szukanie ramki.

## Co nadal zawodzi

- **C07 (kot obok psa, oryginał):** przy zwykłym „Wytnij kota” 0/3, ramka obejmuje tylko część kota. Pomaga „całego kota”. Na 1000×1000 3/3.
- **Zmieniony opis (3 z 84, wszystkie na 1000×1000):** model dopisał coś od siebie („myszka na podkładzie myszkowym” w C09, „…z tabliczką 45 MPH” w C11) albo pominął część polecenia („osoba po prawej” zamiast twarzy w C15). W poprzedniej serii tego nie było, więc może to być skutek uboczny nowej zasady.
- **C14 (psa nie ma):** 5/6 dobrze, raz powstał fałszywy wycinek.

## Ograniczenia

- Wyniki wahają się między seriami o kilka prób. Łącznie trafień było 16/84 przed zmianami, 72/84 z samym parametrem `object`, 76/84 po dodaniu ponawiania, 79/84 po obsłudze zgubionego ID i 78/84 w wersji końcowej (opis w całości). Największą poprawę dał więc `object`, a późniejsze różnice są niewielkie.
- W dwóch ostatnich seriach model ani razu nie zgubił identyfikatora, więc przejmowanie jedynego zdjęcia sprawdzają tylko testy automatyczne.
- Jeden model, 3 próby na przypadek, 15 przypadków. Treść zasady poprawiano po obejrzeniu wyników na tych samych zdjęciach, więc na nowych wynik może być niższy.
- Skala 0–1000 w osobnym zapytaniu jest sprawdzona tylko na `qwen3.5:9b`. Inne modele mogą podawać ramki inaczej.
- Benchmark omija GUI i pytanie o zgodę. W GUI sprawdzono ręcznie, po jednej próbie i jeszcze przed zmianą zasady o pełnym opisie: wycięcie po zgodzie, odmowę, brak obiektu, drugie polecenie w tej samej rozmowie, ponowienie (zapowiedź podstawiona na sztywno) i odczyt z historii. Wszystko zadziałało.
