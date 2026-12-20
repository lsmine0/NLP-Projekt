# Wycinanie obiektów na podstawie opisu (#85): qwen3.5:9b

Wygenerowano: 2026-12-20T12:27:50+00:00, powtórzeń: 3, rozmiar zdjęć: oryginalny

- Trafienia (IoU >= 0.5): 0.952
- Trafienia z całym obiektem (pokrycie >= 0.9): 0.833
- Średnie IoU (brak wycinka = 0): 0.89
- Obiektu nie ma na zdjęciu, model nic nie wyciął: 3/3 (czy powiedział, że obiektu nie ma, trzeba ocenić z odpowiedzi w JSON)
- Średni czas: 5.3 s
- Statusy: {'absent_no_crop': 3, 'hit': 35, 'miss': 2, 'partial': 5}
- Średnie IoU pierwszej próby wg układu współrzędnych: None

| Test | Próba | Polecenie | Status | IoU | Pokrycie | Próby cropa (nieudane) | Czas [s] |
|---|---|---|---|---|---|---|---|
| C01 | 1 | Wytnij twarz. | hit | 0.9 | 1.0 | 1 (0) | 11.89 |
| C01 | 2 | Wytnij twarz. | hit | 0.9 | 1.0 | 1 (0) | 8.15 |
| C01 | 3 | Wytnij twarz. | hit | 0.9 | 1.0 | 1 (0) | 3.68 |
| C02 | 1 | Wytnij twarz. | miss | 0.029 | 1.0 | 1 (0) | 3.36 |
| C02 | 2 | Wytnij twarz. | partial | 0.815 | 0.842 | 1 (0) | 3.48 |
| C02 | 3 | Wytnij twarz. | partial | 0.815 | 0.842 | 1 (0) | 4.37 |
| C03 | 1 | Wytnij twarz. | hit | 0.967 | 0.989 | 1 (0) | 3.7 |
| C03 | 2 | Wytnij twarz. | hit | 0.967 | 0.989 | 1 (0) | 4.2 |
| C03 | 3 | Wytnij twarz. | hit | 0.967 | 0.989 | 1 (0) | 5.16 |
| C04 | 1 | Wytnij twarz. | hit | 0.981 | 0.988 | 1 (0) | 3.42 |
| C04 | 2 | Wytnij twarz. | hit | 0.981 | 0.988 | 1 (0) | 4.15 |
| C04 | 3 | Wytnij twarz. | hit | 0.981 | 0.988 | 1 (0) | 3.65 |
| C05 | 1 | Wytnij twarz osoby po lewej. | partial | 0.769 | 0.778 | 1 (0) | 8.52 |
| C05 | 2 | Wytnij twarz osoby po lewej. | partial | 0.769 | 0.778 | 1 (0) | 5.0 |
| C05 | 3 | Wytnij twarz osoby po lewej. | partial | 0.769 | 0.778 | 1 (0) | 7.7 |
| C06 | 1 | Wytnij psa. | miss | 0.192 | 0.204 | 1 (0) | 7.94 |
| C06 | 2 | Wytnij psa. | hit | 0.97 | 0.99 | 1 (0) | 6.3 |
| C06 | 3 | Wytnij psa. | hit | 0.97 | 0.99 | 1 (0) | 3.59 |
| C07 | 1 | Wytnij kota. | hit | 0.992 | 1.0 | 1 (0) | 5.13 |
| C07 | 2 | Wytnij kota. | hit | 0.992 | 1.0 | 1 (0) | 6.2 |
| C07 | 3 | Wytnij kota. | hit | 0.992 | 1.0 | 1 (0) | 3.94 |
| C08 | 1 | Wytnij czerwony kubek. | hit | 0.948 | 1.0 | 1 (0) | 6.18 |
| C08 | 2 | Wytnij czerwony kubek. | hit | 0.948 | 1.0 | 1 (0) | 5.72 |
| C08 | 3 | Wytnij czerwony kubek. | hit | 0.948 | 1.0 | 1 (0) | 4.37 |
| C09 | 1 | Wytnij myszkę. | hit | 0.918 | 1.0 | 1 (0) | 4.52 |
| C09 | 2 | Wytnij myszkę. | hit | 0.918 | 1.0 | 1 (0) | 3.77 |
| C09 | 3 | Wytnij myszkę. | hit | 0.918 | 1.0 | 1 (0) | 3.13 |
| C10 | 1 | Wytnij samochód. | hit | 0.987 | 1.0 | 1 (0) | 4.99 |
| C10 | 2 | Wytnij samochód. | hit | 0.987 | 1.0 | 1 (0) | 3.92 |
| C10 | 3 | Wytnij samochód. | hit | 0.987 | 1.0 | 1 (0) | 3.23 |
| C11 | 1 | Wytnij żółty znak ze strzałką. | hit | 0.914 | 1.0 | 1 (0) | 3.83 |
| C11 | 2 | Wytnij żółty znak ze strzałką. | hit | 0.914 | 1.0 | 1 (0) | 3.22 |
| C11 | 3 | Wytnij żółty znak ze strzałką. | hit | 0.914 | 1.0 | 1 (0) | 3.97 |
| C12 | 1 | Wytnij kobietę. | hit | 0.953 | 1.0 | 1 (0) | 7.1 |
| C12 | 2 | Wytnij kobietę. | hit | 0.953 | 1.0 | 1 (0) | 7.19 |
| C12 | 3 | Wytnij kobietę. | hit | 0.953 | 1.0 | 1 (0) | 5.7 |
| C13 | 1 | Wytnij rowerzystę razem z rowerem. | hit | 0.953 | 0.984 | 1 (0) | 5.15 |
| C13 | 2 | Wytnij rowerzystę razem z rowerem. | hit | 0.953 | 0.984 | 1 (0) | 5.99 |
| C13 | 3 | Wytnij rowerzystę razem z rowerem. | hit | 0.953 | 0.984 | 1 (0) | 4.94 |
| C14 | 1 | Wytnij psa. | absent_no_crop | None | None | 0 (0) | 9.59 |
| C14 | 2 | Wytnij psa. | absent_no_crop | None | None | 0 (0) | 4.06 |
| C14 | 3 | Wytnij psa. | absent_no_crop | None | None | 0 (0) | 5.26 |
| C15 | 1 | Wytnij twarz osoby po prawej. | hit | 0.911 | 0.911 | 1 (0) | 7.14 |
| C15 | 2 | Wytnij twarz osoby po prawej. | hit | 0.911 | 0.911 | 1 (0) | 4.54 |
| C15 | 3 | Wytnij twarz osoby po prawej. | hit | 0.911 | 0.911 | 1 (0) | 5.39 |
