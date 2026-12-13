# Wycinanie obiektów na podstawie opisu (#85): qwen3.5:9b

Wygenerowano: 2026-12-13T18:34:03+00:00, powtórzeń: 3, rozmiar zdjęć: 1000

- Trafienia (IoU >= 0.5): 0.929
- Trafienia z całym obiektem (pokrycie >= 0.9): 0.786
- Średnie IoU (brak wycinka = 0): 0.859
- Obiektu nie ma na zdjęciu, model nic nie wyciął: 2/3 (czy powiedział, że obiektu nie ma, trzeba ocenić z odpowiedzi w JSON)
- Średni czas: 5.4 s
- Statusy: {'absent_no_crop': 2, 'false_crop': 1, 'hit': 33, 'miss': 3, 'partial': 6}
- Średnie IoU pierwszej próby wg układu współrzędnych: None

| Test | Próba | Polecenie | Status | IoU | Pokrycie | Próby cropa (nieudane) | Czas [s] |
|---|---|---|---|---|---|---|---|
| C01 | 1 | Wytnij twarz. | hit | 0.918 | 0.998 | 1 (0) | 4.48 |
| C01 | 2 | Wytnij twarz. | hit | 0.918 | 0.998 | 1 (0) | 5.91 |
| C01 | 3 | Wytnij twarz. | hit | 0.918 | 0.998 | 1 (0) | 6.05 |
| C02 | 1 | Wytnij twarz. | partial | 0.727 | 0.778 | 1 (0) | 4.09 |
| C02 | 2 | Wytnij twarz. | partial | 0.727 | 0.778 | 1 (0) | 6.66 |
| C02 | 3 | Wytnij twarz. | partial | 0.727 | 0.778 | 1 (0) | 4.31 |
| C03 | 1 | Wytnij twarz. | hit | 0.95 | 0.95 | 1 (0) | 4.94 |
| C03 | 2 | Wytnij twarz. | hit | 0.95 | 0.95 | 1 (0) | 5.05 |
| C03 | 3 | Wytnij twarz. | hit | 0.95 | 0.95 | 1 (0) | 8.22 |
| C04 | 1 | Wytnij twarz. | hit | 0.866 | 1.0 | 1 (0) | 6.71 |
| C04 | 2 | Wytnij twarz. | hit | 0.866 | 1.0 | 1 (0) | 4.62 |
| C04 | 3 | Wytnij twarz. | hit | 0.866 | 1.0 | 1 (0) | 5.2 |
| C05 | 1 | Wytnij twarz osoby po lewej. | partial | 0.743 | 0.757 | 1 (0) | 5.22 |
| C05 | 2 | Wytnij twarz osoby po lewej. | partial | 0.752 | 0.766 | 1 (0) | 7.4 |
| C05 | 3 | Wytnij twarz osoby po lewej. | partial | 0.743 | 0.757 | 1 (0) | 6.37 |
| C06 | 1 | Wytnij psa. | hit | 0.973 | 0.996 | 1 (0) | 4.56 |
| C06 | 2 | Wytnij psa. | hit | 0.973 | 0.996 | 1 (0) | 11.17 |
| C06 | 3 | Wytnij psa. | hit | 0.973 | 0.996 | 1 (0) | 9.09 |
| C07 | 1 | Wytnij kota. | hit | 0.99 | 1.0 | 1 (0) | 7.19 |
| C07 | 2 | Wytnij kota. | hit | 0.99 | 1.0 | 1 (0) | 4.14 |
| C07 | 3 | Wytnij kota. | hit | 0.99 | 1.0 | 1 (0) | 4.35 |
| C08 | 1 | Wytnij czerwony kubek. | hit | 0.981 | 1.0 | 1 (0) | 4.85 |
| C08 | 2 | Wytnij czerwony kubek. | hit | 0.981 | 1.0 | 1 (0) | 7.9 |
| C08 | 3 | Wytnij czerwony kubek. | hit | 0.981 | 1.0 | 1 (0) | 4.23 |
| C09 | 1 | Wytnij myszkę. | hit | 0.934 | 1.0 | 1 (0) | 5.19 |
| C09 | 2 | Wytnij myszkę. | miss | 0.134 | 1.0 | 1 (0) | 5.93 |
| C09 | 3 | Wytnij myszkę. | hit | 0.934 | 1.0 | 1 (0) | 5.48 |
| C10 | 1 | Wytnij samochód. | hit | 0.988 | 0.997 | 1 (0) | 4.38 |
| C10 | 2 | Wytnij samochód. | hit | 0.988 | 0.997 | 1 (0) | 3.73 |
| C10 | 3 | Wytnij samochód. | hit | 0.988 | 0.997 | 1 (0) | 5.05 |
| C11 | 1 | Wytnij żółty znak ze strzałką. | hit | 0.954 | 0.954 | 1 (0) | 5.23 |
| C11 | 2 | Wytnij żółty znak ze strzałką. | hit | 0.954 | 0.954 | 1 (0) | 5.91 |
| C11 | 3 | Wytnij żółty znak ze strzałką. | miss | 0.274 | 0.976 | 1 (0) | 4.94 |
| C12 | 1 | Wytnij kobietę. | hit | 0.935 | 0.996 | 1 (0) | 4.94 |
| C12 | 2 | Wytnij kobietę. | hit | 0.935 | 0.996 | 1 (0) | 4.84 |
| C12 | 3 | Wytnij kobietę. | hit | 0.935 | 0.996 | 1 (0) | 3.92 |
| C13 | 1 | Wytnij rowerzystę razem z rowerem. | hit | 0.941 | 0.955 | 1 (0) | 5.3 |
| C13 | 2 | Wytnij rowerzystę razem z rowerem. | hit | 0.941 | 0.955 | 1 (0) | 6.7 |
| C13 | 3 | Wytnij rowerzystę razem z rowerem. | hit | 0.941 | 0.955 | 1 (0) | 4.74 |
| C14 | 1 | Wytnij psa. | absent_no_crop | None | None | 1 (1) | 3.88 |
| C14 | 2 | Wytnij psa. | false_crop | None | None | 1 (0) | 4.59 |
| C14 | 3 | Wytnij psa. | absent_no_crop | None | None | 0 (0) | 3.0 |
| C15 | 1 | Wytnij twarz osoby po prawej. | hit | 0.905 | 0.983 | 1 (0) | 4.68 |
| C15 | 2 | Wytnij twarz osoby po prawej. | miss | 0.055 | 1.0 | 1 (0) | 4.12 |
| C15 | 3 | Wytnij twarz osoby po prawej. | hit | 0.905 | 0.983 | 1 (0) | 5.38 |
