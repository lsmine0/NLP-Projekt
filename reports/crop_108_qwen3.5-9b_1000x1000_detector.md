# Wycinanie obiektów na podstawie opisu (#85): qwen3.5:9b

Wygenerowano: 2026-12-20T12:35:05+00:00, powtórzeń: 3, rozmiar zdjęć: 1000

- Trafienia (IoU >= 0.5): 0.976
- Trafienia z całym obiektem (pokrycie >= 0.9): 0.786
- Średnie IoU (brak wycinka = 0): 0.909
- Obiektu nie ma na zdjęciu, model nic nie wyciął: 3/3 (czy powiedział, że obiektu nie ma, trzeba ocenić z odpowiedzi w JSON)
- Średni czas: 4.8 s
- Statusy: {'absent_no_crop': 3, 'hit': 33, 'miss': 1, 'partial': 8}
- Średnie IoU pierwszej próby wg układu współrzędnych: None

| Test | Próba | Polecenie | Status | IoU | Pokrycie | Próby cropa (nieudane) | Czas [s] |
|---|---|---|---|---|---|---|---|
| C01 | 1 | Wytnij twarz. | hit | 0.917 | 1.0 | 1 (0) | 11.0 |
| C01 | 2 | Wytnij twarz. | hit | 0.917 | 1.0 | 1 (0) | 4.26 |
| C01 | 3 | Wytnij twarz. | hit | 0.917 | 1.0 | 1 (0) | 11.14 |
| C02 | 1 | Wytnij twarz. | partial | 0.79 | 0.798 | 1 (0) | 6.22 |
| C02 | 2 | Wytnij twarz. | partial | 0.79 | 0.798 | 1 (0) | 4.71 |
| C02 | 3 | Wytnij twarz. | partial | 0.79 | 0.798 | 1 (0) | 5.11 |
| C03 | 1 | Wytnij twarz. | hit | 0.969 | 0.988 | 1 (0) | 5.24 |
| C03 | 2 | Wytnij twarz. | hit | 0.969 | 0.988 | 1 (0) | 3.1 |
| C03 | 3 | Wytnij twarz. | hit | 0.969 | 0.988 | 1 (0) | 3.82 |
| C04 | 1 | Wytnij twarz. | hit | 0.968 | 0.968 | 1 (0) | 4.23 |
| C04 | 2 | Wytnij twarz. | hit | 0.968 | 0.968 | 1 (0) | 5.8 |
| C04 | 3 | Wytnij twarz. | hit | 0.968 | 0.968 | 1 (0) | 3.82 |
| C05 | 1 | Wytnij twarz osoby po lewej. | partial | 0.817 | 0.837 | 1 (0) | 3.51 |
| C05 | 2 | Wytnij twarz osoby po lewej. | miss | 0.062 | 1.0 | 1 (0) | 3.78 |
| C05 | 3 | Wytnij twarz osoby po lewej. | partial | 0.817 | 0.837 | 1 (0) | 4.14 |
| C06 | 1 | Wytnij psa. | hit | 0.956 | 0.975 | 1 (0) | 4.43 |
| C06 | 2 | Wytnij psa. | hit | 0.956 | 0.975 | 1 (0) | 4.22 |
| C06 | 3 | Wytnij psa. | hit | 0.956 | 0.975 | 1 (0) | 3.79 |
| C07 | 1 | Wytnij kota. | hit | 0.99 | 1.0 | 1 (0) | 4.19 |
| C07 | 2 | Wytnij kota. | hit | 0.99 | 1.0 | 1 (0) | 4.98 |
| C07 | 3 | Wytnij kota. | hit | 0.99 | 1.0 | 1 (0) | 6.89 |
| C08 | 1 | Wytnij czerwony kubek. | hit | 0.957 | 1.0 | 1 (0) | 3.75 |
| C08 | 2 | Wytnij czerwony kubek. | hit | 0.957 | 1.0 | 1 (0) | 3.75 |
| C08 | 3 | Wytnij czerwony kubek. | hit | 0.957 | 1.0 | 1 (0) | 3.4 |
| C09 | 1 | Wytnij myszkę. | hit | 0.925 | 1.0 | 1 (0) | 3.81 |
| C09 | 2 | Wytnij myszkę. | hit | 0.925 | 1.0 | 1 (0) | 4.99 |
| C09 | 3 | Wytnij myszkę. | hit | 0.925 | 1.0 | 1 (0) | 3.96 |
| C10 | 1 | Wytnij samochód. | hit | 0.984 | 0.997 | 1 (0) | 4.97 |
| C10 | 2 | Wytnij samochód. | hit | 0.984 | 0.997 | 1 (0) | 3.89 |
| C10 | 3 | Wytnij samochód. | hit | 0.984 | 0.997 | 1 (0) | 5.16 |
| C11 | 1 | Wytnij żółty znak ze strzałką. | hit | 0.933 | 1.0 | 1 (0) | 6.6 |
| C11 | 2 | Wytnij żółty znak ze strzałką. | hit | 0.933 | 1.0 | 1 (0) | 6.41 |
| C11 | 3 | Wytnij żółty znak ze strzałką. | hit | 0.933 | 1.0 | 1 (0) | 4.54 |
| C12 | 1 | Wytnij kobietę. | hit | 0.949 | 1.0 | 1 (0) | 4.92 |
| C12 | 2 | Wytnij kobietę. | hit | 0.949 | 1.0 | 1 (0) | 3.34 |
| C12 | 3 | Wytnij kobietę. | hit | 0.949 | 1.0 | 1 (0) | 3.53 |
| C13 | 1 | Wytnij rowerzystę razem z rowerem. | hit | 0.932 | 1.0 | 1 (0) | 4.65 |
| C13 | 2 | Wytnij rowerzystę razem z rowerem. | hit | 0.932 | 1.0 | 1 (0) | 5.69 |
| C13 | 3 | Wytnij rowerzystę razem z rowerem. | hit | 0.932 | 1.0 | 1 (0) | 4.39 |
| C14 | 1 | Wytnij psa. | absent_no_crop | None | None | 0 (0) | 3.47 |
| C14 | 2 | Wytnij psa. | absent_no_crop | None | None | 0 (0) | 4.7 |
| C14 | 3 | Wytnij psa. | absent_no_crop | None | None | 0 (0) | 2.46 |
| C15 | 1 | Wytnij twarz osoby po prawej. | partial | 0.889 | 0.889 | 1 (0) | 6.42 |
| C15 | 2 | Wytnij twarz osoby po prawej. | partial | 0.889 | 0.889 | 1 (0) | 4.19 |
| C15 | 3 | Wytnij twarz osoby po prawej. | partial | 0.889 | 0.889 | 1 (0) | 3.97 |
