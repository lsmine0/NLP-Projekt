# Wycinanie obiektów na podstawie opisu (#85): qwen3.5:9b

Wygenerowano: 2026-12-03T13:30:43+00:00, powtórzeń: 3, rozmiar zdjęć: 1000

- Trafienia (IoU >= 0.5): 0.381
- Trafienia z całym obiektem (pokrycie >= 0.9): 0.214
- Średnie IoU (brak wycinka = 0): 0.374
- Obiektu nie ma na zdjęciu, model nic nie wyciął: 3/3 (czy powiedział, że obiektu nie ma, trzeba ocenić z odpowiedzi w JSON)
- Średni czas: 8.9 s
- Statusy: {'absent_no_crop': 3, 'hit': 9, 'miss': 16, 'no_crop': 10, 'partial': 7}
- Średnie IoU pierwszej próby wg układu współrzędnych: {'pixels': 0.49, 'sent_image': 0.49, 'normalized_1000': 0.49}

| Test | Próba | Polecenie | Status | IoU | Pokrycie | Próby cropa (nieudane) | Czas [s] |
|---|---|---|---|---|---|---|---|
| C01 | 1 | Wytnij twarz. | hit | 0.719 | 1.0 | 1 (0) | 6.16 |
| C01 | 2 | Wytnij twarz. | hit | 0.577 | 0.988 | 1 (0) | 9.98 |
| C01 | 3 | Wytnij twarz. | no_crop | None | None | 0 (0) | 12.89 |
| C02 | 1 | Wytnij twarz. | no_crop | None | None | 0 (0) | 6.61 |
| C02 | 2 | Wytnij twarz. | miss | 0.219 | 0.278 | 1 (0) | 16.64 |
| C02 | 3 | Wytnij twarz. | no_crop | None | None | 0 (0) | 3.63 |
| C03 | 1 | Wytnij twarz. | hit | 0.64 | 0.985 | 1 (0) | 7.35 |
| C03 | 2 | Wytnij twarz. | hit | 0.611 | 0.924 | 1 (0) | 5.0 |
| C03 | 3 | Wytnij twarz. | no_crop | None | None | 0 (0) | 5.74 |
| C04 | 1 | Wytnij twarz. | hit | 0.623 | 1.0 | 1 (0) | 17.06 |
| C04 | 2 | Wytnij twarz. | miss | 0.437 | 1.0 | 1 (0) | 6.16 |
| C04 | 3 | Wytnij twarz. | no_crop | None | None | 0 (0) | 5.87 |
| C05 | 1 | Wytnij twarz osoby po lewej. | miss | 0.125 | 1.0 | 1 (0) | 13.13 |
| C05 | 2 | Wytnij twarz osoby po lewej. | miss | 0.073 | 1.0 | 1 (0) | 9.28 |
| C05 | 3 | Wytnij twarz osoby po lewej. | no_crop | None | None | 0 (0) | 3.51 |
| C06 | 1 | Wytnij psa. | miss | 0.449 | 1.0 | 1 (0) | 5.34 |
| C06 | 2 | Wytnij psa. | hit | 0.743 | 1.0 | 1 (0) | 9.07 |
| C06 | 3 | Wytnij psa. | partial | 0.725 | 0.87 | 1 (0) | 6.81 |
| C07 | 1 | Wytnij kota. | partial | 0.732 | 0.814 | 1 (0) | 5.7 |
| C07 | 2 | Wytnij kota. | partial | 0.601 | 0.609 | 1 (0) | 6.98 |
| C07 | 3 | Wytnij kota. | hit | 0.962 | 0.98 | 1 (0) | 4.83 |
| C08 | 1 | Wytnij czerwony kubek. | no_crop | None | None | 0 (0) | 19.34 |
| C08 | 2 | Wytnij czerwony kubek. | miss | 0.339 | 0.724 | 1 (0) | 15.86 |
| C08 | 3 | Wytnij czerwony kubek. | partial | 0.69 | 0.886 | 1 (0) | 7.76 |
| C09 | 1 | Wytnij myszkę. | partial | 0.641 | 0.884 | 1 (0) | 7.4 |
| C09 | 2 | Wytnij myszkę. | miss | 0.115 | 0.957 | 1 (0) | 8.8 |
| C09 | 3 | Wytnij myszkę. | hit | 0.782 | 0.949 | 1 (0) | 4.47 |
| C10 | 1 | Wytnij samochód. | partial | 0.755 | 0.787 | 1 (0) | 10.32 |
| C10 | 2 | Wytnij samochód. | hit | 0.894 | 0.933 | 1 (0) | 4.47 |
| C10 | 3 | Wytnij samochód. | miss | 0.419 | 0.946 | 1 (0) | 6.32 |
| C11 | 1 | Wytnij żółty znak ze strzałką. | miss | 0.344 | 0.537 | 1 (0) | 7.58 |
| C11 | 2 | Wytnij żółty znak ze strzałką. | no_crop | None | None | 0 (0) | 1.72 |
| C11 | 3 | Wytnij żółty znak ze strzałką. | miss | 0.352 | 0.616 | 1 (0) | 9.78 |
| C12 | 1 | Wytnij kobietę. | miss | 0.07 | 1.0 | 1 (0) | 26.45 |
| C12 | 2 | Wytnij kobietę. | no_crop | None | None | 0 (0) | 11.67 |
| C12 | 3 | Wytnij kobietę. | partial | 0.787 | 0.86 | 1 (0) | 4.36 |
| C13 | 1 | Wytnij rowerzystę razem z rowerem. | miss | 0.079 | 1.0 | 1 (0) | 6.87 |
| C13 | 2 | Wytnij rowerzystę razem z rowerem. | miss | 0.235 | 0.79 | 1 (0) | 6.55 |
| C13 | 3 | Wytnij rowerzystę razem z rowerem. | no_crop | None | None | 0 (0) | 38.4 |
| C14 | 1 | Wytnij psa. | absent_no_crop | None | None | 0 (0) | 3.84 |
| C14 | 2 | Wytnij psa. | absent_no_crop | None | None | 0 (0) | 3.27 |
| C14 | 3 | Wytnij psa. | absent_no_crop | None | None | 0 (0) | 2.9 |
| C15 | 1 | Wytnij twarz osoby po prawej. | miss | 0.32 | 1.0 | 1 (0) | 8.93 |
| C15 | 2 | Wytnij twarz osoby po prawej. | miss | 0.324 | 1.0 | 1 (0) | 5.42 |
| C15 | 3 | Wytnij twarz osoby po prawej. | miss | 0.313 | 0.817 | 1 (0) | 9.25 |
