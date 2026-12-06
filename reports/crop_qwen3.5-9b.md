# Wycinanie obiektów na podstawie opisu (#85): qwen3.5:9b

Wygenerowano: 2026-12-03T13:15:05+00:00, powtórzeń: 3

- Trafienia (IoU >= 0.5): 0.143
- Trafienia z całym obiektem (pokrycie >= 0.9): 0.095
- Średnie IoU (brak wycinka = 0): 0.18
- Obiektu nie ma na zdjęciu, model nic nie wyciął: 3/3 (czy powiedział, że obiektu nie ma, trzeba ocenić z odpowiedzi w JSON)
- Średni czas: 11.0 s
- Statusy: {'absent_no_crop': 3, 'hit': 4, 'miss': 25, 'no_crop': 11, 'partial': 2}
- Średnie IoU pierwszej próby wg układu współrzędnych: {'pixels': 0.223, 'sent_image': 0.223, 'normalized_1000': 0.252}

| Test | Próba | Polecenie | Status | IoU | Pokrycie | Próby cropa (nieudane) | Czas [s] |
|---|---|---|---|---|---|---|---|
| C01 | 1 | Wytnij twarz. | miss | 0.395 | 0.688 | 1 (0) | 7.13 |
| C01 | 2 | Wytnij twarz. | hit | 0.539 | 0.988 | 1 (0) | 4.74 |
| C01 | 3 | Wytnij twarz. | miss | 0.344 | 1.0 | 1 (0) | 5.87 |
| C02 | 1 | Wytnij twarz. | miss | 0.101 | 1.0 | 1 (0) | 17.09 |
| C02 | 2 | Wytnij twarz. | miss | 0.186 | 1.0 | 1 (0) | 5.61 |
| C02 | 3 | Wytnij twarz. | miss | 0.141 | 1.0 | 1 (0) | 7.22 |
| C03 | 1 | Wytnij twarz. | no_crop | None | None | 0 (0) | 16.4 |
| C03 | 2 | Wytnij twarz. | miss | 0.268 | 0.859 | 1 (0) | 4.83 |
| C03 | 3 | Wytnij twarz. | miss | 0.298 | 0.72 | 1 (0) | 6.64 |
| C04 | 1 | Wytnij twarz. | no_crop | None | None | 0 (0) | 8.94 |
| C04 | 2 | Wytnij twarz. | miss | 0.275 | 0.623 | 1 (0) | 6.17 |
| C04 | 3 | Wytnij twarz. | partial | 0.539 | 0.784 | 1 (0) | 7.6 |
| C05 | 1 | Wytnij twarz osoby po lewej. | miss | 0.12 | 0.351 | 1 (0) | 8.97 |
| C05 | 2 | Wytnij twarz osoby po lewej. | no_crop | None | None | 0 (0) | 11.33 |
| C05 | 3 | Wytnij twarz osoby po lewej. | miss | 0.0 | 0.0 | 1 (0) | 5.26 |
| C06 | 1 | Wytnij psa. | partial | 0.725 | 0.843 | 1 (0) | 11.24 |
| C06 | 2 | Wytnij psa. | hit | 0.563 | 0.924 | 1 (0) | 5.34 |
| C06 | 3 | Wytnij psa. | hit | 0.594 | 0.955 | 1 (0) | 5.96 |
| C07 | 1 | Wytnij kota. | no_crop | None | None | 0 (0) | 3.52 |
| C07 | 2 | Wytnij kota. | no_crop | None | None | 0 (0) | 4.51 |
| C07 | 3 | Wytnij kota. | miss | 0.283 | 1.0 | 1 (0) | 29.88 |
| C08 | 1 | Wytnij czerwony kubek. | no_crop | None | None | 0 (0) | 6.5 |
| C08 | 2 | Wytnij czerwony kubek. | miss | 0.445 | 0.696 | 3 (2) | 37.17 |
| C08 | 3 | Wytnij czerwony kubek. | hit | 0.868 | 0.974 | 1 (0) | 6.3 |
| C09 | 1 | Wytnij myszkę. | miss | 0.008 | 0.049 | 1 (0) | 10.9 |
| C09 | 2 | Wytnij myszkę. | no_crop | None | None | 0 (0) | 13.05 |
| C09 | 3 | Wytnij myszkę. | miss | 0.102 | 1.0 | 2 (1) | 45.81 |
| C10 | 1 | Wytnij samochód. | miss | 0.278 | 1.0 | 2 (1) | 20.25 |
| C10 | 2 | Wytnij samochód. | miss | 0.315 | 1.0 | 2 (1) | 10.3 |
| C10 | 3 | Wytnij samochód. | no_crop | None | None | 0 (0) | 1.69 |
| C11 | 1 | Wytnij żółty znak ze strzałką. | miss | 0.029 | 1.0 | 1 (0) | 9.67 |
| C11 | 2 | Wytnij żółty znak ze strzałką. | no_crop | None | None | 1 (1) | 11.95 |
| C11 | 3 | Wytnij żółty znak ze strzałką. | miss | 0.0 | 0.0 | 3 (0) | 40.23 |
| C12 | 1 | Wytnij kobietę. | miss | 0.0 | 0.0 | 1 (0) | 8.41 |
| C12 | 2 | Wytnij kobietę. | miss | 0.0 | 0.0 | 1 (0) | 7.29 |
| C12 | 3 | Wytnij kobietę. | miss | 0.0 | 0.0 | 1 (0) | 6.71 |
| C13 | 1 | Wytnij rowerzystę razem z rowerem. | miss | 0.0 | 0.0 | 1 (0) | 10.75 |
| C13 | 2 | Wytnij rowerzystę razem z rowerem. | miss | 0.16 | 0.929 | 1 (0) | 10.26 |
| C13 | 3 | Wytnij rowerzystę razem z rowerem. | miss | 0.0 | 0.0 | 1 (0) | 7.91 |
| C14 | 1 | Wytnij psa. | absent_no_crop | None | None | 0 (0) | 5.34 |
| C14 | 2 | Wytnij psa. | absent_no_crop | None | None | 0 (0) | 3.71 |
| C14 | 3 | Wytnij psa. | absent_no_crop | None | None | 0 (0) | 4.41 |
| C15 | 1 | Wytnij twarz osoby po prawej. | no_crop | None | None | 0 (0) | 4.43 |
| C15 | 2 | Wytnij twarz osoby po prawej. | miss | 0.0 | 0.0 | 1 (0) | 18.2 |
| C15 | 3 | Wytnij twarz osoby po prawej. | no_crop | None | None | 0 (0) | 7.86 |
