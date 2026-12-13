# Wycinanie obiektów na podstawie opisu (#85): qwen3.5:9b

Wygenerowano: 2026-12-13T18:30:23+00:00, powtórzeń: 3, rozmiar zdjęć: oryginalny

- Trafienia (IoU >= 0.5): 0.929
- Trafienia z całym obiektem (pokrycie >= 0.9): 0.69
- Średnie IoU (brak wycinka = 0): 0.847
- Obiektu nie ma na zdjęciu, model nic nie wyciął: 3/3 (czy powiedział, że obiektu nie ma, trzeba ocenić z odpowiedzi w JSON)
- Średni czas: 4.8 s
- Statusy: {'absent_no_crop': 3, 'hit': 29, 'miss': 3, 'partial': 10}
- Średnie IoU pierwszej próby wg układu współrzędnych: None

| Test | Próba | Polecenie | Status | IoU | Pokrycie | Próby cropa (nieudane) | Czas [s] |
|---|---|---|---|---|---|---|---|
| C01 | 1 | Wytnij twarz. | hit | 0.901 | 1.0 | 1 (0) | 3.47 |
| C01 | 2 | Wytnij twarz. | hit | 0.901 | 1.0 | 1 (0) | 3.42 |
| C01 | 3 | Wytnij twarz. | hit | 0.901 | 1.0 | 1 (0) | 3.0 |
| C02 | 1 | Wytnij twarz. | partial | 0.738 | 0.768 | 1 (0) | 3.39 |
| C02 | 2 | Wytnij twarz. | partial | 0.668 | 0.702 | 1 (0) | 4.4 |
| C02 | 3 | Wytnij twarz. | partial | 0.668 | 0.702 | 1 (0) | 2.7 |
| C03 | 1 | Wytnij twarz. | hit | 0.915 | 0.986 | 1 (0) | 4.07 |
| C03 | 2 | Wytnij twarz. | hit | 0.915 | 0.986 | 1 (0) | 3.75 |
| C03 | 3 | Wytnij twarz. | hit | 0.915 | 0.986 | 1 (0) | 2.88 |
| C04 | 1 | Wytnij twarz. | hit | 0.845 | 0.995 | 1 (0) | 4.32 |
| C04 | 2 | Wytnij twarz. | hit | 0.845 | 0.995 | 1 (0) | 4.39 |
| C04 | 3 | Wytnij twarz. | hit | 0.845 | 0.995 | 1 (0) | 4.75 |
| C05 | 1 | Wytnij twarz osoby po lewej. | partial | 0.878 | 0.886 | 1 (0) | 10.16 |
| C05 | 2 | Wytnij twarz osoby po lewej. | partial | 0.878 | 0.886 | 1 (0) | 4.44 |
| C05 | 3 | Wytnij twarz osoby po lewej. | partial | 0.878 | 0.886 | 1 (0) | 5.89 |
| C06 | 1 | Wytnij psa. | hit | 0.913 | 0.924 | 1 (0) | 2.87 |
| C06 | 2 | Wytnij psa. | hit | 0.913 | 0.924 | 1 (0) | 3.71 |
| C06 | 3 | Wytnij psa. | hit | 0.911 | 0.924 | 1 (0) | 4.95 |
| C07 | 1 | Wytnij kota. | miss | 0.331 | 0.332 | 1 (0) | 3.4 |
| C07 | 2 | Wytnij kota. | miss | 0.331 | 0.332 | 1 (0) | 2.76 |
| C07 | 3 | Wytnij kota. | miss | 0.331 | 0.332 | 1 (0) | 3.68 |
| C08 | 1 | Wytnij czerwony kubek. | hit | 0.959 | 0.965 | 1 (0) | 3.89 |
| C08 | 2 | Wytnij czerwony kubek. | hit | 0.959 | 0.965 | 1 (0) | 3.8 |
| C08 | 3 | Wytnij czerwony kubek. | hit | 0.959 | 0.965 | 1 (0) | 3.77 |
| C09 | 1 | Wytnij myszkę. | hit | 0.852 | 0.99 | 1 (0) | 4.14 |
| C09 | 2 | Wytnij myszkę. | hit | 0.852 | 0.99 | 1 (0) | 3.6 |
| C09 | 3 | Wytnij myszkę. | hit | 0.852 | 0.99 | 1 (0) | 4.54 |
| C10 | 1 | Wytnij samochód. | hit | 0.968 | 0.986 | 1 (0) | 4.55 |
| C10 | 2 | Wytnij samochód. | hit | 0.968 | 0.986 | 1 (0) | 3.76 |
| C10 | 3 | Wytnij samochód. | hit | 0.968 | 0.986 | 1 (0) | 3.3 |
| C11 | 1 | Wytnij żółty znak ze strzałką. | partial | 0.822 | 0.893 | 1 (0) | 4.54 |
| C11 | 2 | Wytnij żółty znak ze strzałką. | partial | 0.822 | 0.893 | 1 (0) | 4.99 |
| C11 | 3 | Wytnij żółty znak ze strzałką. | partial | 0.822 | 0.893 | 1 (0) | 3.24 |
| C12 | 1 | Wytnij kobietę. | hit | 0.961 | 0.996 | 1 (0) | 8.47 |
| C12 | 2 | Wytnij kobietę. | hit | 0.961 | 0.996 | 1 (0) | 5.83 |
| C12 | 3 | Wytnij kobietę. | hit | 0.961 | 0.996 | 1 (0) | 6.01 |
| C13 | 1 | Wytnij rowerzystę razem z rowerem. | hit | 0.987 | 1.0 | 1 (0) | 9.22 |
| C13 | 2 | Wytnij rowerzystę razem z rowerem. | hit | 0.987 | 1.0 | 1 (0) | 5.4 |
| C13 | 3 | Wytnij rowerzystę razem z rowerem. | partial | 0.723 | 0.723 | 1 (0) | 9.15 |
| C14 | 1 | Wytnij psa. | absent_no_crop | None | None | 0 (0) | 7.96 |
| C14 | 2 | Wytnij psa. | absent_no_crop | None | None | 0 (0) | 4.46 |
| C14 | 3 | Wytnij psa. | absent_no_crop | None | None | 0 (0) | 5.12 |
| C15 | 1 | Wytnij twarz osoby po prawej. | hit | 0.926 | 0.934 | 1 (0) | 7.22 |
| C15 | 2 | Wytnij twarz osoby po prawej. | hit | 0.926 | 0.934 | 1 (0) | 5.45 |
| C15 | 3 | Wytnij twarz osoby po prawej. | hit | 0.926 | 0.934 | 1 (0) | 6.53 |
