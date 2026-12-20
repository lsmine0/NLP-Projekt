# Pomiar lokalizatora (#108): detector

Wygenerowano: 2026-12-20T12:40:24+00:00. Jedna próba, temperatura 0, trafienie = IoU >= 0.5.

| Model | Trafienia | Średnie IoU | Nie znaleziono | Błąd formatu | Brak obiektu OK | Czas [s] | Trafienia wg układu |
|---|---|---|---|---|---|---|---|
| qwen3.5:9b | 14/14 | 0.931 | 0 | 0 | 1/1 | 0.88 | - |

| Model | Test | Opis | Status | IoU | Odpowiedź |
|---|---|---|---|---|---|
| qwen3.5:9b | C01 | twarz | hit | 0.905 | `{"object": "face", "position": null}` |
| qwen3.5:9b | C02 | twarz | hit | 0.823 | `{"object": "face", "position": null}` |
| qwen3.5:9b | C03 | twarz | hit | 0.961 | `{"object": "face", "position": null}` |
| qwen3.5:9b | C04 | twarz | hit | 0.977 | `{"object": "face", "position": null}` |
| qwen3.5:9b | C05 | twarz osoby po lewej | hit | 0.767 | `{"object": "face", "position": "left"}` |
| qwen3.5:9b | C06 | pies | hit | 0.972 | `{"object": "dog", "position": null}` |
| qwen3.5:9b | C07 | kot | hit | 0.99 | `{"object": "cat", "position": null}` |
| qwen3.5:9b | C08 | czerwony kubek | hit | 0.965 | `{"object": "red cup", "position": null}` |
| qwen3.5:9b | C09 | myszka | hit | 0.936 | `{"object": "mouse", "position": null}` |
| qwen3.5:9b | C10 | samochód | hit | 0.983 | `{"object": "car", "position": null}` |
| qwen3.5:9b | C11 | żółty znak ze strzałką | hit | 0.945 | `{"object": "yellow sign with arrow", "position": null}` |
| qwen3.5:9b | C12 | kobieta | hit | 0.955 | `{"object": "woman", "position": null}` |
| qwen3.5:9b | C13 | rowerzysta z rowerem | hit | 0.954 | `{"object": "cyclist with bicycle", "position": null}` |
| qwen3.5:9b | C14 | pies | absent_ok | None | `{"object": "dog", "position": null}` |
| qwen3.5:9b | C15 | twarz osoby po prawej | hit | 0.898 | `{"object": "face", "position": "right"}` |
