# Pomiar lokalizatora (#108): model

Wygenerowano: 2026-12-20T12:40:52+00:00. Jedna próba, temperatura 0, trafienie = IoU >= 0.5.

| Model | Trafienia | Średnie IoU | Nie znaleziono | Błąd formatu | Brak obiektu OK | Czas [s] | Trafienia wg układu |
|---|---|---|---|---|---|---|---|
| qwen3.5:9b | 13/14 | 0.852 | 0 | 0 | 1/1 | 1.12 | {'norm1000_xyxy': 13, 'norm1000_yxyx': 2, 'pixels_sent': 0, 'norm1_xyxy': 0} |
| qwen2.5vl:7b | 2/14 | 0.131 | 0 | 6 | 1/1 | 1.63 | {'norm1000_xyxy': 2, 'norm1000_yxyx': 0, 'pixels_sent': 3, 'norm1_xyxy': 0} |
| gemma3:12b | 0/14 | 0.144 | 0 | 0 | 1/1 | 1.88 | {'norm1000_xyxy': 0, 'norm1000_yxyx': 1, 'pixels_sent': 0, 'norm1_xyxy': 0} |
| moondream | 0/14 | 0.0 | 0 | 15 | 0/1 | 0.34 | {'norm1000_xyxy': 0, 'norm1000_yxyx': 0, 'pixels_sent': 0, 'norm1_xyxy': 0} |

| Model | Test | Opis | Status | IoU | Odpowiedź |
|---|---|---|---|---|---|
| qwen3.5:9b | C01 | twarz | hit | 0.905 | ````json [ {"bbox_2d": [235, 286, 749, 806], "label": "twarz"} ] ```` |
| qwen3.5:9b | C02 | twarz | hit | 0.674 | ````json [ {"bbox_2d": [468, 159, 573, 240], "label": "twarz"} ] ```` |
| qwen3.5:9b | C03 | twarz | hit | 0.921 | ````json [ {"bbox_2d": [248, 236, 459, 670], "label": "twarz"} ] ```` |
| qwen3.5:9b | C04 | twarz | hit | 0.848 | ````json [ {"bbox_2d": [358, 97, 604, 681], "label": "twarz"} ] ```` |
| qwen3.5:9b | C05 | twarz osoby po lewej | hit | 0.869 | ````json [ {"bbox_2d": [439, 268, 517, 420], "label": "twarz osoby po lewej"} ] `` |
| qwen3.5:9b | C06 | pies | hit | 0.913 | ````json [ {"bbox_2d": [316, 264, 738, 879], "label": "pies"} ] ```` |
| qwen3.5:9b | C07 | kot | miss | 0.329 | ````json [ {"bbox_2d": [374, 528, 654, 810], "label": "kot"} ] ```` |
| qwen3.5:9b | C08 | czerwony kubek | hit | 0.953 | ````json [ {"bbox_2d": [415, 392, 587, 750], "label": "czerwony kubek"} ] ```` |
| qwen3.5:9b | C09 | myszka | hit | 0.866 | ````json [ {"bbox_2d": [568, 804, 739, 898], "label": "myszka"} ] ```` |
| qwen3.5:9b | C10 | samochód | hit | 0.972 | ````json [ {"bbox_2d": [143, 456, 930, 660], "label": "samochód"} ] ```` |
| qwen3.5:9b | C11 | żółty znak ze strzałką | hit | 0.802 | ````json [ {"bbox_2d": [758, 430, 836, 561], "label": "żółty znak ze strzałką"} ]` |
| qwen3.5:9b | C12 | kobieta | hit | 0.961 | ````json [ {"bbox_2d": [213, 506, 412, 780], "label": "kobieta"} ] ```` |
| qwen3.5:9b | C13 | rowerzysta z rowerem | hit | 0.989 | ````json [ {"bbox_2d": [286, 554, 487, 803], "label": "rowerzysta z rowerem"} ] `` |
| qwen3.5:9b | C14 | pies | absent_ok | None | `{"bbox_2d": [null, null, null, null]}` |
| qwen3.5:9b | C15 | twarz osoby po prawej | hit | 0.927 | ````json [ {"bbox_2d": [800, 237, 864, 415], "label": "twarz osoby po prawej"} ] ` |
| qwen2.5vl:7b | C01 | twarz | format_error | 0.0 | ````json {"bbox_2d": [0, 0, 811, 1007]} ```` |
| qwen2.5vl:7b | C02 | twarz | miss | 0.049 | ````json {"bbox_2d": [249, 141, 553, 672]} ```` |
| qwen2.5vl:7b | C03 | twarz | miss | 0.159 | ````json {"bbox_2d": [109, 117, 811, 896]} ```` |
| qwen2.5vl:7b | C04 | twarz | miss | 0.259 | ````json {"bbox_2d": [170, 23, 885, 672]} ```` |
| qwen2.5vl:7b | C05 | twarz osoby po lewej | format_error | 0.0 | ````json {"bbox_2d": [588, 285, 1110, 1287]} ```` |
| qwen2.5vl:7b | C06 | pies | format_error | 0.0 | ````json {"bbox_2d": [205, 301, 537, 1008]} ```` |
| qwen2.5vl:7b | C07 | kot | hit | 0.517 | ````json {"bbox_2d": [0, 589, 494, 997]} ```` |
| qwen2.5vl:7b | C08 | czerwony kubek | miss | 0.238 | ````json {"bbox_2d": [458, 295, 661, 566]} ```` |
| qwen2.5vl:7b | C09 | myszka | miss | 0.0 | ````json {"bbox_2d": [633, 608, 814, 679]} ```` |
| qwen2.5vl:7b | C10 | samochód | hit | 0.617 | ````json {"bbox_2d": [110, 472, 738, 685]} ```` |
| qwen2.5vl:7b | C11 | żółty znak ze strzałką | miss | 0.0 | ````json {"bbox_2d": [846, 319, 941, 409]} ```` |
| qwen2.5vl:7b | C12 | kobieta | format_error | 0.0 | ````json {"bbox_2d": [289, 1035, 562, 1587]}} ```` |
| qwen2.5vl:7b | C13 | rowerzysta z rowerem | format_error | 0.0 | ````json {"bbox_2d": [413, 1235, 655, 1600]} ```` |
| qwen2.5vl:7b | C14 | pies | absent_ok | None | `{"bbox_2d": null}` |
| qwen2.5vl:7b | C15 | twarz osoby po prawej | format_error | 0.0 | ````json {"bbox_2d": [1428, 266, 1921, 1287]} ```` |
| gemma3:12b | C01 | twarz | miss | 0.379 | `{"bbox_2d": [100, 100, 899, 899]}` |
| gemma3:12b | C02 | twarz | miss | 0.0 | `{"bbox_2d": [231, 173, 423, 386]}` |
| gemma3:12b | C03 | twarz | miss | 0.177 | `{"bbox_2d": [100, 100, 800, 800]}` |
| gemma3:12b | C04 | twarz | miss | 0.194 | `{"bbox_2d": [100, 100, 899, 899]}` |
| gemma3:12b | C05 | twarz osoby po lewej | miss | 0.0 | `{"bbox_2d": [100, 200, 300, 500]}` |
| gemma3:12b | C06 | pies | miss | 0.407 | `{"bbox_2d": [100, 100, 850, 750]}` |
| gemma3:12b | C07 | kot | miss | 0.295 | `{"bbox_2d": [150, 250, 650, 750]}` |
| gemma3:12b | C08 | czerwony kubek | miss | 0.049 | `{"bbox_2d": [333, 263, 466, 466]}` |
| gemma3:12b | C09 | myszka | miss | 0.0 | `{"bbox_2d": [431, 633, 484, 687]}` |
| gemma3:12b | C10 | samochód | miss | 0.333 | `{"bbox_2d": [100, 200, 850, 750]}` |
| gemma3:12b | C11 | żółty znak ze strzałką | miss | 0.0 | `{"bbox_2d": [271, 233, 333, 388]}` |
| gemma3:12b | C12 | kobieta | miss | 0.082 | `{"bbox_2d": [150, 150, 950, 950]}` |
| gemma3:12b | C13 | rowerzysta z rowerem | miss | 0.099 | `{"bbox_2d": [150, 200, 850, 750]}` |
| gemma3:12b | C14 | pies | absent_ok | None | `{"bbox_2d": null}` |
| gemma3:12b | C15 | twarz osoby po prawej | miss | 0.0 | `{"bbox_2d": [371, 260, 577, 661]}` |
| moondream | C01 | twarz | format_error | 0.0 | `[0.39, 0.13, 0.87, 0.87]` |
| moondream | C02 | twarz | format_error | 0.0 | `[0.39, 0.1, 0.63, 0.99]` |
| moondream | C03 | twarz | format_error | 0.0 | `[0.39, 0.13, 0.83, 0.87]` |
| moondream | C04 | twarz | format_error | 0.0 | `[0.12, 0.65, 0.87, 0.87]` |
| moondream | C05 | twarz osoby po lewej | format_error | 0.0 | `[0.39, 0.3, 0.63, 0.55]` |
| moondream | C06 | pies | format_error | 0.0 | `[0.39, 0.3, 0.63, 0.49]` |
| moondream | C07 | kot | format_error | 0.0 | `[0.0, 0.13, 0.99, 0.87]` |
| moondream | C08 | czerwony kubek | format_error | 0.0 | `[0.39, 0.3, 0.64, 0.58]` |
| moondream | C09 | myszka | format_error | 0.0 | `[0.39, 0.22, 0.63, 0.42]` |
| moondream | C10 | samochód | format_error | 0.0 | `[0.12, 0.0, 0.87, 0.99]` |
| moondream | C11 | żółty znak ze strzałką | format_error | 0.0 | `[0.0, 0.61, 0.99, 0.78]` |
| moondream | C12 | kobieta | format_error | 0.0 | `[0.0, 0.17, 0.99, 0.82]` |
| moondream | C13 | rowerzysta z rowerem | format_error | 0.0 | `[0.0, 0.13, 0.99, 0.87]` |
| moondream | C14 | pies | format_error | None | `[0.0, 0.62, 0.99, 0.87]` |
| moondream | C15 | twarz osoby po prawej | format_error | 0.0 | `[0.39, 0.3, 0.63, 0.55]` |
