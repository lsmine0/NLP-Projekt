# Uzupełnienie researchu: aplikacje desktopowe i MCP

**Sprawdzono: 6 grudnia 2026 r.** Uzupełnienie na prośbę użytkowniczki. Samo Issue #82 dotyczy aplikacji webowych; poniższe propozycje poszerzają analizę o programy lokalne. Nie instalowano programów, dodatków ani serwerów i nie wykonano połączeń z Jarvisem.

## Konkretne możliwości

| Aplikacja | Przykład polecenia dla Jarvisa | Połączenie | Wymagania i ograniczenia |
|---|---|---|---|
| **Obsidian** | „Znajdź notatkę ze spotkania i dopisz podsumowanie” | Społecznościowy `mcp-obsidian` przez stdio → Local REST API w otwartym Obsidianie | Program, wtyczka Local REST API i klucz; dodatkowe środowisko serwera |
| **IntelliJ IDEA / środowiska JetBrains z MCP Server** | „Otwórz plik projektu” lub „Uruchom konfigurację testową” | Serwer dostawcy w IDE; konfiguracja obejmuje wariant stdio | Włączony serwer, uruchomione IDE i projekt; dostępne operacje zależą od wersji i konfiguracji |
| **Blender** | „Dodaj sześcian do sceny i zmień jego kolor” | Społecznościowy MCP for Blender przez stdio → dodatek w Blenderze | Uruchomiony Blender, dodatek i serwer; operacje mogą zmieniać scenę lub wykonywać Python |

### Obsidian — notatki

Dokumentacja projektu potwierdza wyszukiwanie i odczyt notatek, dopisywanie oraz modyfikację treści i usuwanie plików. Jest to integracja społecznościowa, a nie serwer dostarczany przez Obsidian. Wymaga działającej wtyczki Local REST API.

Ważna zależność: wybrany serwer wymaga MCP Python SDK **1.x**, natomiast Jarvis używa **2.x**. Serwer należy uruchamiać we własnym, izolowanym środowisku, np. przez odpowiednio skonfigurowane `uvx`; nie obniżać wersji MCP w środowisku Jarvisa. Różne wersje SDK w osobnych procesach nie dowodzą zgodności protokołu — potrzebny jest test `initialize`, `tools/list` i odczytu. Pierwszą próbę zapisu wykonać w osobnym testowym zbiorze notatek.

Źródło: [repozytorium i wymagania mcp-obsidian](https://github.com/MarkusPfundstein/mcp-obsidian).

### JetBrains — działający program do pracy z projektem

IntelliJ IDEA ma wbudowany serwer MCP od wersji 2025.2. Dokumentacja wskazuje ręczne kopiowanie konfiguracji stdio, SSE lub HTTP. Opisuje narzędzia do interakcji z projektem i edytorem oraz uruchamiania konfiguracji. Wariant stdio jest kandydatem dla obecnego transportu Jarvisa; szczegóły polecenia należy skopiować z zainstalowanego IDE i dopasować do konfiguracji projektu.

To praktyczny kierunek, jeśli członkowie zespołu już korzystają z takiego IDE. Rozpocząć od odczytu/otwarcia pliku; uruchomienie konfiguracji może wykonać kod i wymaga oceny zgody. Nie należy zakładać, że dowolna starsza wersja każdego produktu JetBrains ma identyczne narzędzia.

Źródło: [oficjalna dokumentacja MCP Server IntelliJ IDEA](https://www.jetbrains.com/help/idea/mcp-server.html).

### Blender — grafika 3D

MCP for Blender (wcześniej `ahujasid/blender-mcp`) łączy osobny serwer MCP z dodatkiem w programie. Umożliwia odczyt sceny, tworzenie i modyfikację obiektów oraz materiałów, a także wykonywanie Blender Python. Projekt jest społecznościowy i nie jest powiązany z Blender Foundation. Dodatkowe funkcje generowania zasobów mogą wymagać zewnętrznych usług lub płatnego dostępu; podstawowa demonstracja nie powinna ich wymagać.

To czytelny wizualny przykład sterowania aplikacją, ale obejmuje szerokie możliwości wykonywania kodu. Próby należy prowadzić na osobnej scenie testowej i zatwierdzać modyfikacje.

Źródło: [repozytorium MCP for Blender](https://github.com/ahujasid/mcp-for-blender).

## Jak ocenić, czy to rzeczywiście integracja desktopowa

- Odczyt folderu z plikami `.md` jest integracją plikową. Połączenie z wtyczką działającą w Obsidianie jest integracją z aplikacją.
- Używanie internetowego API danej usługi nie oznacza sterowania jej programem desktopowym.
- Sterowanie stroną w Playwright pozostaje automatyzacją przeglądarki, nawet gdy strona wygląda jak aplikacja.
- MCP udostępnia konkretne funkcje serwera. Nie daje automatycznie kontroli nad dowolnym przyciskiem lub programem w systemie.

## Rekomendacja

Dla funkcji osobistego asystenta wybrałabym do kolejnego rozpoznania **Obsidian** — łatwo pokazać użytkową operację na notatce. Jeśli zespół ma już odpowiednie IDE, **JetBrains** może wymagać mniej przygotowania kont i danych. **Blender** warto rozważyć jako demonstrację graficzną. To ocena na podstawie dokumentacji; rzeczywistej łatwości instalacji, niezawodności ani czasu odpowiedzi nie zmierzono.

Wspólne wymagania projektu pozostają aktualne: wąska lista narzędzi, właściwe `allow/ask/deny`, brak niekontrolowanego ponowienia zapisu, jawny zakres dostępu i izolacja sesji. Transport stdio jest dopasowaniem architektonicznym, a nie potwierdzeniem, że połączenie z daną wersją serwera już działa.
