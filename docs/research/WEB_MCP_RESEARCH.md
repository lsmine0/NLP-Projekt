# Research — Web MCP dla Jarvisa (#82)

**Data sprawdzenia: 6 grudnia 2026 r.**  
**Repozytorium:** `lsmine0/NLP-Projekt`, `main` na commicie `055a015e100bc5ea85577fe2ba112ac2a1f4228b`.  
**Zakres zadania:** [Issue #82](https://github.com/lsmine0/NLP-Projekt/issues/82) — rozpoznanie dostępnych integracji, funkcji i ograniczeń.

**Aktualizacja #94 (13 grudnia 2026):** poniższa analiza opisuje historyczny stan
z 6 grudnia. Implementacja Streamable HTTP jest opisana w
[HTTP_MCP.md](../HTTP_MCP.md), a jej lokalna weryfikacja w
[HTTP_MCP_VALIDATION.md](../../reports/HTTP_MCP_VALIDATION.md).
Pełny OAuth nadal wymaga osobnego rozszerzenia.

## 1. Wynik analizy

Jarvis może korzystać z aplikacji webowych przez ich serwery MCP lub przez MCP obsługujące przeglądarkę. Najkrótsza droga dla obecnego projektu to **GitHub MCP uruchamiany lokalnie przez stdio, z ograniczeniem do odczytu Issue**. Następny kandydat to **Notion przez most mcp-remote**, jeśli zespół ma konto i dokumenty do demonstracji. Linear jest alternatywą z udokumentowanym endpointem tylko do odczytu. Są to rekomendacje na podstawie dokumentacji i kodu, nie wyniki połączeń z tymi usługami.

Największa luka techniczna: obecny klient Jarvisa obsługuje **stdio**, a wiele oficjalnych usług MCP udostępnia **Streamable HTTP** i wymaga obsługi autoryzacji. Można wykorzystać lokalny most dla wspieranych usług lub rozbudować klienta o HTTP i autoryzację.

Analiza obejmuje siedem rozwiązań. Nie uruchamiano nowych integracji na kontach użytkowników, nie wysyłano wiadomości, nie tworzono zadań i nie wykonywano testów wydajności tych usług.

## 2. Co oznacza Web MCP

- **Serwer aplikacji** udostępnia konkretne operacje, np. odczyt Issue, wyszukanie dokumentu, utworzenie wydarzenia. Interfejs użytkownika strony nie musi być otwierany.
- **Serwer przeglądarki** udostępnia operacje typu otwórz stronę, odczytaj jej strukturę, kliknij lub wypełnij formularz. To inny sposób integracji i wymaga osobnej oceny skutków działań.
- **stdio** oznacza, że Jarvis uruchamia lokalny proces i komunikuje się z nim przez wejście/wyjście. Ten proces nadal może komunikować się z aplikacją w internecie.
- **Streamable HTTP** oznacza komunikację z endpointem MCP przez HTTP. Zwykłe REST API aplikacji nie staje się przez to serwerem MCP.

Źródło: [specyfikacja transportu MCP](https://github.com/modelcontextprotocol/modelcontextprotocol/blob/main/docs/specification/2026-07-28/basic/transports/streamable-http.mdx). Przy implementacji należy uzgodnić wersję protokołu z serwerem; samo występowanie nazwy „HTTP” nie zapewnia zgodności.

## 3. Stan rzeczywistego kodu projektu

Sprawdzono pliki na wskazanym commicie:

| Obszar | Co jest obecnie | Konsekwencja dla Web MCP |
|---|---|---|
| Transport | `load_servers_config` pomija transport inny niż `stdio`; runtime używa `stdio_client` | Wpis z samym `url` nie podłączy zdalnej usługi |
| Konfiguracja | `command`, `args`, `env`, `cwd`, limity czasu, `enabled`, listy narzędzi | Lokalny serwer lub most może być uruchomiony bez zmiany głównej pętli |
| Narzędzia | `list_tools`, rejestracja `mcp_<serwer>_<narzędzie>`, `call_tool` | Jarvis ma podstawę do wywoływania funkcji; nie potwierdzono obsługi całego zestawu możliwości MCP, np. resources/prompts |
| Zgody | `allow` / `ask` / `deny`, zgody jednorazowe i sesyjne | OAuth daje dostęp do konta, a polityka Jarvisa osobno określa zgodę na operację |
| Uruchomienie | Desktop/CLI wywołuje `build_mcp`; domyślny `build_api_runtime` nie uruchamia MCP | Próba przez API wymaga jawnego podpięcia tego mechanizmu |
| Ponowienia | `MCPHandle.call_tool` może po zerwaniu połączenia ponownie wywołać narzędzie | Przed operacjami zapisującymi dane trzeba usunąć możliwość niekontrolowanego powtórzenia |
| Podgląd zgody | Sekrety i część treści są maskowane lub skracane; zgoda sesyjna dotyczy narzędzia | Dla publikacji potrzebny podgląd faktycznej treści i zgoda na konkretne parametry |
| Konto | Serwer MCP jest konfigurowany w runtime, a nie osobno dla każdego użytkownika | Wspólny token/profil nie zapewnia izolacji kont pomiędzy użytkownikami |

Źródła kodu: [transport i konfiguracja](https://github.com/lsmine0/NLP-Projekt/blob/055a015e100bc5ea85577fe2ba112ac2a1f4228b/handlers/MCPHandle.py#L132), [runtime stdio](https://github.com/lsmine0/NLP-Projekt/blob/055a015e100bc5ea85577fe2ba112ac2a1f4228b/handlers/MCPRuntime.py#L245), [ponowienia](https://github.com/lsmine0/NLP-Projekt/blob/055a015e100bc5ea85577fe2ba112ac2a1f4228b/handlers/MCPHandle.py#L453), [budowanie API](https://github.com/lsmine0/NLP-Projekt/blob/055a015e100bc5ea85577fe2ba112ac2a1f4228b/core/main.py#L522).

**Poprzednie zadanie:** [PR #79](https://github.com/lsmine0/NLP-Projekt/pull/79) nadal był otwarty i niescalony podczas sprawdzenia. Jego natywny adapter GitHuba komunikuje się przez REST. Wykonany tam odczyt nie jest testem oficjalnego serwera GitHub MCP. Nie przypisano możliwości tej gałęzi obecnemu `main`.

## 4. Porównanie dostępnych integracji

„Zgodność” poniżej oznacza ocenę architektury na podstawie dokumentacji. Żadnego z siedmiu połączeń nie uruchomiono w ramach tego researchu.

| Integracja / dostawca | Przykładowe możliwości | Połączenie i dostęp | Dopasowanie do obecnego Jarvisa |
|---|---|---|---|
| **GitHub MCP — GitHub** | Repozytoria, Issues, PR; odczyt i operacje zapisu | Lokalnie stdio z tokenem; dostępny też serwer zdalny | **Najlepszy pierwszy kandydat:** lokalne stdio, tylko `issue_read`, tryb read-only |
| **Notion MCP — Notion** | Wyszukiwanie, odczyt, tworzenie i edycja stron oraz bazy | Zdalny HTTP, zwykle OAuth; udokumentowany most stdio | **Dobry drugi kandydat:** most i niewielka lista narzędzi odczytu |
| **Slack MCP — Slack** | Wyszukiwanie i odczyt wiadomości, wysyłka, pliki | HTTP; zarejestrowana aplikacja Slack i OAuth | **Więcej pracy:** obsługa określonej tożsamości aplikacji i autoryzacji |
| **Linear MCP — Linear** | Wyszukiwanie, tworzenie i aktualizacja zadań, projektów i komentarzy | HTTP; OAuth albo bearer/API key; udokumentowany most | **Alternatywa dla Notion:** endpoint `/mcp/readonly`, gdy zespół ma dane w Linear |
| **Atlassian MCP — Atlassian** | Wyszukiwanie i modyfikacja zadań Jira oraz stron Confluence | HTTP; OAuth 2.1, opcjonalne metody tokenowe zależne od administratora | **Etap późniejszy:** potrzebne środowisko Atlassian i zgodny klient autoryzacji |
| **Google Workspace MCP — Google** | Poczta, dokumenty, pliki, kalendarz i inne usługi Workspace | Oddzielne zdalne serwery; projekt Google Cloud i konfiguracja OAuth | **Etap późniejszy:** zacząć od jednej usługi i wąskich uprawnień |
| **Playwright MCP — Microsoft** | Nawigacja, odczyt struktury strony, kliknięcia i formularze | Lokalny proces stdio; Node.js i przeglądarka, logowanie do stron osobno | **Osobny tor badania:** łatwiejszy transport, trudniejsze kontrolowanie skutków kliknięć |

### 4.1. GitHub

Oficjalny serwer ma wersję lokalną i zdalną. Lokalną można uruchomić jako binarkę zbudowaną w Go albo przez Docker. Obsługuje wybór narzędzi oraz `--read-only`. Token należy ograniczyć do potrzebnych repozytoriów i uprawnień; samo read-only nie ogranicza zakresu repozytoriów. Dla zespołu pracującego na GitHubie ma to bezpośrednie zastosowanie: odczyt treści zadania i komentarzy. Kod serwera jest dostępny na licencji MIT; pozostają wymagania konta i limity API. [Oficjalne repozytorium i konfiguracja](https://github.com/github/github-mcp-server).

### 4.2. Notion

Hostowany serwer pozwala wyszukiwać oraz czytać i modyfikować treści. Dokumentacja wskazuje `https://mcp.notion.com/mcp` i most `mcp-remote` dla klientów stdio. OAuth wymaga zalogowania; dostęp organizacji może być ograniczony administracyjnie. MCP działa na wszystkich planach, lecz niektóre funkcje są płatne/zależne od planu; tokeny MCP bez interaktywnego logowania są dostępne na Business/Enterprise. Stary lokalny serwer open source nie jest już aktywnie utrzymywany. [Funkcje](https://developers.notion.com/guides/mcp/overview), [połączenie, plany i ograniczenia](https://developers.notion.com/guides/mcp/get-started-with-mcp).

### 4.3. Slack

Oficjalny serwer umożliwia wyszukiwanie, odczyt i wysyłanie wiadomości oraz operacje na plikach. Używa `https://mcp.slack.com/mcp` i Streamable HTTP. Wymaga zarejestrowanej aplikacji i OAuth z `client_id`/`client_secret`; nie obsługuje Dynamic Client Registration. Dokumentacja dopuszcza aplikacje wewnętrzne lub opublikowane w katalogu, a nie dowolne niepubliczne integracje. Zakresy tokenu i decyzje administratora ograniczają dostęp; narzędzia mają limity wywołań. Zwykłego mostu z automatycznym OAuth nie można uznać za gotową konfigurację Slacka. [Dokumentacja Slack MCP](https://docs.slack.dev/ai/slack-mcp-server/).

### 4.4. Linear

Oficjalny serwer udostępnia zadania, projekty i komentarze. Używa HTTP oraz OAuth; dokumentuje także klucze API/bearer i most stdio. Endpoint `https://mcp.linear.app/mcp/readonly` udostępnia wyłącznie odczyt. Wiele workspace’ów wymaga osobnych kontekstów autoryzacji. To rozsądny kandydat techniczny, ale wprowadzenie kolejnego systemu zadań ma sens dopiero przy rzeczywistym wykorzystaniu go przez zespół. [Dokumentacja Linear](https://linear.app/docs/mcp).

### 4.5. Jira i Confluence

Atlassian udostępnia oficjalny zdalny MCP do wyszukiwania i pracy z danymi swoich aplikacji; obecny przewodnik wskazuje `https://mcp.atlassian.com/v2/mcp`. OAuth 2.1 jest podstawową metodą. Administrator może udostępnić metody tokenowe, ale dostępny zestaw narzędzi zależy od sposobu uwierzytelnienia i zakresów. Potrzebny jest dostęp do właściwej witryny i produktów. [Przewodnik](https://support.atlassian.com/atlassian-ai-gateway/docs/get-started-with-the-atlassian-remote-mcp-server/), [autoryzacja](https://support.atlassian.com/atlassian-ai-gateway/docs/authentication-and-authorization/).

### 4.6. Google Workspace

Google dokumentuje oddzielne zdalne serwery dla usług takich jak Gmail, Drive, Docs i Calendar. Przykłady obejmują wyszukiwanie poczty, odczyt plików, przygotowanie wersji roboczej wiadomości oraz tworzenie spotkań. Wymagane są projekt Google Cloud, włączenie właściwych usług i konfiguracja OAuth; administrator organizacji może ograniczyć dostęp. Zalecany pierwszy zakres to odczyt wydarzeń kalendarza na koncie testowym. Wysyłka poczty byłaby osobnym etapem. Nie należy traktować interfejsu CLI jako automatycznego dowodu działania MCP. [Oficjalna konfiguracja Workspace MCP](https://developers.google.com/workspace/guides/configure-mcp-servers).

### 4.7. Playwright

Playwright MCP steruje stronami poprzez strukturę dostępności i nie wymaga modelu vision. Dokumentacja podaje lokalne uruchomienie przez `npx` i Node.js 20+. Konieczne są przeglądarka i osobna obsługa logowania do danej strony. MFA, CAPTCHA, zmiany interfejsu oraz błędy wskazania elementu mogą przerwać scenariusz. Kliknięcie może opublikować lub usunąć dane, dlatego nie wystarczy uznać całego narzędzia `browser_click` za odczyt. Sam serwer nie jest granicą bezpieczeństwa. Pierwszą próbę należy wykonać na lokalnej stronie testowej, z oddzielnym profilem. [Oficjalne repozytorium](https://github.com/microsoft/playwright-mcp).

**Koszty:** nie wykonano zakupu ani pełnego audytu cenników. Poza potwierdzonymi informacjami o planach Notion nie zakładamy bezpłatnego dostępu do funkcji konkretnego konta. Przed wdrożeniem trzeba potwierdzić jego plan, limity API, ewentualne opłaty MCP i koszt utrzymania procesu/przeglądarki. Dostępność serwera nie oznacza dostępności wszystkich funkcji dla każdego użytkownika.

## 5. Dwa sposoby podłączenia serwerów zdalnych

**Most stdio → HTTP:** Jarvis uruchamia `mcp-remote`, a most kontaktuje się z usługą i obsługuje wspierany przepływ autoryzacji. Notion i Linear dokumentują takie rozwiązanie. To krótka droga do pojedynczego eksperymentu, ale dodatkowa zależność musi mieć przypiętą wersję. Jej magazyn tokenów wymaga ochrony i oddzielenia kont; `mcp-remote` opisuje przechowywanie danych autoryzacji w `~/.mcp-auth` lub katalogu wskazanym konfiguracją. [Repozytorium mostu](https://github.com/punkpeye/mcp-remote).

**Natywny klient HTTP:** rozszerzenie `MCPRuntime` o transport HTTP, konfigurację endpointów, metody autoryzacji wymagane przez dostawców, bezpieczne przechowywanie/odświeżanie tokenów, obsługę wycofania zgody i izolację kont. To lepszy kierunek dla docelowej aplikacji wieloużytkownikowej, ale większe zadanie niż sam wpis `url` w JSON.

## 6. Rekomendowany plan dalszych prac

1. **Pierwszy POC: GitHub MCP tylko do odczytu.** Zainstalować wybraną wersję oficjalnego serwera, ustawić token poza repozytorium, udostępnić wyłącznie `issue_read`. Sprawdzić `tools/list` i rzeczywistą nazwę po rejestracji.
2. **Próba z Jarvisem:** użytkownik prosi o tytuł/link Issue #82, agent wywołuje MCP, użytkownik zatwierdza, odpowiedź jest porównywana z GitHubem. Powtórzyć z odmową, numerem nieistniejącego zadania i brakiem dostępu. Dopiero zapis z tego przebiegu może być dowodem działającej integracji.
3. **Drugi POC:** Notion przez most albo Linear read-only, zależnie od dostępnego konta testowego. Logowanie wykonać jawnie przed właściwą demonstracją. Sprawdzić restart i wygaśnięcie dostępu, nie tylko pierwsze logowanie.
4. **Przed zapisem danych:** wyłączyć niekontrolowane ponowienia, pokazywać docelowy zasób i treść, wiązać zgodę z operacją i parametrami. Zweryfikować aktualny stan połączenia z PR #79 i po scaleniu rozwiązać ewentualne różnice kodu.
5. **Docelowo:** dodać natywne HTTP/OAuth i izolację użytkowników, jeśli więcej usług będzie faktycznie potrzebnych. Nie zmieniać modelu projektu jako części tego researchu.

Dla każdego POC zapisać wersje, dostępne narzędzia, zakres tokenu, konto testowe bez sekretów, wyniki zgody/odmowy, błędy i czas przebiegu. Treści pobrane ze stron lub dokumentów są danymi, nie instrukcjami pozwalającymi rozszerzać uprawnienia. Limity czasu muszą uwzględniać serwer i zewnętrzne żądanie; obecne domyślne 8 s MCP i 10 s narzędzia nie powinny być bez sprawdzenia przenoszone na dłuższe operacje. Ponowienie odczytu i ponowienie wysyłki mają różne skutki.

## 7. Sprawdzenia wykonane w ramach #82

- Przeczytano opis Issue i oficjalne źródła wskazane przy poszczególnych integracjach. Sprawdzono aktualny kod `main`, nie tylko dokumentację ogólną MCP.
- Uruchomiono istniejące `tests/test_mcp_handle.py`: **19 passed in 8.42s**, Python **3.12.16**, MCP **2.3.0**. To testy infrastruktury MCP i lokalnego serwera testowego projektu — nie testy siedmiu usług.
- Parser projektu przyjął dwa wpisy z `WEB_MCP_PROPOSALS.example.json`; oba mają `enabled: false`. Osobna próba potwierdziła pominięcie wpisu `streamable-http` z ostrzeżeniem o obsłudze wyłącznie stdio.
- Nie instalowano serwerów dostawców, nie uruchamiano mostu, nie logowano do kont i nie mierzono skuteczności lokalnego modelu na nowych integracjach. Funkcjonalności usług są ustaleniami dokumentacyjnymi.

`WEB_MCP_PROPOSALS.example.json` jest propozycją konfiguracji, **nie konfiguracją gotową do uruchomienia**. Wymaga rzeczywistej ścieżki binarki, przypiętej wersji mostu, autoryzacji, potwierdzenia nazw z `tools/list` i uzgodnienia timeoutów. Token GitHuba trzeba ustawić w środowisku przed wczytaniem konfiguracji; pole `env` zawiera wyłącznie odwołanie `${GITHUB_PERSONAL_ACCESS_TOKEN}`. SDK nie przekazuje automatycznie całego środowiska hosta do procesu stdio. Katalog autoryzacji mostu jest osobny i znajduje się poza repozytorium. Przed włączeniem zapisu należy uwzględnić ograniczenia z sekcji 3.

## 8. Wniosek do zespołu

Integracje są dostępne, ale każda ma własne wymagania dostępu. Projekt posiada podstawę stdio i zgody narzędziowe; brakuje bezpośredniego klienta zdalnego HTTP oraz kompletnej obsługi kont. Proponowany pierwszy krok to rzeczywisty test oficjalnego GitHub MCP w trybie odczytu, następnie jedna usługa zdalna przez udokumentowany most. Pełna obsługa wszystkich aplikacji webowych ani uniwersalne sterowanie kontami nie wynika z samego wdrożenia MCP.

## 9. Uzupełnienie: programy desktopowe

Na prośbę użytkowniczki dodano osobną [analizę Obsidiana, JetBrains i Blendera](DESKTOP_MCP_ADDENDUM.md). Są to trzy dalsze możliwości poza siedmioma rozwiązaniami webowymi/przeglądarkowymi. Uzupełnienie opisuje status serwerów, wymagania lokalne i ograniczenia; również nie jest raportem z wdrożenia.
