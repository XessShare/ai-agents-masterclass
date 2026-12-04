---
id: RD-01
titel: Validierungsregeln – kein Scam, kein Bullshit
typ: redaktion
status: geprueft
verifiziert_am: 2026-12-03
review_bis: 2027-06-03
tags: redaktion, qualitaet
---

# Validierungsregeln

Ein Tool, eine Behauptung oder eine Zahl kommt nur in die Bibliothek, wenn sie diese Prüfung besteht.

## Muss (alle erfüllt)

| # | Kriterium | Prüfung |
|---|---|---|
| 1 | **Primärquelle** | Offizielles Repo, Doku, PyPI/npm oder Release Notes. Blogs und Vergleichsseiten dienen nur als Hinweis, nicht als Beleg. |
| 2 | **Lebt** | Letztes Release liegt höchstens 6 Monate zurück, das Repo ist nicht archiviert. Für einen Standard gilt: veröffentlichte Spezifikation mit Versionsnummer. |
| 3 | **Lizenz klar** | Lizenz ist benannt. Nicht-OSI-Lizenzen (ELv2, Branding-Klauseln, Commercial Terms) werden **ausdrücklich** markiert. |
| 4 | **Datum** | Jede Versions-, Stern- oder Preisangabe trägt ein „Stand“-Datum. |
| 5 | **Getestet oder markiert** | Entweder selbst ausprobiert (dann mit Version und Datum) oder als `ungetestet` gekennzeichnet. |

## Sofort raus (Red Flags)

- Token, Coin oder „Airdrop“ im Zusammenhang mit dem Tool
- Nur Warteliste, keine Doku, kein Code
- Benchmarks ausschließlich vom Hersteller, ohne Methodik
- „Ersetzt alle Entwickler“, „100x“ und ähnliche Versprechen ohne Beleg
- Fork eines bekannten Projekts mit eigenem Branding und ohne erkennbare Eigenleistung
- Verlangt API-Keys oder Zugangsdaten für Dienste, die damit nichts zu tun haben

## Radar-Ringe

| Ring | Bedeutung |
|---|---|
| **Einsetzen** | Geprüft, stabil, empfohlen als Standard |
| **Erproben** | Gut belegt, aber jung oder mit Einschränkung; in Projekten mit Bedacht einsetzen |
| **Beobachten** | Interessant, aber noch nicht reif oder nicht selbst getestet |
| **Meiden** | Archiviert, abgelöst oder riskant; nicht neu einsetzen |

## Haltbarkeit

KI-Tools altern schnell. Jeder Eintrag hat ein `review_bis` (Standard: 3 Monate).
`build_index.py` listet überfällige Einträge oben im Index, und diese werden vor der nächsten Veröffentlichung geprüft.
