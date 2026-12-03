---
id: NL-001
titel: "Ausgabe #1: Dein erster Agent – Stand Dezember 2026"
typ: newsletter
status: entwurf
verifiziert_am: 2026-12-03
review_bis: 2027-01-03
bezug: LP-01, LP-13, TR-001, TR-010, TR-021, TR-008, TR-005
tags: newsletter, grundlagen
---

# Ausgabe #1: Dein erster Agent – Stand Dezember 2026

**Kurz gesagt:** Ein Agent ist immer noch eine Schleife: Modell fragen, Tool ausführen, Ergebnis zurückgeben, wiederholen. Geändert haben sich die Stellschrauben drumherum, und ein paar bekannte Tools sind 2026 verschwunden.

## 3 Dinge, die du wissen solltest

**1. „Reasoning-Modelle“ als eigene Kategorie gibt es nicht mehr.**
Aktuelle Modelle denken immer mit. Du regelst nur noch die *Tiefe*, bei Claude per `effort` von `low` bis `max`. Bevor du einen Modell-Router baust: Teste erst das starke Modell mit niedrigem `effort`. → LP-11

**2. Tool-Argumente lassen sich garantieren.**
Mit `strict: true` im Tool-Schema hält sich das Modell exakt an dein Schema. Das kaputte JSON aus der Masterclass-Zeit gehört damit der Vergangenheit an. → LP-01

**3. MCP ist der Standard für Tools und liegt jetzt bei der Linux Foundation.**
Die aktuelle Spezifikation (2026-07-28) ist zustandslos und hat strengere OAuth-Regeln. Ab jetzt erscheinen zwei Versionen pro Jahr, die nächste am 30.03.2027. → LP-03, TR-010

## Tool der Ausgabe
**Anthropic Python SDK 2.16** (TR-001): Unser neues Repo-Beispiel `11-claude-agent-2026` zeigt die komplette Agenten-Schleife auf rund 200 Zeilen, inklusive Fehlerbehandlung und Fallback.

## ⚠️ Nicht mehr neu einsetzen
- **Flowise**: im August 2026 archiviert, keine Sicherheitsupdates mehr (TR-021)
- **AutoGen**: am 20.11.2026 archiviert, Nachfolger ist das Microsoft Agent Framework (TR-008)
- **LangServe**: seit Ende 2024 deprecated (TR-005)

## Zum Mitmachen
Repo-Ordner `11-claude-agent-2026`, Übung: ein `delete_task`-Tool ergänzen und eine Freigabe davor setzen (LP-13).

---
*Jede Angabe ist mit Quelle und Datum in der Bibliothek hinterlegt (IDs oben). Stand: 3. Dezember 2026.*
