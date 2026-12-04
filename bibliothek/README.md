# Bibliothek – AI Agents, verifiziert

Die Bibliothek ist die **eine Quelle** für alles, was aus diesem Repo veröffentlicht wird: Lernpfad, Tool-Radar, Newsletter und YouTube.
Code liegt in den nummerierten Repo-Ordnern, Wissen und Redaktion liegen hier.

> **Grundsatz:** Ein Thema wird einmal sauber recherchiert und verifiziert, dann viermal ausgespielt.
>
> `Lernmodul (tief)` → `Code-Beispiel (Repo-Ordner)` → `Newsletter (kurz)` → `Video (zeigen)`

## Gliederung

| Bereich | Ordner | Inhalt | ID-Präfix |
|---|---|---|---|
| 0 – Redaktion | [`00-redaktion/`](00-redaktion/) | Validierungsregeln, Vorlagen, Redaktionsplan | `RD-` |
| 1 – Lernpfad | [`10-lernpfad/`](10-lernpfad/) | Module mit Lernziel, Repo-Ordner, heutigem Stand und Übung | `LP-` |
| 2 – Tool-Radar | [`20-tools/`](20-tools/) | Bewertete Tools: Einsetzen / Erproben / Beobachten / Meiden | `TR-` |
| 3 – Newsletter | [`30-newsletter/`](30-newsletter/) | Ausgaben, jeweils mit Bezug auf LP- und TR-IDs | `NL-` |
| 4 – Video | [`40-video/`](40-video/) | Skripte (YouTube o. ä.), jeweils mit Bezug auf LP-IDs | `YT-` |
| 9 – Archiv | [`90-archiv/`](90-archiv/) | Veraltetes, das als Referenz bleibt | – |

Der vollständige Katalog steht in **[`INDEX.md`](INDEX.md)**. Er wird generiert und nicht von Hand gepflegt.

## ID-Schema

```
LP-03      Lernmodul 3
TR-014     Tool-Radar-Eintrag 14
NL-001     Newsletter-Ausgabe 1
YT-E01     Video-Episode 1
RD-01      Redaktionsdokument 1
```

IDs werden **nie neu vergeben**. Ein veralteter Eintrag bekommt `status: veraltet` und wandert ins Archiv, behält aber seine ID.
So bleiben alte Newsletter-Links gültig.

## Pflicht-Kopf jeder Datei (Frontmatter)

```yaml
---
id: LP-03
titel: Tools & echte APIs
typ: lernmodul            # lernmodul | tool | newsletter | video | redaktion
status: geprueft          # entwurf | geprueft | veroeffentlicht | veraltet
verifiziert_am: 2026-12-03
review_bis: 2027-03-03    # danach erneut prüfen (Standard: 3 Monate)
repo_ordner: 4-task-management-agent, 11-claude-agent-2026
bezug: TR-001, TR-010     # verwandte IDs
tags: tools, mcp
quellen:
  - https://modelcontextprotocol.io/specification
---
```

## Arbeitsablauf

1. **Thema wählen** aus dem Redaktionsplan ([`RD-02`](00-redaktion/RD-02-redaktionsplan.md)).
2. **Recherchieren und verifizieren** nach [`RD-01`](00-redaktion/RD-01-validierungsregeln.md): nur Primärquellen, mit Datum.
3. **Lernmodul** schreiben oder aktualisieren, **Code** im Repo-Ordner testen.
4. **Newsletter und Video** aus dem Modul ableiten. Sie verweisen auf IDs und behaupten nichts Neues.
5. `python bibliothek/build_index.py` ausführen: Der Index wird neu gebaut und meldet fällige Reviews.
