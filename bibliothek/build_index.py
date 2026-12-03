"""
Baut bibliothek/INDEX.md aus den Frontmatter-Köpfen aller Bibliotheks-Dateien.

    python bibliothek/build_index.py            # Index schreiben
    python bibliothek/build_index.py --check    # nur prüfen (Exit-Code 1 bei Fehlern), z. B. für CI

Prüft dabei: doppelte IDs, Verweise (`bezug`) auf nicht existierende IDs,
überfällige Reviews (`review_bis` in der Vergangenheit) und fehlende Pflichtfelder.
Keine Abhängigkeiten außer der Standardbibliothek.
"""

import re
import sys
from collections import defaultdict
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
PFLICHT = ["id", "titel", "typ", "status", "verifiziert_am", "review_bis"]
TYP_REIHENFOLGE = ["redaktion", "lernmodul", "tool", "newsletter", "video"]
TYP_NAME = {"redaktion": "Redaktion", "lernmodul": "Lernpfad", "tool": "Tool-Radar",
            "newsletter": "Newsletter", "video": "Video"}
ID_MUSTER = re.compile(r"\b(?:LP|TR|NL|YT|RD)-[A-Z]?\d+\b")


def parse_frontmatter(text: str) -> dict | None:
    """Minimaler YAML-Leser für `key: value` und `key:` + `  - item`-Listen."""
    if not text.startswith("---"):
        return None
    try:
        kopf = text.split("---", 2)[1]
    except IndexError:
        return None
    daten: dict = {}
    aktuell = None
    for zeile in kopf.splitlines():
        if not zeile.strip():
            continue
        if zeile.lstrip().startswith("- ") and aktuell:
            daten.setdefault(aktuell, [])
            if isinstance(daten[aktuell], list):
                daten[aktuell].append(zeile.strip()[2:].strip())
            continue
        if ":" in zeile and not zeile.startswith(" "):
            key, _, wert = zeile.partition(":")
            key, wert = key.strip(), wert.strip().strip('"')
            aktuell = key
            daten[key] = wert if wert else []
    return daten


def liste(wert) -> list[str]:
    if isinstance(wert, list):
        return wert
    return [w.strip() for w in str(wert).split(",") if w.strip()]


def radar_ids(text: str) -> dict[str, str]:
    """Liest TR-Einträge aus den Tabellenzeilen des Tool-Radars: {TR-xxx: 'Tool (Ring)'}."""
    eintraege = {}
    for zeile in text.splitlines():
        m = re.match(r"\|\s*(TR-\d+)\s*\|\s*([^|]+)\|\s*([^|]+)\|", zeile)
        if m:
            eintraege[m.group(1)] = f"{m.group(2).strip()} ({m.group(3).strip().strip('*')})"
    return eintraege


def main() -> int:
    nur_pruefen = "--check" in sys.argv
    heute = date.today()
    eintraege, fehler, tr_eintraege = [], [], {}

    for pfad in sorted(ROOT.rglob("*.md")):
        if pfad.name in {"INDEX.md", "README.md"}:
            continue
        text = pfad.read_text(encoding="utf-8")
        meta = parse_frontmatter(text)
        rel = pfad.relative_to(ROOT).as_posix()
        if meta is None:
            fehler.append(f"{rel}: kein Frontmatter")
            continue
        for feld in PFLICHT:
            if not meta.get(feld):
                fehler.append(f"{rel}: Pflichtfeld `{feld}` fehlt")
        meta["_pfad"] = rel
        eintraege.append(meta)
        if meta.get("typ") == "tool":
            tr_eintraege.update(radar_ids(text))

    # Doppelte IDs
    gesehen: dict[str, str] = {}
    for e in eintraege:
        if e.get("id") in gesehen:
            fehler.append(f"Doppelte ID {e['id']}: {gesehen[e['id']]} und {e['_pfad']}")
        gesehen[e.get("id", "?")] = e["_pfad"]
    alle_ids = set(gesehen) | set(tr_eintraege)

    # Verweise prüfen
    for e in eintraege:
        for ref in liste(e.get("bezug", "")):
            if ID_MUSTER.fullmatch(ref) and ref not in alle_ids:
                fehler.append(f"{e['_pfad']}: Verweis auf unbekannte ID {ref}")

    # Repo-Ordner prüfen
    for e in eintraege:
        for ordner in liste(e.get("repo_ordner", "")):
            if not (REPO / ordner).is_dir():
                fehler.append(f"{e['_pfad']}: Repo-Ordner `{ordner}` existiert nicht")

    # Überfällige Reviews
    faellig = []
    for e in eintraege:
        try:
            if date.fromisoformat(str(e.get("review_bis"))) < heute:
                faellig.append(e)
        except ValueError:
            fehler.append(f"{e['_pfad']}: `review_bis` ist kein Datum (YYYY-MM-DD)")

    if fehler:
        print("Probleme gefunden:")
        for f in fehler:
            print(f"  - {f}")
    if nur_pruefen:
        print(f"{len(eintraege)} Einträge, {len(tr_eintraege)} Radar-Einträge, "
              f"{len(faellig)} Reviews fällig, {len(fehler)} Probleme.")
        return 1 if fehler else 0

    # ---------------- INDEX.md schreiben ----------------
    z = ["# Index der Bibliothek", "",
         f"*Automatisch erzeugt von `build_index.py` am {heute.isoformat()}. Nicht von Hand bearbeiten.*", "",
         f"**{len(eintraege)} Dokumente · {len(tr_eintraege)} Tool-Radar-Einträge · "
         f"{len(faellig)} Reviews fällig · {len(fehler)} offene Probleme**", ""]

    if faellig:
        z += ["## ⏰ Review fällig", "", "| ID | Titel | review_bis |", "|---|---|---|"]
        z += [f"| {e['id']} | [{e['titel']}]({e['_pfad']}) | {e['review_bis']} |" for e in faellig]
        z.append("")
    if fehler:
        z += ["## ⚠️ Offene Probleme", ""] + [f"- {f}" for f in fehler] + [""]

    nach_typ = defaultdict(list)
    for e in eintraege:
        nach_typ[e.get("typ", "sonstige")].append(e)
    for typ in TYP_REIHENFOLGE + sorted(set(nach_typ) - set(TYP_REIHENFOLGE)):
        if typ not in nach_typ:
            continue
        z += [f"## {TYP_NAME.get(typ, typ.title())}", "",
              "| ID | Titel | Status | Verifiziert | Bezug |", "|---|---|---|---|---|"]
        for e in sorted(nach_typ[typ], key=lambda e: e["id"]):
            z.append(f"| {e['id']} | [{e['titel']}]({e['_pfad']}) | {e['status']} | "
                     f"{e['verifiziert_am']} | {', '.join(liste(e.get('bezug', '')))} |")
        z.append("")

    if tr_eintraege:
        z += ["## Tool-Radar-Einträge", "", "| ID | Tool (Ring) |", "|---|---|"]
        z += [f"| {k} | {v} |" for k, v in sorted(tr_eintraege.items())]
        z.append("")

    ordner_index = defaultdict(list)
    for e in eintraege:
        for o in liste(e.get("repo_ordner", "")):
            ordner_index[o].append(e["id"])
    z += ["## Repo-Ordner → Bibliothek", "", "| Repo-Ordner | IDs |", "|---|---|"]
    for o in sorted(p.name for p in REPO.iterdir()
                    if p.is_dir() and not p.name.startswith(".") and p.name != ROOT.name):
        ids = ", ".join(sorted(ordner_index.get(o, []))) or "— *noch nicht zugeordnet*"
        z.append(f"| `{o}` | {ids} |")
    z.append("")

    tag_index = defaultdict(list)
    for e in eintraege:
        for t in liste(e.get("tags", "")):
            tag_index[t].append(e["id"])
    z += ["## Schlagwörter", ""]
    z += [f"- **{t}**: {', '.join(sorted(ids))}" for t, ids in sorted(tag_index.items())]
    z.append("")

    (ROOT / "INDEX.md").write_text("\n".join(z), encoding="utf-8")
    print(f"INDEX.md geschrieben: {len(eintraege)} Dokumente, {len(faellig)} Reviews fällig, "
          f"{len(fehler)} Probleme.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
