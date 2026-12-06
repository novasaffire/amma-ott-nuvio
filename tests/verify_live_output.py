"""Post-build verifier: checks generated docs/ for Nuvio/Stremio protocol & audio rule invariants."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"


def verify() -> int:
    errors: list[str] = []

    manifest_path = DOCS / "manifest.json"
    dash_path = DOCS / "data" / "dashboard.json"
    if not manifest_path.exists():
        print("FAIL: docs/manifest.json missing")
        return 1
    if not dash_path.exists():
        print("FAIL: docs/data/dashboard.json missing")
        return 1
    if not (DOCS / ".nojekyll").exists():
        errors.append("docs/.nojekyll missing")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    dash = json.loads(dash_path.read_text(encoding="utf-8"))

    # 1. Verify Stremio/Nuvio manifest & all static catalog/filter routes
    for cat in manifest.get("catalogs", []):
        cat_file = DOCS / "catalog" / cat["type"] / f"{cat['id']}.json"
        if not cat_file.exists():
            errors.append(f"Missing catalog file: {cat_file}")
            continue
        payload = json.loads(cat_file.read_text(encoding="utf-8"))
        metas = payload.get("metas", [])
        for m in metas:
            if not str(m.get("id", "")).startswith("tt"):
                errors.append(f"Invalid IMDb ID in {cat['id']}: {m.get('id')}")
            if not m.get("poster"):
                errors.append(f"Missing poster in {cat['id']}: {m.get('id')}")

        for extra in cat.get("extra", []):
            if extra.get("name") == "genre":
                for opt in extra.get("options", []):
                    if " " in opt:
                        errors.append(f"Space in static genre option '{opt}' for {cat['id']}")
                    gf = DOCS / "catalog" / cat["type"] / cat["id"] / f"genre={opt}.json"
                    if not gf.exists():
                        errors.append(f"Missing genre filter file: {gf}")

    # 2. Strictly verify Mom's audio rule on EVERY approved movie in dashboard.json
    checked_ids: set[str] = set()
    lang_counts: dict[str, int] = {}
    for cat in dash.get("catalogs", []):
        for item in cat.get("items", []):
            iid = item["imdb_id"]
            if iid in checked_ids:
                continue
            checked_ids.add(iid)
            lang = item.get("original_language", "")
            lang_counts[lang] = lang_counts.get(lang, 0) + 1
            if lang not in {"kn", "te", "hi", "ml", "ta"}:
                errors.append(f"Disallowed language '{lang}' approved: {item['title']} ({iid})")
            if lang in {"ml", "ta"} and not item.get("kannada_audio_confirmed"):
                errors.append(
                    f"CRITICAL: {lang.upper()} movie approved WITHOUT confirmed Kannada dub: "
                    f"{item['title']} ({iid})"
                )

    print(f"Verified {len(checked_ids)} unique approved movies across {len(manifest.get('catalogs', []))} Nuvio catalogs.")
    print(f"Language breakdown: {lang_counts}")
    print(f"Dashboard stats: {dash.get('stats')}")

    if errors:
        print("\nVERIFICATION FAILED:")
        for e in errors:
            print("  -", e)
        return 1

    print("\nALL NUVIO PROTOCOL & MOM AUDIO-RULE INVARIANTS PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(verify())
