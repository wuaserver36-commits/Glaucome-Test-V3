"""Compare les valeurs lues dans les PDF aux valeurs d'origine (etiquettes.json).
Usage : python tester_import.py dossier_des_pdf"""
import json, sys
from pathlib import Path
from lecture_pdf import lire_rapport

dossier = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
labels = json.loads((dossier / "etiquettes.json").read_bytes().decode("utf-8" if sys.flags.utf8_mode else __import__("locale").getpreferredencoding()))
ok = 0
for lab in labels:
    attendu = [p["td"] for p in lab["points"] if p["td"] is not None]
    try:
        lu = lire_rapport(dossier / lab["fichier"])["td"]
        if lu == attendu:
            ok += 1
        else:
            print("DIFFÉRENT :", lab["fichier"])
    except Exception as e:
        print("ERREUR :", lab["fichier"], e)
print(f"{ok}/{len(labels)} rapports lus sans aucune erreur")
