"""Extraction optimisée de rapports PDF du champ visuel 24-2."""

import re
import pdfplumber

LIGNES = [4, 6, 8, 8, 8, 8, 6, 4]


def _extraire_grille(mots, x_min, x_max, y_min, y_max):
    """Extrait et valide la grille de points pour une zone donnée."""
    nombres = sorted(
        (
            m
            for m in mots
            if y_min < m["top"] < y_max
            and x_min <= m["x0"]
            and m["x1"] <= x_max
            and re.fullmatch(r"-?\d+", m["text"])
        ),
        key=lambda m: m["top"],
    )
    lignes = []
    for m in nombres:
        if not lignes or m["top"] - lignes[-1][0]["top"] > 4:
            lignes.append([])
        lignes[-1].append(m)

    if [len(l) for l in lignes] != LIGNES:
        return None

    return [
        float(m["text"])
        for l in lignes
        for m in sorted(l, key=lambda m: m["x0"])
    ]


def _analyser_page(page, patient_defaut="A_SAISIR"):
    """Analyse une page de document pour en extraire un ou deux rapports."""
    texte = page.extract_text() or ""
    mots = page.extract_words()
    largeur = page.width
    milieu = largeur / 2

    # Recherche du titre de la section Déviation Totale
    titre = next(
        (
            b
            for a, b in zip(mots, mots[1:])
            if a["text"] == "Déviation" and b["text"] == "totale"
        ),
        None,
    )
    if not titre:
        return []

    # Délimitation basse de la carte
    fin = min(
        (
            m["top"]
            for m in mots
            if m["text"].startswith("Probabilité")
            and m["top"] > titre["bottom"]
        ),
        default=page.height,
    )

    # Identification des yeux présents sur la page
    yeux_trouves = sorted(list(set(re.findall(r"\((OD|OG)\)", texte))))
    if not yeux_trouves:
        return []

    # Détermination des zones d'analyse (gauche / droite)
    zones = []
    if len(yeux_trouves) == 2 or ("OD" in yeux_trouves and largeur > 500):
        zones.append(
            {"oeil": "OD", "x_min": 0, "x_max": milieu, "index": 0}
        )
        zones.append(
            {
                "oeil": "OG",
                "x_min": milieu,
                "x_max": largeur,
                "index": 1 if "OG" in yeux_trouves else 0,
            }
        )
    else:
        oeil_seul = yeux_trouves[0]
        zones.append(
            {"oeil": oeil_seul, "x_min": 0, "x_max": largeur, "index": 0}
        )

    # Extraction des données patients
    m_id = re.search(r"ID patient\s*:\s*(\S+)", texte) or re.search(
        r"(SYNTH-\d+)", texte
    )
    patient_id = m_id.group(1) if m_id else patient_defaut

    resultats = []
    for zone in zones:
        td = _extraire_grille(
            mots, zone["x_min"], zone["x_max"], titre["bottom"], fin
        )
        if td:
            resultats.append(
                {"patient_id": patient_id, "oeil": zone["oeil"], "td": td}
            )

    return resultats


def lire_rapport(fichier):
    """Lit un fichier PDF (scan ou natif texte) et retourne une liste de rapports."""
    rapports_par_oeil = {}

    with pdfplumber.open(fichier) as pdf:
        for page in pdf.pages:
            extractions = _analyser_page(page)
            for rap in extractions:
                oeil = rap["oeil"]
                # Évite les doublons et privilégie une extraction complète
                if oeil not in rapports_par_oeil or len(rap["td"]) == 52:
                    rapports_par_oeil[oeil] = rap

    if not rapports_par_oeil:
        raise ValueError(
            "Aucune carte 'Déviation totale' valide détectée dans le document."
        )

    return list(rapports_par_oeil.values())