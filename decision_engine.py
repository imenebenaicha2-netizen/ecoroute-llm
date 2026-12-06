"""
EcoRoute AI - decision_engine.py  (Personne 1 : Backend Data & Moteur de Décision)

Tâche 2 : grille de correspondance  (type de tâche + profil + contrainte -> seuil de qualité)
Tâche 3 : evaluate_and_route(profil, type_tache) -> modèle optimal + gains + explication

Test en ligne de commande :
    python decision_engine.py --grille
    python decision_engine.py --profil Etudiant --tache resume --contrainte sobriete
    python decision_engine.py --profil Chercheur --tache maths --contrainte precision
"""
import argparse
import os
import unicodedata

import pandas as pd

# ======================================================================
# 0) CONFIGURATION - À ADAPTER aux noms de colonnes de VOTRE CSV
# ======================================================================
CSV = "master_environmental_dataset.csv"

COL = {
    "modele":  "model",        # nom du modèle
    "gamme":   "size_class",   # Nano/Micro 8B, MoE, Large 70B+ (facultatif)
    "energie": "energy_wh",    # Wh par requête
    "co2":     "gco2e",        # gCO2e par requête (facultatif : calculé sinon)
    "eau":     "water_ml",     # mL d'eau par requête (facultatif : calculé sinon)
    "mmlu":    "mmlu",         # score de qualité général
    "code":    "humaneval",    # score code (facultatif)
    "maths":   "gsm8k",        # score maths/raisonnement (facultatif)
}

MODELE_REFERENCE = "GPT-4"     # modèle "par défaut" utilisé pour calculer les gains

# Facteurs de conversion si gCO2e / mL absents du dataset (hypothèses à citer dans le pitch)
INTENSITE_CARBONE_G_PAR_KWH = 475   # mix électrique, ex. Tunisie ~ 450-500 g/kWh
EAU_L_PAR_KWH = 1.8                 # WUE moyen data center (L/kWh)

# ======================================================================
# 1) TÂCHE 2 : GRILLE DE CORRESPONDANCE
# ======================================================================
# Chaque type de tâche -> benchmark qui mesure la qualité utile + seuil de base (sur 100)
GRILLE_TACHES = {
    "resume":     {"label": "Résumé / Extraction",          "benchmark": "mmlu",  "seuil": 55},
    "code":       {"label": "Rédaction de code",            "benchmark": "code",  "seuil": 65},
    "maths":      {"label": "Raisonnement complexe / Maths", "benchmark": "maths", "seuil": 75},
    "discussion": {"label": "Discussion générale",          "benchmark": "mmlu",  "seuil": 50},
}

# Ajustement du seuil selon le profil (points)
AJUST_PROFIL = {
    "etudiant":    -5,   # tolère une qualité un peu moindre
    "developpeur":  0,
    "entreprise":  +5,   # usage pro, exigence plus haute
    "chercheur":  +10,   # précision prioritaire
}

# Ajustement selon la contrainte choisie dans le questionnaire
AJUST_CONTRAINTE = {
    "precision":  +10,   # "Précision absolue requise"
    "equilibre":    0,
    "sobriete":   -10,   # "Économie maximale / Sobriété"
}

ALIAS = {  # accepte les libellés du questionnaire
    "resume/extraction": "resume", "extraction": "resume", "resume": "resume",
    "redaction de code": "code", "code": "code",
    "raisonnement complexe/maths": "maths", "raisonnement": "maths", "maths": "maths",
    "discussion generale": "discussion", "discussion": "discussion",
    "entreprise / acheteur it": "entreprise", "acheteur it": "entreprise",
    "precision absolue requise": "precision", "economie maximale": "sobriete",
}


def _norm(txt: str) -> str:
    """minuscules, sans accents, sans espaces superflus, puis alias."""
    t = unicodedata.normalize("NFKD", str(txt)).encode("ascii", "ignore").decode().lower().strip()
    return ALIAS.get(t, t)


def seuil_qualite(profil: str, type_tache: str, contrainte: str = "equilibre") -> float:
    """Applique la grille : seuil de base de la tâche + ajustements, borné à [30, 95]."""
    tache = GRILLE_TACHES[_norm(type_tache)]
    s = tache["seuil"] + AJUST_PROFIL.get(_norm(profil), 0) + AJUST_CONTRAINTE.get(_norm(contrainte), 0)
    return max(30, min(95, s))


# ======================================================================
# 2) CHARGEMENT DES DONNÉES (résultat de la tâche 1)
# ======================================================================
def charger_donnees(chemin: str = CSV) -> pd.DataFrame:
    if not os.path.exists(chemin):
        print(f"[!] {chemin} introuvable -> données de DÉMO FICTIVES utilisées.")
        return _donnees_demo()

    df = pd.read_csv(chemin)
    # renommage vers des noms internes stables
    inverse = {v: k for k, v in COL.items() if v in df.columns}
    df = df.rename(columns=inverse)
    manquantes = [c for c in ("modele", "energie", "mmlu") if c not in df.columns]
    if manquantes:
        raise ValueError(f"Colonnes obligatoires absentes : {manquantes}. "
                         f"Colonnes du CSV : {list(pd.read_csv(chemin, nrows=0).columns)} -> corrigez COL.")

    df = df.dropna(subset=["modele", "energie"])
    # scores en 0-1 -> 0-100
    for c in ("mmlu", "code", "maths"):
        if c in df.columns and df[c].max() <= 1.0:
            df[c] = df[c] * 100
    # CO2 / eau calculés si absents
    if "co2" not in df.columns:
        df["co2"] = df["energie"] / 1000 * INTENSITE_CARBONE_G_PAR_KWH
    if "eau" not in df.columns:
        df["eau"] = df["energie"] / 1000 * EAU_L_PAR_KWH * 1000
    if "gamme" not in df.columns:
        df["gamme"] = ""
    return df.reset_index(drop=True)


def _donnees_demo() -> pd.DataFrame:
    """VALEURS FICTIVES uniquement pour tester le code sans le CSV."""
    return pd.DataFrame([
        ["Phi-3 Mini 3.8B",  "Nano/Micro", 0.08, 69, 40, 75],
        ["Llama 3.1 8B",     "Nano/Micro", 0.15, 68, 62, 80],
        ["Mixtral 8x7B",     "MoE",        0.45, 70, 40, 74],
        ["Qwen2.5 72B",      "Large 70B+", 1.90, 85, 80, 91],
        ["Llama 3.1 70B",    "Large 70B+", 1.80, 83, 80, 93],
        ["GPT-4",            "Large 70B+", 4.00, 86, 85, 92],
    ], columns=["modele", "gamme", "energie", "mmlu", "code", "maths"]).assign(
        co2=lambda d: d.energie / 1000 * INTENSITE_CARBONE_G_PAR_KWH,
        eau=lambda d: d.energie * EAU_L_PAR_KWH,
    )


# ======================================================================
# 3) TÂCHE 3 : evaluate_and_route
# ======================================================================
def evaluate_and_route(profil: str, type_tache: str, contrainte: str = "equilibre",
                       df: pd.DataFrame | None = None) -> dict:
    df = charger_donnees() if df is None else df
    cle = _norm(type_tache)
    if cle not in GRILLE_TACHES:
        raise ValueError(f"Type de tâche inconnu '{type_tache}'. Choix : {list(GRILLE_TACHES)}")
    tache = GRILLE_TACHES[cle]
    seuil = seuil_qualite(profil, type_tache, contrainte)

    # score utilisé : benchmark de la tâche, repli sur MMLU s'il manque
    bench = tache["benchmark"]
    df = df.copy()
    df["score"] = df[bench].fillna(df["mmlu"]) if bench in df.columns else df["mmlu"]

    # modèle de référence (par défaut) : celui nommé, sinon le plus énergivore
    ref_rows = df[df["modele"].str.contains(MODELE_REFERENCE, case=False, regex=False)]
    ref = ref_rows.iloc[0] if len(ref_rows) else df.loc[df["energie"].idxmax()]

    # sélection : qualité >= seuil, puis énergie minimale (départage : meilleur score)
    eligibles = df[df["score"] >= seuil].sort_values(["energie", "score"], ascending=[True, False])
    seuil_atteint = len(eligibles) > 0
    choix = eligibles.iloc[0] if seuil_atteint else df.loc[df["score"].idxmax()]

    gain = {
        "wh":    ref["energie"] - choix["energie"],
        "gco2e": ref["co2"] - choix["co2"],
        "ml_eau": ref["eau"] - choix["eau"],
    }
    gain_pct = 100 * gain["wh"] / ref["energie"] if ref["energie"] else 0.0

    if seuil_atteint:
        explication = (
            f"Modèle {choix['modele']} sélectionné pour une tâche « {tache['label']} » "
            f"(profil {profil}, contrainte {contrainte}) : score {bench.upper()} de {choix['score']:.0f} "
            f"pour un seuil requis de {seuil:.0f}, et c'est le moins énergivore des "
            f"{len(eligibles)} modèles qui l'atteignent. "
            f"Gain vs {ref['modele']} : -{gain_pct:.0f} % d'énergie "
            f"({gain['wh']:.2f} Wh, {gain['gco2e']:.2f} gCO2e, {gain['ml_eau']:.1f} mL d'eau par requête)."
        )
    else:
        explication = (
            f"Aucun modèle n'atteint le seuil {seuil:.0f} pour « {tache['label']} » : "
            f"{choix['modele']} est proposé car c'est le plus performant ({choix['score']:.0f})."
        )

    return {
        "modele": choix["modele"],
        "gamme": choix.get("gamme", ""),
        "score": round(float(choix["score"]), 1),
        "seuil": seuil,
        "seuil_atteint": seuil_atteint,
        "wh": round(float(choix["energie"]), 4),
        "gco2e": round(float(choix["co2"]), 4),
        "ml_eau": round(float(choix["eau"]), 2),
        "modele_reference": ref["modele"],
        "gain_wh": round(float(gain["wh"]), 4),
        "gain_gco2e": round(float(gain["gco2e"]), 4),
        "gain_ml_eau": round(float(gain["ml_eau"]), 2),
        "gain_pct": round(float(gain_pct), 1),
        "alternatives": eligibles[["modele", "score", "energie"]].head(3).to_dict("records"),
        "explication": explication,
    }


# ======================================================================
# 4) TEST EN LIGNE DE COMMANDE
# ======================================================================
def _afficher_grille():
    print(f"{'Tâche':32s} {'Bench':6s} " + " ".join(f"{p:>11s}" for p in AJUST_PROFIL))
    for cle, t in GRILLE_TACHES.items():
        for c in AJUST_CONTRAINTE:
            vals = " ".join(f"{seuil_qualite(p, cle, c):>11.0f}" for p in AJUST_PROFIL)
            print(f"{t['label'][:22]+' / '+c:32s} {t['benchmark']:6s} {vals}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="EcoRoute - moteur de décision")
    ap.add_argument("--profil", default="Etudiant")
    ap.add_argument("--tache", default="resume")
    ap.add_argument("--contrainte", default="equilibre")
    ap.add_argument("--grille", action="store_true", help="affiche la grille des seuils")
    a = ap.parse_args()

    if a.grille:
        _afficher_grille()
    else:
        r = evaluate_and_route(a.profil, a.tache, a.contrainte)
        for k, v in r.items():
            if k != "explication":
                print(f"{k:18s}: {v}")
        print("\n" + r["explication"])
