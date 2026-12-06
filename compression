"""
greenprompt_core.py
===================
Module métier (sans serveur, sans interface) pour le hackathon "LLM durables".
Conçu pour être importé par un backend (FastAPI, Flask, etc.).

Deux fonctionnalités :
  1. compress_prompt()  : réduit le nombre de tokens d'un prompt.
  2. Catalog            : charge master_environmental_dataset.csv et recommande
                          le modèle le moins coûteux pour une qualité minimale.
  + optimize()          : enchaîne les deux et compare à une baseline.

Toutes les fonctions publiques renvoient des dict sérialisables en JSON.

Exemple d'utilisation côté backend :
    from greenprompt_core import Catalog, optimize
    catalog = Catalog("master_environmental_dataset_clean (1).csv")   # une seule fois au démarrage
    result = optimize(catalog, prompt_text, query="ma question")
"""
import math
import re
from collections import Counter

import pandas as pd

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
COL = {
    "model": "Model",
    "company": "Company",
    "length": "length",
    "energy": "Mean Combined Energy (Wh)",
    "carbon": "Mean Combined Carbon (gCO2e)",
    "water": "Mean Combined Water (Site & Source, mL)",
    "quality": "Artificial Analysis Intelligence Index",
    "speed": "MedianTokens/s",
}

LENGTH_ORDER = ["Short", "Medium", "Long", "Extra Long"]

# Colonne "Query Length" du CSV : Short=300, Medium=1000, Long=1500, Extra Long=2000.
# Un prompt est rangé dans la plus petite classe qui le contient (arrondi au-dessus),
# ce qui est prudent : l'énergie estimée n'est jamais sous-évaluée.
LENGTH_MAX_TOKENS = {"Short": 300, "Medium": 1000, "Long": 1500}  # au-delà : Extra Long

OBJECTIVES = {"energy": "energy_wh", "carbon": "carbon_g", "water": "water_ml"}

# ---------------------------------------------------------------------------
# Tokens
# ---------------------------------------------------------------------------
try:
    import tiktoken
    _ENC = tiktoken.get_encoding("cl100k_base")
except Exception:
    _ENC = None

TOKENIZER = "tiktoken cl100k_base" if _ENC else "approximation (mots x 1.3)"


def count_tokens(text: str) -> int:
    if not text:
        return 0
    if _ENC is not None:
        return len(_ENC.encode(text))
    return math.ceil(len(re.findall(r"\w+|[^\w\s]", text, re.UNICODE)) * 1.3)


def length_class(n_tokens: int) -> str:
    for name in ("Short", "Medium", "Long"):
        if n_tokens <= LENGTH_MAX_TOKENS[name]:
            return name
    return "Extra Long"


# ---------------------------------------------------------------------------
# Compression de prompt
# ---------------------------------------------------------------------------
_FILLERS = [
    r"\bbonjour\b", r"\bbonsoir\b", r"\bsalut\b",
    r"s'il vous pla[iî]t", r"s'il te pla[iî]t",
    r"pouvez-vous m'aider [àa]", r"peux-tu m'aider [àa]",
    r"j'aimerais que vous", r"j'aimerais que tu",
    r"merci de bien vouloir", r"merci d'avance",
    r"en tant qu'assistant ia", r"bas[ée] sur les documents ci-dessus",
    r"(merci de )?r[ée]pondre [àa] ma question en utilisant les documents ci-dessous",
]

_STOPWORDS = set("""
le la les un une des de du d l et ou mais donc or ni car que qui quoi dont où
ce cet cette ces se sa son ses leur leurs mon ma mes ton ta tes notre votre
je tu il elle on nous vous ils elles me te lui y en à au aux par pour sur sous
dans avec sans entre vers chez est sont être avoir a ont été fait plus très
tout tous toute toutes comme si ne pas qu c j m n s t
""".split())


def _clean_text(text: str) -> str:
    t = text.replace("\u2019", "'").replace("\u00a0", " ")
    for pat in _FILLERS:
        t = re.sub(pat, "", t, flags=re.IGNORECASE)
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\s+([,;:.!?])", r"\1", t)
    t = re.sub(r"([,;:])(\s*[,;:])+", r"\1", t)
    t = re.sub(r"^[\s,;:.]+", "", t, flags=re.MULTILINE)
    t = re.sub(r"\n+", "\n", t)
    return t.strip()


def _split_sentences(text: str):
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+|\n+", text) if p and p.strip()]
    merged, i = [], 0
    while i < len(parts):
        if re.fullmatch(r"(document|source|extrait)\s*\d*\.?:?", parts[i], re.IGNORECASE) \
                and i + 1 < len(parts):
            merged.append(parts[i] + " " + parts[i + 1])
            i += 2
        else:
            merged.append(parts[i])
            i += 1
    return merged


def _key_terms(text: str):
    words = re.findall(r"\w+", text.lower(), re.UNICODE)
    return [w[:5] for w in words if w not in _STOPWORDS and len(w) > 2]  # racinisation grossière


def _score_sentences(sentences, query=None):
    doc_tf = Counter(t for s in sentences for t in set(_key_terms(s)))
    q_terms = set(_key_terms(query)) if query else set()
    scores = []
    for i, s in enumerate(sentences):
        terms = set(_key_terms(s))
        if not terms:
            scores.append(0.0)
            continue
        centrality = sum(doc_tf[t] for t in terms) / len(terms)
        overlap = len(terms & q_terms) / len(q_terms) if q_terms else 0.0
        scores.append(centrality + 3.0 * overlap + (0.5 if i == 0 else 0.0))
    return scores


def _select(sentences, budget, query=None):
    scores = _score_sentences(sentences, query)
    order = sorted(range(len(sentences)), key=lambda i: scores[i], reverse=True)
    chosen, used = set(), 0
    for i in order:
        cost = count_tokens(sentences[i])
        if used + cost <= budget or not chosen:
            chosen.add(i)
            used += cost
    return [sentences[i] for i in sorted(chosen)]


def _quality_proxy(original: str, compressed: str, top_k: int = 10) -> dict:
    """Rétention lexicale uniquement : NE mesure PAS la qualité réelle de la réponse du LLM."""
    a, b = Counter(_key_terms(original)), Counter(_key_terms(compressed))
    dot = sum(a[t] * b[t] for t in a)
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    top = [t for t, _ in a.most_common(top_k)]
    kept = sum(1 for t in top if t in b)
    return {
        "cosine_similarity": round(dot / (na * nb), 3) if na and nb else 0.0,
        "key_terms_kept_pct": round(100 * kept / len(top), 1) if top else 100.0,
    }


def compress_prompt(prompt: str, target_ratio: float = 0.6, query: str = None) -> dict:
    """
    prompt       : texte à compresser
    target_ratio : part de tokens à conserver (0.6 = viser -40 %)
    query        : question de l'utilisateur (aide à garder les phrases pertinentes)
    """
    if not prompt or not prompt.strip():
        return {"compressed_text": "", "tokens_original": 0, "tokens_compressed": 0,
                "tokens_saved": 0, "reduction_pct": 0.0,
                "quality_proxy": {"cosine_similarity": 1.0, "key_terms_kept_pct": 100.0},
                "tokenizer": TOKENIZER}
    tok_orig = count_tokens(prompt)
    cleaned = _clean_text(prompt)
    sentences = _split_sentences(cleaned)
    budget = int(count_tokens(cleaned) * target_ratio)
    if count_tokens(cleaned) > budget and len(sentences) > 2:
        compressed = "\n".join(_select(sentences, budget, query))
    else:
        compressed = cleaned
    tok_comp = count_tokens(compressed)
    saved = max(0, tok_orig - tok_comp)
    return {
        "compressed_text": compressed,
        "tokens_original": tok_orig,
        "tokens_compressed": tok_comp,
        "tokens_saved": saved,
        "reduction_pct": round(100 * saved / tok_orig, 1) if tok_orig else 0.0,
        "quality_proxy": _quality_proxy(_clean_text(prompt), compressed),
        "tokenizer": TOKENIZER,
    }


# ---------------------------------------------------------------------------
# Catalogue de modèles (jeu de données des organisateurs)
# ---------------------------------------------------------------------------
class Catalog:
    """Table agrégée (modèle x classe de longueur) construite depuis le CSV."""

    def __init__(self, csv_path: str):
        cols = [COL[k] for k in ("model", "company", "length", "energy", "carbon",
                                 "water", "quality", "speed")]
        df = pd.read_csv(csv_path, usecols=cols, low_memory=False)
        # Certaines cellules contiennent des nombres avec séparateur ("1,079") : on nettoie.
        for k in ("energy", "carbon", "water", "quality", "speed"):
            df[COL[k]] = pd.to_numeric(
                df[COL[k]].astype(str).str.replace(",", "", regex=False), errors="coerce")
        g = df.groupby([COL["model"], COL["length"]], as_index=False).agg(
            company=(COL["company"], "first"),
            energy_wh=(COL["energy"], "mean"),
            carbon_g=(COL["carbon"], "mean"),
            water_ml=(COL["water"], "mean"),
            quality=(COL["quality"], "mean"),
            tokens_per_s=(COL["speed"], "median"),
        ).rename(columns={COL["model"]: "model", COL["length"]: "length"})
        # Les modèles sans indice de qualité ne peuvent pas être comparés : exclus.
        self.table = g.dropna(subset=["quality", "energy_wh"]).reset_index(drop=True)

    # -- lecture -----------------------------------------------------------
    def models(self) -> list:
        """Liste des modèles disponibles (pour un endpoint GET /models)."""
        m = self.table.groupby("model", as_index=False).agg(
            company=("company", "first"), quality=("quality", "mean"))
        return [{"model": r.model, "company": r.company, "quality": round(float(r.quality), 1)}
                for r in m.sort_values("quality", ascending=False).itertuples()]

    def impact(self, model: str, length: str):
        row = self.table[(self.table.model == model) & (self.table.length == length)]
        if row.empty:
            return None
        r = row.iloc[0]
        return {"model": model, "length": length,
                "energy_wh": round(float(r.energy_wh), 4),
                "carbon_g": round(float(r.carbon_g), 4),
                "water_ml": round(float(r.water_ml), 4),
                "quality": round(float(r.quality), 1),
                "tokens_per_s": round(float(r.tokens_per_s), 1)}

    # -- décisions ---------------------------------------------------------
    def baseline(self, length: str):
        """Référence : le modèle le plus performant (indice de qualité max)."""
        sub = self.table[self.table.length == length]
        if sub.empty:
            return None
        return sub.sort_values(["quality", "energy_wh"], ascending=[False, True]).iloc[0].model

    def recommend(self, length: str, max_quality_loss_pct: float = 20.0,
                  objective: str = "energy", baseline_model: str = None,
                  min_tokens_per_s: float = None, exclude: list = None):
        """
        Modèle le moins coûteux dont la qualité reste >= (1 - perte) x qualité baseline.
        objective : "energy" | "carbon" | "water"
        """
        col = OBJECTIVES[objective]
        sub = self.table[self.table.length == length]
        if exclude:
            sub = sub[~sub.model.isin(exclude)]
        if min_tokens_per_s:
            sub = sub[sub.tokens_per_s >= min_tokens_per_s]
        base = baseline_model or self.baseline(length)
        if sub.empty or base is None:
            return None
        base_q = self.table[self.table.model == base].quality.mean()
        ok = sub[sub.quality >= base_q * (1 - max_quality_loss_pct / 100)]
        if ok.empty:
            return base
        return ok.sort_values(col).iloc[0].model


# ---------------------------------------------------------------------------
# Pipeline complet : compression + routage + comparaison à la baseline
# ---------------------------------------------------------------------------
def _pct(saved, ref):
    return round(100 * saved / ref, 1) if ref else 0.0


def optimize(catalog: Catalog, prompt: str, query: str = None,
             target_ratio: float = 0.6, max_quality_loss_pct: float = 20.0,
             objective: str = "energy", min_tokens_per_s: float = None) -> dict:
    comp = compress_prompt(prompt, target_ratio, query)
    len_before = length_class(comp["tokens_original"])
    len_after = length_class(comp["tokens_compressed"])

    base_model = catalog.baseline(len_before)
    base = catalog.impact(base_model, len_before) if base_model else None

    rec_model = catalog.recommend(len_after, max_quality_loss_pct, objective,
                                  baseline_model=base_model, min_tokens_per_s=min_tokens_per_s)
    opt = catalog.impact(rec_model, len_after) if rec_model else None

    # Gain dû à la compression seule (même modèle que la baseline)
    comp_only = catalog.impact(base_model, len_after) if base_model else None

    savings = None
    if base and opt:
        savings = {
            "energy_wh": round(base["energy_wh"] - opt["energy_wh"], 4),
            "energy_pct": _pct(base["energy_wh"] - opt["energy_wh"], base["energy_wh"]),
            "carbon_g": round(base["carbon_g"] - opt["carbon_g"], 4),
            "carbon_pct": _pct(base["carbon_g"] - opt["carbon_g"], base["carbon_g"]),
            "water_ml": round(base["water_ml"] - opt["water_ml"], 4),
            "water_pct": _pct(base["water_ml"] - opt["water_ml"], base["water_ml"]),
            "quality_loss_pct": _pct(base["quality"] - opt["quality"], base["quality"]),
        }
    return {
        "compression": comp,
        "length_before": len_before,
        "length_after": len_after,
        "baseline": base,                      # modèle top qualité, prompt d'origine
        "compression_only": comp_only,         # même modèle, prompt compressé
        "optimized": opt,                      # modèle recommandé, prompt compressé
        "savings_vs_baseline": savings,
        "params": {"target_ratio": target_ratio, "max_quality_loss_pct": max_quality_loss_pct,
                   "objective": objective, "min_tokens_per_s": min_tokens_per_s},
    }


# ---------------------------------------------------------------------------
# Test rapide : python greenprompt_core.py chemin/vers/le_fichier.csv
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import json
    import sys

    path = sys.argv[1] if len(sys.argv) > 1 else "master_environmental_dataset_clean (1).csv"
    cat = Catalog(path)
    print(f"{len(cat.models())} modèles chargés (tokenizer : {TOKENIZER})\n")

    demo = (
        "Bonjour, merci de bien vouloir répondre à ma question en utilisant les documents ci-dessous.\n"
        "Document 1. La quantization réduit la précision des poids d'un modèle, de 16 bits à 4 bits.\n"
        "La quantization diminue la mémoire nécessaire et l'énergie à l'inférence.\n"
        "L'entreprise a été fondée en 1998 et son siège se trouve à Lyon.\n"
        "Document 2. Le routage de modèles envoie les requêtes simples vers un petit modèle.\n"
        "Les requêtes complexes vont vers un grand modèle, ce qui réduit l'énergie moyenne.\n"
        "Le restaurant du personnel propose un menu végétarien le jeudi.\n"
        "Question : comment réduire l'énergie consommée par un LLM à l'inférence ?"
    )
    out = optimize(cat, demo, query="comment réduire l'énergie consommée par un LLM")
    print(json.dumps(out, indent=2, ensure_ascii=False))
