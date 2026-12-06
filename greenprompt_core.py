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


_CODE_RE = re.compile(r"```.*?```", re.DOTALL)
_CONSTRAINT_RE = re.compile(
    r"\b(doit|doivent|ne pas|ne jamais|jamais|toujours|obligatoire|uniquement|exactement|"
    r"au maximum|au minimum|maximum|minimum|json|format)\b", re.IGNORECASE)
_TASK_RE = re.compile(r"^(question|consigne|t[aâ]che|instruction|objectif)\s*:", re.IGNORECASE)


def _split_sentences(text: str):
    """Découpe en phrases ; les blocs de code ``` sont conservés d'un seul tenant."""
    codes = []

    def _stash(m):
        codes.append(m.group(0))
        return f" §CODE{len(codes) - 1}§ "

    t = _CODE_RE.sub(_stash, text)
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+|\n+", t) if p and p.strip()]
    merged, i = [], 0
    while i < len(parts):
        if re.fullmatch(r"(document|source|extrait)\s*\d*\.?:?", parts[i], re.IGNORECASE) \
                and i + 1 < len(parts):
            merged.append(parts[i] + " " + parts[i + 1])
            i += 2
        else:
            merged.append(parts[i])
            i += 1
    # restauration du code, suppression des doublons exacts
    out, seen = [], set()
    for sent in merged:
        sent = re.sub(r"§CODE(\d+)§", lambda m: codes[int(m.group(1))], sent)
        key = re.sub(r"\W+", " ", sent.lower()).strip()
        if key in seen:
            continue
        seen.add(key)
        out.append(sent)
    return out


def _key_terms(text: str):
    words = re.findall(r"\w+", text.lower(), re.UNICODE)
    return [w[:5] for w in words if w not in _STOPWORDS and len(w) > 2]  # racinisation grossière


def _vectors(sentences):
    """Vecteurs TF-IDF (dict) par phrase + vecteur du document + idf."""
    toks = [Counter(_key_terms(s)) for s in sentences]
    df = Counter(t for c in toks for t in c)
    n = len(sentences)
    idf = {t: math.log((n + 1) / (d + 1)) + 1.0 for t, d in df.items()}
    vecs = [{t: f * idf[t] for t, f in c.items()} for c in toks]
    doc = Counter()
    for v in vecs:
        doc.update(v)
    return vecs, dict(doc), idf


def _cos(a: dict, b: dict) -> float:
    dot = sum(v * b.get(t, 0.0) for t, v in a.items())
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return dot / (na * nb) if na and nb else 0.0


def _jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


W_DENSITY = 0.8


def _analyse(sentences, query=None):
    """Retourne (scores, obligatoires) pour chaque phrase."""
    vecs, doc, idf = _vectors(sentences)
    q_terms = set(_key_terms(query)) if query else set()
    q_weight = sum(idf.get(t, 1.0) for t in q_terms) or 1.0
    n = len(sentences)
    max_idf = max(idf.values()) if idf else 1.0
    scores, mandatory = [], set()
    for i, s in enumerate(sentences):
        terms = set(vecs[i])
        # densité d'information : phrases faites de termes rares = plus informatives,
        # phrases "gabarit" (mots répétés partout) = souvent du bruit
        density = (sum(idf[t] for t in terms) / len(terms) / max_idf) if terms else 0.0
        rel = sum(idf.get(t, 1.0) for t in terms & q_terms) / q_weight if q_terms else 0.0
        score = (0.5 * _cos(vecs[i], doc)          # centralité
                 + W_DENSITY * density              # densité d'information
                 + 2.0 * rel                        # pertinence pour la question
                 + (0.15 if re.search(r"\d", s) else 0.0)   # chiffres, dates
                 + (0.6 if _CONSTRAINT_RE.search(s) else 0.0)  # contraintes de format
                 + (0.1 if i == 0 else 0.0))
        scores.append(score)
        if "```" in s or _TASK_RE.match(s) or (s.rstrip().endswith("?") and i >= n - 2):
            mandatory.add(i)                        # code, consigne, question finale
    return scores, mandatory


def _select(sentences, budget, query=None, mmr_lambda=0.6):
    """Sélection gloutonne avec pénalité de redondance (MMR), obligatoires d'abord."""
    scores, mandatory = _analyse(sentences, query)
    termsets = [set(_key_terms(s)) for s in sentences]
    costs = [count_tokens(s) + 1 for s in sentences]
    chosen = set(mandatory)
    used = sum(costs[i] for i in chosen)
    while True:
        best, best_val = None, None
        for i in range(len(sentences)):
            if i in chosen or used + costs[i] > budget:
                continue
            redundancy = max((_jaccard(termsets[i], termsets[j]) for j in chosen), default=0.0)
            val = scores[i] - mmr_lambda * redundancy
            if best_val is None or val > best_val:
                best, best_val = i, val
        if best is None:
            break
        chosen.add(best)
        used += costs[best]
    if not chosen:  # budget minuscule : garder au moins la meilleure phrase
        chosen.add(max(range(len(sentences)), key=lambda i: scores[i]))
    return sorted(chosen)


def _quality_proxy(original: str, compressed: str, query: str = None, top_k: int = 10) -> dict:
    """Rétention lexicale uniquement : NE mesure PAS la qualité réelle de la réponse du LLM."""
    a, b = Counter(_key_terms(original)), Counter(_key_terms(compressed))
    dot = sum(a[t] * b[t] for t in a)
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    top = [t for t, _ in a.most_common(top_k)]
    kept = sum(1 for t in top if t in b)
    nums_o = set(re.findall(r"\d+(?:[.,]\d+)?", original))
    nums_c = set(re.findall(r"\d+(?:[.,]\d+)?", compressed))
    q = set(_key_terms(query)) if query else set()
    return {
        "cosine_similarity": round(dot / (na * nb), 3) if na and nb else 0.0,
        "key_terms_kept_pct": round(100 * kept / len(top), 1) if top else 100.0,
        "numbers_kept_pct": round(100 * len(nums_o & nums_c) / len(nums_o), 1) if nums_o else 100.0,
        "query_coverage_pct": round(100 * len(q & set(b)) / len(q), 1) if q else None,
    }


def auto_target_ratio(n_tokens_cleaned: int, max_reduction_pct: float = 50.0):
    """
    Les estimations du CSV sont PAR CLASSE de longueur : compresser n'est visible
    dans les données que si l'on passe sous un seuil (1500 -> 1000 -> 300 tokens).
    Renvoie le ratio qui permet de descendre d'une classe, ou None si c'est trop coûteux.
    """
    below = [t for t in LENGTH_MAX_TOKENS.values() if t < n_tokens_cleaned]
    if not below:
        return None
    threshold = max(below)
    ratio = (threshold * 0.97) / n_tokens_cleaned      # marge de sécurité de 3 %
    return ratio if ratio >= 1 - max_reduction_pct / 100 else None


_ENTITY_RE = re.compile(
    r"https?://\S+|\S+@\S+|\b[A-ZÀ-Ý]{2,}\w*\b|(?<=[a-zà-ÿ,;] )[A-ZÀ-Ý][\wà-ÿ-]+")
_NUM_RE = re.compile(r"\d+(?:[.,]\d+)?")
_WARN_RE = re.compile(
    r"\b(interdit|évite[rz]?|surtout|important|attention|sans|jamais|ne\s+\w+\s+pas)\b", re.IGNORECASE)
_LIST_RE = re.compile(r"^\s*([-*•]|\d+[.)])\s+")
_HEADER_RE = re.compile(r"^(document|source|extrait)\s*\d*\.?:?\s*", re.IGNORECASE)


def _is_protected(sentence: str) -> bool:
    """Phrase qu'on ne supprime JAMAIS en mode sûr : chiffres, noms propres, sigles,
    liens, contraintes, avertissements, listes, citations, code, consignes."""
    t = _HEADER_RE.sub("", sentence)
    return bool(_NUM_RE.search(t) or _ENTITY_RE.search(t) or _CONSTRAINT_RE.search(t)
                or _WARN_RE.search(t) or _LIST_RE.match(t) or "```" in t
                or _TASK_RE.match(t) or '"' in t or "«" in t)


def _critical_items(text: str) -> set:
    """Éléments qui ne doivent pas disparaître : nombres, liens, sigles, noms propres."""
    text = re.sub(r"(?im)^(document|source|extrait)\s*\d*\.?:?\s*", "", text)  # numéros d'étiquettes ignorés
    items = set(_NUM_RE.findall(text))
    items |= {m.group(0).lower() for m in _ENTITY_RE.finditer(text)}
    return items


def _safe_prune(sentences, query, max_tokens_to_remove, head=2, tail=3):
    """
    Mode sûr : ne retire que
      1) les quasi-doublons (mêmes mots, mêmes chiffres) d'une phrase déjà gardée ;
      2) si une question est fournie, les phrases NON protégées, hors début/fin du prompt,
         sans aucun mot en commun avec la question et parmi les 30 % les moins informatives, et seulement si le prompt fait au moins 300 tokens.
    En cas de doute, la phrase est gardée.
    """
    n = len(sentences)
    scores, mandatory = _analyse(sentences, query)
    termsets = [set(_key_terms(s)) for s in sentences]
    nums = [set(_NUM_RE.findall(s)) for s in sentences]
    costs = [count_tokens(s) + 1 for s in sentences]
    drop, removed = set(), 0

    for i in range(n):                                   # 1) quasi-doublons
        if i in mandatory or removed >= max_tokens_to_remove:
            continue
        for j in range(i):
            if j not in drop and nums[i] == nums[j] and _jaccard(termsets[i], termsets[j]) >= 0.8:
                drop.add(i)
                removed += costs[i]
                break

    q = set(_key_terms(query)) if query else set()
    # 2) hors-sujet évident : seulement pour les contextes longs (>= 300 tokens),
    #    jamais sur un prompt court où chaque phrase compte
    if q and sum(costs) >= 300:
        cutoff = sorted(scores)[int(0.3 * n)] if n else 0.0
        cands = [i for i in range(n)
                 if i not in drop and i not in mandatory
                 and head <= i < n - tail
                 and not _is_protected(sentences[i])
                 and not (termsets[i] & q)
                 and scores[i] <= cutoff]
        for i in sorted(cands, key=lambda k: scores[k]):
            if removed + costs[i] > max_tokens_to_remove:
                continue
            drop.add(i)
            removed += costs[i]
    return [i for i in range(n) if i not in drop]


def compress_prompt(prompt: str, target_ratio: float = 0.6, query: str = None,
                    auto_target: bool = False, max_reduction_pct: float = 40.0,
                    mode: str = "safe") -> dict:
    """
    mode = "lossless"   : nettoyage + doublons exacts uniquement (aucune perte d'information).
         = "safe"       : (défaut) + retire quasi-doublons et hors-sujet évident, jamais les
                          chiffres/noms/contraintes ; limité à max_reduction_pct ; garde-fou final.
         = "aggressive" : sélection par budget (target_ratio ou auto_target) ; PEUT perdre de
                          l'information, à réserver aux longs contextes (RAG) et à tester.
    query : la question de l'utilisateur (indispensable pour retirer du hors-sujet).
    """
    empty_proxy = {"cosine_similarity": 1.0, "key_terms_kept_pct": 100.0,
                   "numbers_kept_pct": 100.0, "query_coverage_pct": None}
    if not prompt or not prompt.strip():
        return {"compressed_text": "", "tokens_original": 0, "tokens_compressed": 0,
                "tokens_saved": 0, "reduction_pct": 0.0, "kept_sentences": 0,
                "dropped_sentences": [], "mode": mode, "fallback_used": False,
                "target_ratio_used": target_ratio, "quality_proxy": empty_proxy,
                "tokenizer": TOKENIZER}

    tok_orig = count_tokens(prompt)
    cleaned = _clean_text(prompt)
    tok_clean = count_tokens(cleaned)
    sentences = _split_sentences(cleaned)          # supprime déjà les doublons exacts
    lossless = "\n".join(sentences)
    ratio, fallback = target_ratio, False

    if mode == "lossless" or len(sentences) <= 2:
        idx = list(range(len(sentences)))
    elif mode == "aggressive":
        if auto_target:
            r = auto_target_ratio(tok_clean, max_reduction_pct)
            ratio = r if r is not None else ratio
        budget = int(tok_clean * ratio)
        idx = _select(sentences, budget, query) if tok_clean > budget else list(range(len(sentences)))
    else:                                           # "safe"
        cap = int(tok_clean * max_reduction_pct / 100)
        idx = _safe_prune(sentences, query, cap)

    compressed = "\n".join(sentences[i] for i in idx)
    if mode != "aggressive" and not _critical_items(lossless) <= _critical_items(compressed):
        compressed, idx, fallback = lossless, list(range(len(sentences))), True  # garde-fou

    keep = set(idx)
    dropped = [sentences[i] for i in range(len(sentences)) if i not in keep]
    tok_comp = count_tokens(compressed)
    saved = max(0, tok_orig - tok_comp)
    return {
        "compressed_text": compressed,
        "tokens_original": tok_orig,
        "tokens_compressed": tok_comp,
        "tokens_saved": saved,
        "reduction_pct": round(100 * saved / tok_orig, 1) if tok_orig else 0.0,
        "kept_sentences": len(keep),
        "dropped_sentences": dropped,          # transparence : ce qui a été retiré
        "mode": mode,
        "fallback_used": fallback,
        "target_ratio_used": round(ratio, 3) if mode == "aggressive" else None,
        "quality_proxy": _quality_proxy(_clean_text(prompt), compressed, query),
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
             objective: str = "energy", min_tokens_per_s: float = None,
             auto_target: bool = False, max_reduction_pct: float = 40.0,
             mode: str = "safe") -> dict:
    comp = compress_prompt(prompt, target_ratio, query, auto_target, max_reduction_pct, mode)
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
                   "objective": objective, "min_tokens_per_s": min_tokens_per_s,
                   "auto_target": auto_target, "max_reduction_pct": max_reduction_pct,
                   "mode": mode},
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
