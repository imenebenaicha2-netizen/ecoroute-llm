"""
rag_module.py - Couche RAG pour EcoRoute-LLM & GreenPrompt Optimizer
====================================================================
Aucune API payante : recherche TF-IDF (scikit-learn) sur le dataset CSV.

Flux :
    Question -> [1] FAQ Q/R (match direct)   -> reponse immediate
             -> [2] RAG (top-k lignes CSV)   -> contexte
             -> [3] Compression (Personne 2) -> prompt allege
             -> [4] Routage (Personne 1)     -> modele le plus sobre suffisant
             -> [5] Reponse + impact (Wh, mL, gCO2e) -> Streamlit (Personne 3)

Usage rapide :
    python rag_module.py --csv master_environmental_dataset.csv(2) --ask "Quel modele est le plus sobre ?"
    python rag_module.py --csv master_environmental_dataset.csv --build-qa qa_knowledge_base.csv
"""
from __future__ import annotations

import argparse
import re
from typing import Callable, Optional

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

# --------------------------------------------------------------------------
# 1. CONFIGURATION : mapping des colonnes de TON dataset
#    -> si tes colonnes ont d'autres noms, ajoute-les dans les listes
#      ou passe column_map={"energy": "ma_colonne"} au constructeur.
# --------------------------------------------------------------------------
ALIASES = {
    "model":     ["model", "modele", "modèle", "name", "nom", "llm"],
    "energy":    ["mean combined energy (wh)", "energy_wh", "wh", "energie_wh", "energy", "wh_per_request", "wh_req"],
    "water":     ["mean combined water (site & source, ml)", "water_ml", "eau_ml", "water", "eau", "ml"],
    "co2":       ["mean combined carbon (gco2e)", "co2_g", "gco2e", "co2e_g", "co2", "carbon_g", "carbone_g"],
    "mmlu":      ["mmlu-pro (reasoning & knowledge)", "mmlu", "mmlu_score", "score_mmlu"],
    "tier":      ["tier", "niveau", "complexity", "complexite", "complexité"],
    "use_cases": ["use_cases", "taches", "tâches", "tasks", "usage", "use_case"],
}

# Colonnes de score utilisees pour deriver le niveau si MMLU est vide ou absent
SCORE_FALLBACKS = ["Artificial Analysis Intelligence Index", "GPQA Diamond (Scientific Reasoning)",
                   "LiveCodeBench (Coding)", "Chatbot Arena"]

UNITS = {"energy": "Wh", "water": "mL", "co2": "gCO2e"}

# Mots-cles -> niveau de complexite (repris de la matrice du PDF)
TIER_KEYWORDS = {
    3: ["math", "raisonnement", "logique", "juridique", "droit", "demonstration", "preuve"],
    2: ["code", "rag", "traduction", "traduire", "resume long", "q&a", "question reponse", "redaction"],
    1: ["classification", "classer", "extraction", "extraire", "correction", "corriger", "resume court"],
}


def _strip(s: str) -> str:
    import unicodedata
    return "".join(c for c in unicodedata.normalize("NFD", str(s))
                   if unicodedata.category(c) != "Mn").lower()


def count_tokens(text: str) -> int:
    """tiktoken si dispo, sinon estimation (~1.3 token / mot)."""
    try:
        import tiktoken
        return len(tiktoken.get_encoding("cl100k_base").encode(text))
    except Exception:
        return int(len(text.split()) * 1.3)


class EcoRAG:
    # ----------------------------------------------------------------------
    # Initialisation & lien avec le dataset
    # ----------------------------------------------------------------------
    def __init__(self, csv_path: str, qa_path: Optional[str] = None,
                 column_map: Optional[dict] = None,
                 extra_cols: Optional[list] = None,
                 raw_df: Optional[pd.DataFrame] = None,
                 tier_bins: Optional[tuple] = None):
        """
        Gros dataset (ex. 59 921 lignes x 76 colonnes) :
          - self.raw = dataset complet (non modifie)
          - self.df  = table de reference AGREGEE par modele, limitee aux colonnes utiles
                       (model, tier, mmlu, energy, water, co2, use_cases + extra_cols).
        C'est self.df qui est indexe par le RAG : pas de split train/test necessaire.
        """
        if raw_df is None:
            # sep=None + engine python : detecte automatiquement , ou ;
            raw_df = self._read_table(csv_path).dropna(how="all")
        # tier_bins=None -> 3 niveaux de taille egale (terciles) sur la meilleure colonne de score.
        # tier_bins=(65, 78) -> seuils fixes (<65 N1, 65-78 N2, >78 N3).
        self.tier_bins = tier_bins
        self.tier_source = None
        self.raw = raw_df
        self.df = self.raw
        self.cols = self._map_columns(column_map or {})
        self.extra_cols = [c for c in (extra_cols or []) if c in self.raw.columns]
        self.df = self._aggregate(self.raw)

        # Corpus RAG : une ligne de la table de reference = un document texte
        self.docs = [self._row_to_text(r) for _, r in self.df.iterrows()]
        self.vec = TfidfVectorizer(strip_accents="unicode", lowercase=True,
                                   ngram_range=(1, 2), sublinear_tf=True)
        self.mat = self.vec.fit_transform(self.docs)

        # Couche FAQ (optionnelle) : questions pre-calculees
        self.qa = None
        if qa_path:
            self.load_qa(qa_path)

    @staticmethod
    def _read_table(path: str) -> pd.DataFrame:
        """Lecture robuste : separateur choisi sur la 1ere ligne (tabulation, ; , |),
        car une virgule dans un nom de colonne trompe le detecteur automatique."""
        for enc in ("utf-8", "latin-1"):
            try:
                with open(path, encoding=enc) as f:
                    header = f.readline()
                sep = max(["\t", ";", ",", "|"], key=header.count)
                return pd.read_csv(path, sep=sep, encoding=enc, low_memory=False)
            except UnicodeDecodeError:
                continue
        raise ValueError("Encodage du fichier non reconnu")

    def _map_columns(self, forced: dict) -> dict:
        lower = {_strip(c): c for c in self.df.columns}
        mapping = dict(forced)
        for key, names in ALIASES.items():
            if key in mapping:
                continue
            for n in names:
                if _strip(n) in lower:
                    mapping[key] = lower[_strip(n)]
                    break
        if "model" not in mapping:      # fallback : 1ere colonne texte
            mapping["model"] = self.df.columns[0]
        return mapping
    
    @staticmethod
    def _to_num(col: pd.Series) -> pd.Series:
        """Convertit en nombres, y compris les textes du type '87%' ou '0,85'."""
        txt = (col.astype(str).str.replace("%", "", regex=False)
               .str.replace(",", ".", regex=False).str.strip())
        return pd.to_numeric(txt, errors="coerce")

    def _aggregate(self, raw: pd.DataFrame) -> pd.DataFrame:
        """Reduit 76 colonnes / N lignes -> 1 ligne par modele, colonnes utiles seulement.
        Si le dataset n'a pas de colonne 'niveau', elle est derivee du meilleur score disponible."""
        c = self.cols
        fallbacks = [x for x in SCORE_FALLBACKS if x in raw.columns]
        keep = [c[k] for k in ALIASES if k in c and c[k] in raw.columns] + self.extra_cols + fallbacks
        if c.get("score") in raw.columns:
            keep.append(c["score"])
        keep = list(dict.fromkeys(keep))
        df = raw[keep].copy()
        numeric = [c[k] for k in ("energy", "water", "co2", "mmlu") if k in c and c[k] in df.columns]
        numeric += [x for x in fallbacks + [c.get("score")] if x in df.columns]
        numeric = list(dict.fromkeys(numeric))
        for col in numeric:
            df[col] = self._to_num(df[col])
        if "mmlu" in c and c["mmlu"] in df.columns and df[c["mmlu"]].max() <= 1.0:
            df[c["mmlu"]] = df[c["mmlu"]] * 100          # echelle 0-1 -> 0-100
        m = c["model"]
        agg = {col: ("mean" if col in numeric else "first") for col in keep if col != m}
        out = df.groupby(m, as_index=False).agg(agg)

        if "tier" not in c or c["tier"] not in out.columns:
            cands = ([c["score"]] if "score" in c else []) + ([c["mmlu"]] if "mmlu" in c else []) + fallbacks
            cands = [x for x in dict.fromkeys(cands) if x in out.columns and out[x].notna().sum() > 0]
            # d'abord les colonnes assez remplies (>= 50 % des modeles), puis les autres
            cands = ([x for x in cands if out[x].notna().sum() >= 0.5 * len(out)]
                     + [x for x in cands if out[x].notna().sum() < 0.5 * len(out)])
            labels = ["Niveau 1", "Niveau 2", "Niveau 3"]
            tier = pd.Series([None] * len(out), index=out.index, dtype=object)
            for col in cands:        # chaque colonne comble les modeles encore sans niveau
                sc = out[col]
                if self.tier_bins:
                    lo, hi = self.tier_bins
                    t = pd.cut(sc, [float("-inf"), lo, hi, float("inf")], labels=labels)
                else:
                    t = pd.qcut(sc.rank(method="first"), 3, labels=labels)
                tier = tier.fillna(t.astype(object))
            if cands:
                out["tier"] = tier
                c["tier"], c["score"] = "tier", cands[0]
                self.tier_source = cands[0]
        return out

    def evaluate_retrieval(self, test_size: float = 0.2, k: int = 3, seed: int = 42) -> dict:
        """Split train/test (uniquement pour MESURER le RAG) : on indexe 80 % des lignes,
        puis on verifie que le modele d'une ligne de test est retrouve dans le top-k."""
        test = self.raw.sample(frac=test_size, random_state=seed)
        train = self.raw.drop(test.index)
        tmp = EcoRAG("", column_map=self.cols, extra_cols=self.extra_cols, raw_df=train,
                       tier_bins=self.tier_bins)
        m = self.cols["model"]
        models = [x for x in test[m].dropna().unique() if x in set(tmp.df[m])]
        hits = 0
        for name in models:
            res = tmp.retrieve(f"consommation energie {name}", k=k)
            hits += any(h["data"][m] == name for h in res)
        return {"n_test_models": len(models), f"hit@{k}": hits / max(len(models), 1),
                "train_rows": len(train), "test_rows": len(test)}

    def _row_to_text(self, row: pd.Series) -> str:
        # On indexe TOUTES les colonnes : "colonne: valeur"
        return " | ".join(f"{c}: {row[c]}" for c in self.df.columns if pd.notna(row[c]))

    # ----------------------------------------------------------------------
    # 2. FAQ Q/R
    # ----------------------------------------------------------------------
    def load_qa(self, qa_path: str) -> None:
        self.qa = pd.read_csv(qa_path)
        self.qa_vec = TfidfVectorizer(strip_accents="unicode", lowercase=True,
                                      ngram_range=(1, 2), sublinear_tf=True)
        self.qa_mat = self.qa_vec.fit_transform(self.qa["question"].astype(str))

    def match_qa(self, question: str, threshold: float = 0.55) -> Optional[dict]:
        if self.qa is None:
            return None
        sims = linear_kernel(self.qa_vec.transform([question]), self.qa_mat).ravel()
        i = int(sims.argmax())
        if sims[i] >= threshold:
            r = self.qa.iloc[i]
            return {"question": r["question"], "answer": r["answer"],
                    "score": float(sims[i]), "category": r.get("category", "")}
        return None

    def build_qa(self, out_csv: str = "qa_knowledge_base.csv") -> pd.DataFrame:
        """Genere automatiquement la base Q/R depuis le dataset."""
        c, m = self.cols, self.cols["model"]
        rows = []

        def add(cat, q, a, src=""):
            rows.append({"category": cat, "question": q, "answer": a, "source": src})

        for _, r in self.df.iterrows():
            name = r[m]
            for key, label in (("energy", "l'energie"), ("water", "l'eau"), ("co2", "le carbone")):
                if key in c and pd.notna(r[c[key]]):
                    add("mesure", f"Quelle est la consommation de {label} de {name} par requete ?",
                        f"{name} : {r[c[key]]:g} {UNITS[key]} par requete.", name)
            if "tier" in c and pd.notna(r[c["tier"]]):
                extra = f" Taches : {r[c['use_cases']]}." if "use_cases" in c and pd.notna(r[c["use_cases"]]) else ""
                add("usage", f"Pour quel niveau de complexite utiliser {name} ?",
                    f"{name} correspond au {r[c['tier']]}.{extra}", name)
            if "mmlu" in c and pd.notna(r[c["mmlu"]]):
                add("qualite", f"Quel est le score MMLU de {name} ?",
                    f"{name} : MMLU = {r[c['mmlu']]:g}.", name)

        if "energy" in c:
            lo = self.df.loc[self.df[c["energy"]].idxmin()]
            hi = self.df.loc[self.df[c["energy"]].idxmax()]
            add("comparaison", "Quel est le modele le plus sobre en energie ?",
                f"{lo[m]} ({lo[c['energy']]:g} Wh par requete).", "global")
            add("comparaison", "Quel est le modele le plus gourmand en energie ?",
                f"{hi[m]} ({hi[c['energy']]:g} Wh par requete).", "global")
            ratio = hi[c["energy"]] / max(lo[c["energy"]], 1e-9)
            add("comparaison", "Quel est l'ecart de consommation entre le plus sobre et le plus gourmand ?",
                f"{hi[m]} consomme environ {ratio:.0f}x plus que {lo[m]}.", "global")
        if "tier" in c and "energy" in c:
            for t, g in self.df.groupby(c["tier"]):
                best = g.loc[g[c["energy"]].idxmin()]
                add("recommandation", f"Quel modele recommander pour le {t} ?",
                    f"{best[m]} : le plus sobre du {t} ({best[c['energy']]:g} Wh).", str(t))

        qa = pd.DataFrame(rows)
        qa.to_csv(out_csv, index=False)
        self.load_qa(out_csv)
        return qa

    # ----------------------------------------------------------------------
    # 3. RAG : recuperation top-k
    # ----------------------------------------------------------------------
    def retrieve(self, question: str, k: int = 3, min_score: float = 0.02) -> list[dict]:
        sims = linear_kernel(self.vec.transform([question]), self.mat).ravel()
        idx = sims.argsort()[::-1][:k]
        return [{"row": int(i), "score": float(sims[i]), "text": self.docs[i],
                 "data": self.df.iloc[i].to_dict()} for i in idx if sims[i] >= min_score]

    def _superlative(self, question: str) -> Optional[dict]:
        """Questions 'le plus sobre / gourmand' : TF-IDF est mauvais en numerique,
        on trie donc directement le dataset."""
        if "energy" not in self.cols:
            return None
        q = _strip(question)
        asc = any(w in q for w in ("plus sobre", "moins consomm", "moins d'energie", "moins gourmand", "minimum"))
        desc = any(w in q for w in ("plus gourmand", "plus consomm", "plus d'energie", "maximum"))
        if not (asc or desc):
            return None
        df = self.df
        t = re.search(r"(?:niveau|tier)\s*([123])", q)
        if t and "tier" in self.cols:
            sub = df[df[self.cols["tier"]].astype(str).str.contains(t.group(1))]
            df = sub if len(sub) else df
        e = self.cols["energy"]
        i = df[e].idxmin() if asc else df[e].idxmax()
        return {"row": int(i), "score": 1.0, "text": self.docs[i], "data": self.df.loc[i].to_dict()}

    def build_context(self, hits: list[dict]) -> str:
        return "\n".join(f"[{n + 1}] {h['text']}" for n, h in enumerate(hits))

    # ----------------------------------------------------------------------
    # 4. Routage par defaut (si Personne 1 n'a pas encore livre evaluate_and_route)
    # ----------------------------------------------------------------------
    def default_route(self, question: str) -> dict:
        q = _strip(question)
        tier = 1
        for t in (3, 2, 1):
            if any(_strip(k) in q for k in TIER_KEYWORDS[t]):
                tier = t
                break
        df = self.df
        if "tier" in self.cols:
            sub = df[df[self.cols["tier"]].astype(str).str.contains(str(tier))]
            df = sub if len(sub) else df
        if "energy" in self.cols:
            row = df.loc[df[self.cols["energy"]].idxmin()]
        else:
            row = df.iloc[0]
        return {"tier": tier, "model": row[self.cols["model"]],
                "justification": f"Niveau {tier} detecte -> modele le plus sobre de ce niveau."}

    def impact_of(self, model: str) -> dict:
        row = self.df[self.df[self.cols["model"]] == model]
        if row.empty:
            return {}
        r = row.iloc[0]
        return {k: float(r[self.cols[k]]) for k in UNITS if k in self.cols and pd.notna(r[self.cols[k]])}

    def baseline_impact(self) -> dict:
        """Reference realiste : impact median des modeles de Niveau 3 (grands modeles)."""
        if "energy" not in self.cols:
            return {}
        df = self.df
        if "tier" in self.cols:
            top = df[df[self.cols["tier"]] == "Niveau 3"]
            df = top if len(top) else df
        med = df[[self.cols[k] for k in UNITS if k in self.cols]].median()
        return {"model": "Médiane des modèles de Niveau 3",
                **{k: float(med[self.cols[k]]) for k in UNITS if k in self.cols}}
    # ----------------------------------------------------------------------
    # 5. Pipeline complet
    # ----------------------------------------------------------------------
    def answer(self, question: str, k: int = 3,
               compress_fn: Optional[Callable[[str], object]] = None,
               route_fn: Optional[Callable[[str], dict]] = None,
               llm_fn: Optional[Callable[[str, str], str]] = None,
               extra_context: str = "") -> dict:
        """
        compress_fn(prompt)  -> str ou dict {"compressed_prompt": ...}   (Personne 2)
        route_fn(question)   -> dict {"model": ..., "justification": ...} (Personne 1)
        llm_fn(model,prompt) -> str  (litellm / ton LLM) ; sinon reponse extractive
        """
        # [1] FAQ
        has_tier = re.search(r"(?:niveau|tier)\s*[123]", _strip(question))
        faq = None if (has_tier or extra_context) else self.match_qa(question)
        if faq:
            return {"mode": "faq", "answer": faq["answer"], "faq": faq}

        # [2] RAG
        hits = self.retrieve(question, k)
        sup = self._superlative(question)
        if sup:
            hits = [sup]
        context = self.build_context(hits)
        prompt = (f"Contexte :\n{context}\n{extra_context}\n\nQuestion : {question}\n"
                  f"Reponds uniquement a partir du contexte.")

        # [3] Compression
        tokens_before = count_tokens(prompt)
        final_prompt = prompt
        if compress_fn:
            out = compress_fn(prompt)
            final_prompt = out.get("compressed_prompt", prompt) if isinstance(out, dict) else str(out)
        tokens_after = count_tokens(final_prompt)

        # [4] Routage
        route = (route_fn or self.default_route)(question)
        model = route.get("model", "")

        # [5] Reponse
        if llm_fn:
            text = llm_fn(model, final_prompt)
        else:
            text = self._extractive_answer(hits or self._model_hit(model))
            if not hits and model:
                text = f"Modele recommande pour cette tache : {model}\n" + text

        saved = 1 - tokens_after / max(tokens_before, 1)
        impact, base = self.impact_of(model), self.baseline_impact()
        gain = (1 - impact["energy"] / base["energy"]) if impact.get("energy") and base.get("energy") else None
        return {
            "mode": "rag", "answer": text, "sources": hits, "route": route,
            "tokens": {"before": tokens_before, "after": tokens_after, "saved_pct": round(100 * saved, 1)},
            "impact": impact, "baseline": base,
            "energy_saved_pct": round(100 * gain, 1) if gain is not None else None,
        }

    def _model_hit(self, model: str) -> list[dict]:
        idx = self.df.index[self.df[self.cols["model"]] == model]
        return [{"row": int(i), "score": 1.0, "text": self.docs[i], "data": self.df.loc[i].to_dict()}
                for i in idx[:1]]

    def _extractive_answer(self, hits: list[dict]) -> str:
        if not hits:
            return "Aucune information pertinente trouvee dans le dataset."
        c, lines = self.cols, []
        for h in hits[:3]:
            d, parts = h["data"], []
            for key in ("energy", "water", "co2"):
                if key in c and pd.notna(d.get(c[key])):
                    parts.append(f"{d[c[key]]:g} {UNITS[key]}")
            extra = f" ({c['tier'] and d.get(c['tier'])})" if "tier" in c else ""
            lines.append(f"- {d[c['model']]}{extra} : " + ", ".join(parts))
        return "D'apres le dataset :\n" + "\n".join(lines)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--qa", help="base Q/R existante")
    ap.add_argument("--build-qa", help="genere la base Q/R vers ce fichier")
    ap.add_argument("--ask")
    ap.add_argument("--eval", action="store_true", help="evalue la recuperation (split 80/20)")
    a = ap.parse_args()

    rag = EcoRAG(a.csv, qa_path=a.qa)
    if a.eval:
        print(rag.evaluate_retrieval())
    if a.build_qa:
        print(f"{len(rag.build_qa(a.build_qa))} paires Q/R ecrites dans {a.build_qa}")
    if a.ask:
        res = rag.answer(a.ask)
        print(res["answer"])
        if res["mode"] == "rag":
            print("\nRoutage :", res["route"])
            print("Tokens  :", res["tokens"])
            print("Gain energie vs modele de reference :", res["energy_saved_pct"], "%")
