# Module RAG - EcoRoute-LLM (guide Q/R)

## 1. Vue d'ensemble

```
master_environmental_dataset.csv (59 921 lignes x 76 colonnes)
        |  _aggregate()  : 1 ligne par modele, colonnes utiles seulement
        v
 table de reference (quelques dizaines de lignes)
        |  TF-IDF                      |  build_qa()
        v                              v
   index RAG (retrieve)         qa_knowledge_base.csv (FAQ)

Question -> FAQ ? -> oui : reponse directe
                  -> non : RAG top-k -> compression -> routage -> reponse + impact
```

Fichiers : `rag_module.py` (code), `qa_knowledge_base.csv` (genere), `sample_environmental_dataset.csv` (exemple a remplacer par le vrai).

## 2. Lien avec ton dataset

**Q : Mon dataset n'est pas separe en train/test. Est-ce un probleme ?**
Non. Un RAG n'entraine pas de modele : il recherche dans une base. Le split n'est utile que pour *mesurer* la qualite de la recuperation : `rag.evaluate_retrieval()` indexe 80 % des lignes et teste sur les 20 % restants (resultat : `hit@3`).

**Q : 59 921 lignes x 76 colonnes, tout est indexe ?**
Non, volontairement. `_aggregate()` garde uniquement les colonnes reconnues (modele, niveau, MMLU, Wh, mL, gCO2e, taches) et fait la moyenne par modele. Pour garder d'autres colonnes : `EcoRAG(csv, extra_cols=["params_b", "latency_s"])`.

**Q : Mes colonnes n'ont pas les memes noms.**
Deux options : ajouter les noms dans `ALIASES` (haut de `rag_module.py`), ou les forcer :
```python
rag = EcoRAG("master_environmental_dataset.csv",
             column_map={"model": "nom_modele", "energy": "conso_wh_req",
                         "co2": "gco2e", "water": "eau_ml", "tier": "niveau"})
```

**Q : Une ligne du dataset = une requete mesuree, pas un modele. Ca marche ?**
Oui, c'est le cas gere : la moyenne par modele donne l'impact typique. Si tu veux separer par taille de prompt, ajoute cette colonne en `extra_cols` et change le `groupby` dans `_aggregate`.

**Q : Il n'y a pas de colonne niveau/tier.**
Cree-la avec les seuils MMLU du PDF (<65 : Niveau 1, 65-78 : Niveau 2, >78 : Niveau 3) avant d'appeler `EcoRAG`, ou laisse la Personne 1 la produire dans `decision_engine.py`.

## 3. Fonctionnement

**Q : Pourquoi TF-IDF et pas des embeddings ?**
Zero API, zero GPU, installation immediate, et la base est petite et structuree. Pour des embeddings : remplacer `TfidfVectorizer` par `sentence-transformers` dans `__init__` et `retrieve`.

**Q : Pourquoi une couche FAQ avant le RAG ?**
Les questions frequentes ("conso de Llama-3-8B ?") ont une reponse exacte pre-calculee : plus rapide, plus fiable, zero token. Seuil de similarite : `match_qa(threshold=0.55)`.

**Q : Comment gere-t-il "le plus sobre" ?**
TF-IDF ne sait pas comparer des nombres. `_superlative()` detecte "plus sobre / gourmand" et trie directement le tableau. Il comprend aussi "Niveau 1/2/3".

**Q : Qu'est-ce que la base Q/R generee ?**
`build_qa()` cree des paires par modele (energie, eau, carbone, niveau, MMLU) et des paires globales (plus sobre, plus gourmand, ecart, recommandation par niveau). Elle est agregee par modele : ~36 paires pour 6 modeles, pas 180 000.

## 4. Brancher les modules de l'equipe

```python
from rag_module import EcoRAG
from prompt_compressor import compress_prompt      # Personne 2
from decision_engine import evaluate_and_route     # Personne 1

rag = EcoRAG("master_environmental_dataset.csv")
rag.build_qa("qa_knowledge_base.csv")

res = rag.answer(
    "Quel modele pour traduire un long document ?",
    compress_fn=lambda p: compress_prompt(p),                 # str ou {"compressed_prompt": ...}
    route_fn=lambda q: evaluate_and_route(profil, q),         # dict avec la cle "model"
    llm_fn=lambda model, prompt: litellm_call(model, prompt), # optionnel
)
```

Adapte les `lambda` aux signatures reelles de tes collegues. Sans eux, le module marche seul (routage par mots-cles, reponse extractive).

**Q : Que renvoie `answer()` pour Streamlit (Personne 3) ?**
`mode` (faq/rag), `answer`, `sources`, `route`, `tokens` (avant/apres/% economise), `impact` (Wh, mL, gCO2e du modele choisi), `baseline` (modele le plus gourmand), `energy_saved_pct`. Chaque cle alimente une carte KPI ou un graphique "Avant / Apres".

## 5. Limites

- `tokens.saved_pct` vaut 0 tant qu'aucun `compress_fn` n'est branche.
- Le "gain d'energie" compare au modele le plus gourmand du dataset (hypothese de reference a annoncer au jury).
- Le jeu d'exemple a des valeurs illustratives alignees sur les ordres de grandeur du PDF, pas des mesures.
- Commandes : `--eval` (evaluation), `--build-qa fichier.csv`, `--ask "question"`.

## 6. Ton dataset reel (format Artificial Analysis / EcoLogits)

Le module reconnait automatiquement ces colonnes, sans `column_map` :

| Role | Colonne du dataset |
|---|---|
| modele | `Model` |
| energie (Wh) | `Mean Combined Energy (Wh)` |
| eau (mL) | `Mean Combined Water (Site & Source, mL)` |
| carbone (gCO2e) | `Mean Combined Carbon (gCO2e)` |
| score | `MMLU-Pro (Reasoning & Knowledge)` |

```python
rag = EcoRAG("master_environmental_dataset.csv",
             extra_cols=["Company", "Size", "Hardware", "Host",
                         "Artificial Analysis Intelligence Index",
                         "MedianTokens/s", "ContextWindow"])
```

**Q : Il n'y a pas de colonne niveau.** Elle est derivee du score MMLU-Pro : < 65 Niveau 1, 65-78 Niveau 2, > 78 Niveau 3 (`tier_bins=(65, 78)` pour changer). MMLU-Pro etant plus severe que MMLU, ajuste les seuils si la repartition est desequilibree (`rag.df["tier"].value_counts()`). Les modeles sans score MMLU-Pro n'ont pas de niveau.

**Q : Le score est entre 0 et 1.** Il est converti automatiquement en 0-100.

**Q : Pourquoi une moyenne par modele ?** Une meme ligne existe par combinaison snapshot / materiel / hebergeur / longueur de prompt. La moyenne donne l'impact typique. Pour comparer a longueur de prompt fixe, filtre avant : `EcoRAG(..., raw_df=df[df["length"] == "short"])`.

**Q : Les colonnes `Std`, `Min`, `Max`, `P25`... ?** Non utilisees par defaut. Ajoute-les via `extra_cols` pour afficher une incertitude.

**Q : Il n'y a pas de colonne "taches".** Normal : le routage par type de tache vient des mots-cles du PDF (code, traduction, maths...) dans `TIER_KEYWORDS`, pas du dataset.

**Q : Caracteres bizarres dans les en-tetes (`â€“`).** Ils n'affectent que les colonnes "equivalents" non utilisees. Le fichier est lu en UTF-8, avec repli en latin-1.
