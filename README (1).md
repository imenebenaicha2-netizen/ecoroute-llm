# EcoRoute-LLM & GreenPrompt Optimizer

Projet du hackathon **MindShift 3.0** (GDSC ENET'Com, IIT Sfax, 5-6 décembre 2026) : *IA et durabilité environnementale*.

## Problème

Les grands modèles de langage (LLM) consomment de l'énergie, de l'eau et émettent du carbone, et leur empreinte varie fortement d'un modèle à l'autre. Les utilisateurs envoient souvent des prompts longs et redondants (contextes RAG, few-shot, formules de politesse) vers le modèle le plus puissant, même quand ce n'est pas nécessaire.

## Solution : pipeline « Compress & Route »

1. **Compression du prompt** (GreenPrompt) : suppression des formules de politesse et des phrases peu liées à la question, pour réduire le nombre de tokens.
2. **Routage du modèle** (EcoRoute) : parmi les modèles du jeu de données, on choisit celui qui minimise l'impact choisi (énergie, carbone ou eau) tout en respectant une perte de qualité maximale par rapport au modèle le plus performant.
3. **Comparaison** à une référence claire : le modèle le plus performant avec le prompt d'origine.

L'interface affiche les gains en énergie, carbone et eau, un graphique à 4 stratégies (pipeline brut, compression seule, routage seul, Compress & Route), l'économie annuelle estimée selon le volume de requêtes, et un export CSV.

## Utilisateurs cibles

Développeurs, entreprises, étudiants et décideurs qui utilisent des LLM et veulent réduire leur empreinte sans sacrifier la qualité dont ils ont besoin.

## Structure du dépôt

| Fichier | Rôle |
|---|---|
| `app.py` | Interface Streamlit (questionnaire, KPI, graphiques, export) |
| `greenprompt_core.py` | Backend : compression de prompt, catalogue de modèles, routage, pipeline `optimize()` |
| `decision_engine.py` | Prototype de grille de seuils par type de tâche, profil et contrainte |
| `analyse_dataset.py`, `notebooks/` | Analyse exploratoire du jeu de données |
| `dataset/master_environmental_dataset.csv` | Jeu de données fourni par les organisateurs |
| `requirements.txt` | Dépendances Python |

## Installation et lancement

Prérequis : Python 3.12 ou 3.13.

```bash
git clone https://github.com/imenebenaicha2-netizen/ecoroute-llm.git
cd ecoroute-llm
pip install -r requirements.txt
python -m streamlit run app.py
```

L'application s'ouvre sur `http://localhost:8501`. Le fichier `master_environmental_dataset*.csv` est détecté automatiquement à la racine du projet ou dans `dataset/` (le plus gros fichier non vide est utilisé). Sinon, l'application propose de le téléverser.

## Utilisation rapide

1. Cliquer sur **Charger un exemple** (ou coller un prompt).
2. Renseigner la question (champ optionnel, il améliore la compression).
3. Régler dans la barre latérale : impact à minimiser, contrainte (sobriété, équilibré, précision), perte de qualité maximale, part du prompt conservée.
4. Cliquer sur **Optimiser**.

## Données

Le projet exploite `master_environmental_dataset.csv` : impact environnemental estimé par requête (énergie, carbone, eau) et scores de qualité de modèles commerciaux, par date, modèle et catégorie de longueur de sortie. Colonnes utilisées : `Mean Combined Energy (Wh)`, `Mean Combined Carbon (gCO2e)`, `Mean Combined Water (Site & Source, mL)`, `Artificial Analysis Intelligence Index`, `MedianTokens/s`.

## Limites

- La compression est heuristique (sélection de phrases par mots-clés) : l'indicateur de qualité affiché est lexical et ne mesure pas la qualité réelle de la réponse du LLM.
- Le jeu de données classe l'impact selon la longueur de la **sortie** générée ; le projet utilise la longueur du prompt comme approximation. Le gain de compression apparaît donc lorsque le prompt change de classe de longueur.
- Les modèles sans indice de qualité sont exclus du catalogue.
- Les gains dépendent des estimations fournies par le jeu de données.

## Pistes d'amélioration

- Compression par modèle de langage (LLMLingua).
- Intégration de la grille de seuils par type de tâche (`decision_engine.py`) dans l'interface.
- Mesure de la qualité réelle des réponses avant et après compression.

## Déclaration d'usage des données externes

Aucune donnée externe n'est utilisée : seul le jeu de données fourni par les organisateurs est exploité.

## Équipe

Amri Maha , emna khlif , hadil el haj et imene ben aicha

## Licence

MIT, voir le fichier `LICENSE`.
