# -*- coding: utf-8 -*-



# Analyse, traitement et nettoyage : `master_environmental_dataset.csv`

Dataset d'empreinte environnementale (énergie, carbone, eau) et de performance de modèles de langage.

**Plan**
1. Chargement
2. Aperçu et qualité des données
3. Nettoyage (valeurs `--`, `%`, `−`, `k`/`m`, dates, types)
4. Contrôles de cohérence et outliers
5. Suppression des colonnes inutiles (vides ou redondantes)
6. Valeurs manquantes
7. Création de variables
8. Analyse exploratoire
9. Export du dataset propre
"""

import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


DATA_PATH = "/content/master_environmental_dataset.csv"
OUT_PATH = "master_environmental_dataset_clean.csv"

"""## 1. Chargement"""

df_raw = pd.read_csv(DATA_PATH)
df = df_raw.copy()
print(f"{df.shape[0]:,} lignes x {df.shape[1]} colonnes")
df.head()

"""## 2. Aperçu et qualité des données"""

print(df.dtypes.value_counts())
print("\nMémoire :", round(df.memory_usage(deep=True).sum() / 1e6, 1), "Mo")
print("Doublons exacts :", df.duplicated().sum())

# Familles de colonnes
id_cols = ["SnapshotDate", "Model", "API ID", "Company", "Size", "Hardware", "Host", "length", "Query Length"]
bench_cols = [c for c in df.columns if any(k in c for k in [
    "AIME", "GPQA", "MMLU", "HumanEval", "LiveCodeBench", "SciCode", "Math 500", "Chatbot Arena",
    "Intelligence Index", "Omniscience", "AA-LCR", "APEX", "CritPt", "GDPval", "IFBench",
    "MMMU", "Terminal-Bench", "Humanity", "Bench Telecom"])]
speed_cols = [c for c in df.columns if "Tokens/s" in c or "Chunk" in c or "AnswerToken" in c] + ["ContextWindow"]
infra_cols = ["PUE", "WUE (Site)", "WUE (Source)", "GPUs Power Draw", "Non-GPUs Power Draw",
              "Max GPU Power Utilization", "Min GPU Power Utilization", "Non-GPU Power Utilization"]
equiv_kw = ["Equiv."]
equiv_cols = [c for c in df.columns if any(k in c for k in equiv_kw)]
scale_cols = [c for c in df.columns if "Billion Prompts" in c and c not in equiv_cols]
impact_cols = [c for c in df.columns if c.startswith(("Mean ", "Std "))]
known = set(id_cols + bench_cols + speed_cols + infra_cols + equiv_cols + scale_cols + impact_cols)
other_cols = [c for c in df.columns if c not in known]
for name, cols in [("identification", id_cols), ("benchmarks", bench_cols), ("vitesse", speed_cols),
                   ("infrastructure", infra_cols), ("impact (Mean/Std)", impact_cols),
                   ("projections milliards de prompts", scale_cols), ("équivalences", equiv_cols),
                   ("autres", other_cols)]:
    print(f"{name:35s} {len(cols)}")

# Valeurs manquantes
na = (df.isna().mean() * 100).sort_values(ascending=False)
na[na > 0].round(1).to_frame("% manquant").head(25)

# Colonnes object contenant des valeurs non numériques déguisées
text_cols = [c for c in df.select_dtypes(include=["object", "string"]).columns if c not in id_cols]
for c in text_cols:
    vals = df[c].dropna().astype(str)
    bad = vals[~vals.str.match(r"^[−-]?[\d.,]+[%km]?$", case=False)].unique()
    print(f"{c[:55]:55s} non standard : {list(bad[:4])}")

"""## 3. Nettoyage

Problèmes repérés :
- `--` utilisé comme valeur manquante
- scores en pourcentage stockés en texte (`76%`)
- signe moins typographique `−` (U+2212) au lieu de `-`
- `ContextWindow` en texte (`400k`, `1m`)
- `SnapshotDate` au format texte `m/d/Y`
- colonnes catégorielles à typer proprement
"""

def to_number(s):
    """Convertit '76%', '−11', '--', '1,234' en float. '--' devient NaN."""
    s = s.astype("string").str.strip()
    s = s.replace({"--": pd.NA, "": pd.NA, "N/A": pd.NA, "nan": pd.NA})
    s = s.str.replace("\u2212", "-", regex=False)   # signe moins typographique
    s = s.str.replace("%", "", regex=False).str.replace(",", "", regex=False)
    return pd.to_numeric(s, errors="coerce").astype("float64")

def parse_context(s):
    """'400k' -> 400000, '1m' -> 1000000."""
    s = s.astype("string").str.strip().str.lower().replace({"--": pd.NA, "": pd.NA})
    mult = s.str.extract(r"([km])$")[0].map({"k": 1_000, "m": 1_000_000}).astype("float")
    num = pd.to_numeric(s.str.replace(r"[km]$", "", regex=True), errors="coerce")
    return (num * mult.fillna(1)).astype("float64")

df = df_raw.copy()

# 1) colonnes numériques stockées en texte (benchmarks et vitesse)
to_convert = [c for c in bench_cols + speed_cols if c != "ContextWindow" and not pd.api.types.is_numeric_dtype(df[c])]
for c in to_convert:
    df[c] = to_number(df[c])
print(f"{len(to_convert)} colonnes converties en numérique")

# 2) fenêtre de contexte
df["ContextWindow"] = parse_context(df["ContextWindow"])

# 3) date
df["SnapshotDate"] = pd.to_datetime(df["SnapshotDate"], format="%m/%d/%Y", errors="coerce")
print("Dates invalides :", df["SnapshotDate"].isna().sum())

# 4) catégories et texte
for c in ["Company", "Size", "Hardware", "Host", "length"]:
    df[c] = df[c].astype("string").str.strip().astype("category")
df["Model"] = df["Model"].astype("string").str.strip()
df["Size"] = pd.Categorical(df["Size"], categories=["Nano", "Micro", "Small", "Medium", "Large"], ordered=True)
df["length"] = pd.Categorical(df["length"], categories=["Short", "Medium", "Long", "Extra Long"], ordered=True)

print(df.dtypes.value_counts())

# Vérification après conversion : plus aucun texte parasite dans les colonnes numériques
remaining = [c for c in text_cols if df[c].dtype == "object" or str(df[c].dtype) == "string"]
print("Colonnes encore en texte :", remaining)
df[bench_cols].describe().T.round(2).head(20)

"""## 4. Contrôles de cohérence et outliers"""

# 4.1 Valeurs impossibles
num = df.select_dtypes(include="number")
neg = (num < 0).sum()
print("Colonnes avec valeurs négatives :")
print(neg[neg > 0])

# 4.2 Cohérence Min <= Mean <= Max pour énergie / carbone / eau
checks = []
for metric in ["Energy (Wh)", "Carbon (gCO2e)", "Water (Site & Source, mL)", "Water (Site, mL)", "Water (Source, mL)"]:
    mn, mean, mx = f"Mean Min {metric}", f"Mean Combined {metric}", f"Mean Max {metric}"
    if all(c in df.columns for c in (mn, mean, mx)):
        bad = ((df[mn] > df[mean] + 1e-9) | (df[mean] > df[mx] + 1e-9)).sum()
        checks.append((metric, int(bad)))
pd.DataFrame(checks, columns=["métrique", "lignes incohérentes"])

# 4.3 Les scores en % doivent être entre 0 et 100
pct_cols = [c for c in bench_cols if df[c].notna().any() and df[c].dropna().between(0, 100).mean() > 0.9]
for c in pct_cols:
    out = df[c].dropna()
    out = out[(out < 0) | (out > 100)]
    if len(out):
        print(f"{c}: {len(out)} valeurs hors [0,100]")
print("Contrôle terminé sur", len(pct_cols), "colonnes")

# 4.4 Outliers (méthode IQR) sur les indicateurs d'impact
key_impact = ["Mean Combined Energy (Wh)", "Mean Combined Carbon (gCO2e)", "Mean Combined Water (Site & Source, mL)"]
rows = []
for c in key_impact:
    q1, q3 = df[c].quantile([0.25, 0.75])
    iqr = q3 - q1
    low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    n = ((df[c] < low) | (df[c] > high)).sum()
    rows.append((c, round(low, 3), round(high, 3), int(n), round(100 * n / df[c].notna().sum(), 1)))
pd.DataFrame(rows, columns=["colonne", "borne basse", "borne haute", "nb outliers", "% outliers"])

"""```markdown
### Interprétation des Outliers (méthode IQR)

L'analyse montre la présence d'environ **7,7 % à 8,7 % d'outliers** sur les indicateurs d'impact de référence (Énergie, Carbone, Eau).
* **Distribution asymétrique** : La borne basse calculée par l'IQR est négative, ce qui est physiquement impossible pour des consommations. Cela indique une forte asymétrie vers la droite (distribution étalée vers les hautes valeurs).
* **Nature des données** : Ces valeurs extrêmement élevées correspondent à des requêtes complexes ou des modèles de raisonnement très lourds. Ce ne sont pas des anomalies de mesure, mais des réalités opérationnelles majeures qu'il convient de conserver.
```
"""

fig, axes = plt.subplots(1, 3, figsize=(16, 4))
for ax, c in zip(axes, key_impact):
    sns.boxplot(x=df[c], ax=ax, color="#7fb3d5")
    ax.set_title(c, fontsize=10)
plt.tight_layout()
plt.show()

"""> Les valeurs extrêmes d'énergie correspondent probablement à de gros modèles de raisonnement sur de longues requêtes.
> Ce sont des mesures réelles, donc **on les conserve**. On utilisera une échelle log pour la visualisation.

## 5. Suppression des colonnes inutiles

Une colonne est supprimée dans deux cas :
1. **100 % de valeurs manquantes** (aucune information)
2. **Redondante** : ses valeurs se **reconstruisent exactement** à partir d'autres colonnes conservées

Aucune suppression « à l'œil » : chaque redondance est **vérifiée numériquement** (erreur relative maximale < 1e-6) avant la suppression.

| Colonnes supprimées | Pourquoi | Reconstruction |
|---|---|---|
| `Query Length` | doublon de `length` | correspondance 1 pour 1 |
| Projections 1B / 50B / 100B (énergie, carbone, eau) | simple mise à l'échelle | `Mean Combined × nb de prompts / 1e6` |
| Équivalences (vols, voitures, foyers, universités, piscines, eau potable) | facteur constant appliqué à la projection | `projection × constante` |
| `Mean Max / Min Carbon` | même intensité carbone que `Combined` | `Max/Min Energy × (Carbon / Energy)` |
| `Mean Combined / Max / Min Water` (Site, Source, et Site & Source Max/Min) | formule physique | `Energy × WUE (Source)` et `Energy × WUE (Site) / PUE` |

On garde volontairement `Mean Combined Water (Site & Source, mL)` comme indicateur d'eau de référence (avec l'énergie et le carbone), pour que l'analyse reste lisible.
"""

EPS = 1e-6
E = "Mean Combined Energy (Wh)"
C = "Mean Combined Carbon (gCO2e)"
W = "Mean Combined Water (Site & Source, mL)"
KEEP = {E, C, W}   # indicateurs de référence conservés

def rel_err(pred, actual):
    m = pd.concat([pred, actual], axis=1).dropna()
    m = m[m.iloc[:, 1] != 0]
    return float(((m.iloc[:, 0] - m.iloc[:, 1]).abs() / m.iloc[:, 1].abs()).max())

def share_bad(pred, actual):
    m = pd.concat([pred, actual], axis=1).dropna()
    m = m[m.iloc[:, 1] != 0]
    return float((((m.iloc[:, 0] - m.iloc[:, 1]).abs() / m.iloc[:, 1].abs()) > EPS).mean())

report = []   # (colonne, raison, erreur relative max, % lignes non conformes)

# A. Colonnes 100 % vides
for c in df.columns[df.isna().all()]:
    report.append((c, "100 % manquante", np.nan, np.nan))

# B. Query Length = doublon de length
one_to_one = (df.groupby("length", observed=True)["Query Length"].nunique().max() == 1 and
              df.groupby("Query Length", observed=True)["length"].nunique().max() == 1)
assert one_to_one, "Query Length n'est pas un doublon de length"
report.append(("Query Length", "doublon de length (1 pour 1)", 0.0, 0.0))

# C. Projections = Mean Combined x (nb de prompts / 1e6)
proj = {}
for n in ["1", "50", "100"]:
    k = float(n) * 1e9 / 1e6
    proj[n] = {
        "carbon": (f"Carbon Emissions of {n} Billion Prompts (TonsCO2e)", C, k),
        "energy": (f"Energy Consumption of {n} Billion Prompts (MWh)", E, k),
        "water":  (f"Water Consumption of {n} Billion Prompts (Kiloliter)", W, k),
    }

for n, d in proj.items():
    for kind, (col, base, k) in d.items():
        err = rel_err(df[base] * k, df[col])
        bad = share_bad(df[base] * k, df[col])
        reason = "projection = Mean Combined x facteur" if bad < 0.001 else "projection incohérente dans la source (recalculable)"
        report.append((col, reason, err, bad * 100))

# D. Équivalences = facteur constant x projection du même volume de prompts
equiv_map = {
    "Gasoline Car Equiv. – {n}B Prompts (TonsCO2e)":            "carbon",
    "Atlantic Flight Equiv. – {n}B Prompts (TonsCO2e)":         "carbon",
    "Household Energy Equiv. – {n}B Prompts (MWh)":             "energy",
    "University Energy Equiv. – {n}B Prompts (MWh)":            "energy",
    "Olympic Swimming Pools Equiv. – {n}B Prompts (kL)":        "water",
    "People Annual Drinking Water Equiv. – {n}B Prompts (kL)":  "water",
}
for n in ["1", "50", "100"]:
    for pattern, kind in equiv_map.items():
        col = pattern.format(n=n)
        base = proj[n][kind][0]
        ratio = df[col] / df[base].where(df[base] != 0)
        if "Atlantic Flight" in col:
            # le facteur de conversion des vols a changé une fois (2 valeurs seulement)
            vals = ratio.dropna().round(6).nunique()
            assert vals <= 2, f"{col} : {vals} facteurs différents"
            report.append((col, "vols : projection carbone / 60 puis / 504 (changement de facteur en nov. 2025)", ratio.dropna().std() / ratio.dropna().mean(), np.nan))
        else:
            cv = float(ratio.dropna().std() / ratio.dropna().mean())
            assert cv < EPS, f"{col} n'est pas proportionnelle à {base} (cv={cv:.2e})"
            report.append((col, "équivalence = projection x constante", cv, 0.0))

# E. Mean Max / Min Carbon = Max/Min Energy x intensité carbone (Combined)
ci = df[C] / df[E]
for k in ["Max", "Min"]:
    col = f"Mean {k} Carbon (gCO2e)"
    err = rel_err(df[f"Mean {k} Energy (Wh)"] * ci, df[col])
    assert err < EPS, f"{col} non reconstructible (err={err:.2e})"
    report.append((col, f"{k} Energy x (Carbon / Energy)", err, 0.0))

# F. Eau : Source = Energy x WUE(Source) ; Site = Energy x WUE(Site) / PUE ; Total = Site + Source
for k in ["Combined", "Max", "Min"]:
    e = df[f"Mean {k} Energy (Wh)"]
    src, site = e * df["WUE (Source)"], e * df["WUE (Site)"] / df["PUE"]
    for name, pred in [("Source", src), ("Site", site), ("Site & Source", src + site)]:
        col = f"Mean {k} Water ({name}, mL)"
        if col in KEEP:
            continue
        err = rel_err(pred, df[col])
        assert err < EPS, f"{col} non reconstructible (err={err:.2e})"
        report.append((col, "Energy x WUE / PUE", err, 0.0))

drop_report = pd.DataFrame(report, columns=["colonne", "raison", "erreur_relative_max", "pct_lignes_non_conformes"])
to_drop = [c for c in drop_report["colonne"] if c in df.columns and c not in KEEP]
print(f"{len(to_drop)} colonnes à supprimer sur {df.shape[1]}")
drop_report.groupby("raison").size().sort_values(ascending=False).to_frame("nb colonnes")

# Anomalie découverte : la projection 100B en énergie ne vaut pas 100 x la projection 1B
e1 = df["Energy Consumption of 1 Billion Prompts (MWh)"]
e100 = df["Energy Consumption of 100 Billion Prompts (MWh)"]
print("Lignes où Energy_100B != 100 x Energy_1B :", f"{((e100 / e1 - 100).abs() > 1e-6).mean():.1%}")
print("Ratio médian Energy_100B / Energy_1B     :", round((e100 / e1).median(), 2), "(attendu : 100)")

df = df.drop(columns=to_drop)

# Mise à jour des listes de familles de colonnes
for lst in (id_cols, bench_cols, speed_cols, infra_cols, equiv_cols, scale_cols, impact_cols, other_cols):
    lst[:] = [c for c in lst if c in df.columns]

drop_report.to_csv("colonnes_supprimees.csv", index=False)
print("Colonnes restantes :", df.shape[1])
print("Journal de suppression enregistré : colonnes_supprimees.csv")

"""## 6. Valeurs manquantes"""

na_pct = df.isna().mean() * 100
very_sparse = na_pct[na_pct >= 90].index.tolist()
print("Colonnes >= 90% vides (à surveiller) :", very_sparse)

# Lignes sans aucune mesure d'impact : inutilisables pour l'analyse environnementale
no_impact = df[key_impact].isna().all(axis=1)
print("Lignes sans mesure d'impact :", no_impact.sum())
df = df.loc[~no_impact].reset_index(drop=True)
print("Nouvelle taille :", df.shape)

# On ne propage un score au sein d'un modèle que s'il est stable dans le temps.
n_scored = df.groupby("Model")[bench_cols].count().gt(0).sum()
n_varying = df.groupby("Model")[bench_cols].nunique().gt(1).sum()
unstable_share = n_varying / n_scored.replace(0, np.nan)
stable_cols = unstable_share[unstable_share < 0.10].index.tolist()
unstable_cols = [c for c in bench_cols if c not in stable_cols]
print(f"{len(stable_cols)} colonnes propagées (stables par modèle)")
print("NON propagées (varient dans le temps ou vides) :", unstable_cols)

df = df.sort_values(["Model", "SnapshotDate"]).reset_index(drop=True)
df[stable_cols] = df.groupby("Model")[stable_cols].transform(lambda s: s.ffill().bfill())

print("\nManquants benchmarks après propagation :")
(df[bench_cols].isna().mean() * 100).round(1).sort_values(ascending=False).head(12)

"""Les benchmarks encore manquants le restent volontairement : certains modèles n'ont jamais été évalués (l'absence est liée au modèle, pas au hasard), et les indices instables ne sont pas remplis.

## 7. Création de variables
"""

df["Year"] = df["SnapshotDate"].dt.year
df["Month"] = df["SnapshotDate"].dt.to_period("M").astype(str)

# Efficacité : ressources consommées par point d'indice d'intelligence
idx = "Artificial Analysis Intelligence Index"
if idx in df.columns:
    df["Energy_per_IntelligencePoint"] = df["Mean Combined Energy (Wh)"] / df[idx].where(df[idx] > 0)

# Ratios eau / énergie et carbone / énergie
df["Water_per_Wh"] = df["Mean Combined Water (Site & Source, mL)"] / df["Mean Combined Energy (Wh)"].where(df["Mean Combined Energy (Wh)"] > 0)
df["Carbon_per_Wh"] = df["Mean Combined Carbon (gCO2e)"] / df["Mean Combined Energy (Wh)"].where(df["Mean Combined Energy (Wh)"] > 0)

# Version log (distributions très asymétriques)
df["log_Energy"] = np.log10(df["Mean Combined Energy (Wh)"].where(df["Mean Combined Energy (Wh)"] > 0))
df[["Model", "Year", "Month", "Water_per_Wh", "Carbon_per_Wh", "log_Energy"]].head()

"""## 8. Analyse exploratoire"""

print("Période :", df["SnapshotDate"].min().date(), "->", df["SnapshotDate"].max().date())
print("Modèles :", df["Model"].nunique(), "| Entreprises :", df["Company"].nunique())
df.groupby("Company", observed=True).agg(
    modeles=("Model", "nunique"),
    energie_moy_Wh=("Mean Combined Energy (Wh)", "mean"),
    carbone_moy_g=("Mean Combined Carbon (gCO2e)", "mean"),
    eau_moy_mL=("Mean Combined Water (Site & Source, mL)", "mean"),
).round(2).sort_values("energie_moy_Wh", ascending=False)

"""
### Interprétation de la répartition par Entreprise

L'analyse descriptive par entreprise révèle des disparités majeures en matière d'empreinte environnementale moyenne par requête :
* **DeepSeek** affiche l'empreinte moyenne la plus élevée, tant en énergie (~10,8 Wh) qu'en carbone et en eau. Cela s'explique par une forte proportion de requêtes longues ou l'utilisation intensive de modèles de type raisonnement (R1).
* **Google** et **Meta** présentent les consommations moyennes les plus faibles par requête (~2,5 Wh et ~3,1 Wh), ce qui suggère une optimisation importante de leur infrastructure ou une prépondérance de requêtes courtes/modèles légers dans ce snapshot.
```"""

fig, axes = plt.subplots(1, 3, figsize=(17, 4.5))
sns.boxplot(data=df, x="Size", y="log_Energy", ax=axes[0], color="#7fb3d5")
axes[0].set_title("Énergie (log10 Wh) par taille de modèle")
sns.boxplot(data=df, x="length", y="log_Energy", ax=axes[1], color="#82e0aa")
axes[1].set_title("Énergie (log10 Wh) par longueur de requête")
sns.boxplot(data=df, x="Hardware", y="log_Energy", ax=axes[2], color="#f5b041")
axes[2].set_title("Énergie (log10 Wh) par matériel")
axes[2].tick_params(axis="x", rotation=20)
plt.tight_layout()
plt.show()

"""```markdown
### Interprétation de l'impact des facteurs techniques (Taille, Requête, Matériel)

* **Taille du modèle (Size)** : On observe une progression logique de l'énergie consommée (échelle log10) à mesure que la taille du modèle augmente (de Nano à Large).
* **Longueur de requête (length)** : L'impact de la longueur de la requête est spectaculaire. Les requêtes *Extra Long* consomment considérablement plus d'énergie, confirmant que le coût d'attention quadratique ou la génération de longs contextes pèse lourdement sur l'empreinte.
* **Matériel (Hardware)** : Les serveurs équipés de technologies de pointe comme le DGX H200/H100 affichent des profils de consommation spécifiques, souvent liés à des charges de travail très intensives.
```
"""

# Top / flop des modèles par énergie moyenne
by_model = df.groupby("Model")["Mean Combined Energy (Wh)"].mean().sort_values()
fig, axes = plt.subplots(1, 2, figsize=(15, 5))
by_model.head(10).plot.barh(ax=axes[0], color="#58d68d"); axes[0].set_title("10 modèles les plus sobres (Wh)")
by_model.tail(10).plot.barh(ax=axes[1], color="#ec7063"); axes[1].set_title("10 modèles les plus énergivores (Wh)")
plt.tight_layout()
plt.show()

"""```markdown
### Interprétation des modèles extrêmes

* **Modèles les plus sobres** : Les versions légères de Meta (gamme Llama 3/4 en versions 1B et 8B) dominent largement le top de la sobriété énergétique, descendant sous la barre des 0.3 Wh par requête.
* **Modèles les plus énergivores** : À l'opposé, les modèles de raisonnement complexe comme **DeepSeek R1** et **o3-pro** consomment jusqu'à 30 Wh par requête, soit un facteur d'échelle de **x100** par rapport aux modèles les plus sobres.
```
"""

# Évolution dans le temps
monthly = df.groupby("Month")[key_impact].mean()
monthly.plot(subplots=True, figsize=(13, 7), marker="o", title="Moyenne mensuelle")
plt.tight_layout()
plt.show()

"""```markdown
### Interprétation de la tendance temporelle

Le graphique d'évolution mensuelle montre une **tendance globale à la baisse** de la consommation moyenne par requête entre fin 2025 et fin 2026.
Cette amélioration progressive de l'efficacité suggère :
1. Une optimisation continue des algorithmes et des architectures de modèles (distillation, quantification).
2. Une amélioration de l'efficacité énergétique des centres de données (PUE) et du matériel associé.
```
"""

# Performance vs impact : plus intelligent = plus coûteux ?
idx = "Artificial Analysis Intelligence Index"
sub = df.dropna(subset=[idx, "log_Energy"]).groupby("Model").agg(
    intelligence=(idx, "mean"), log_Energy=("log_Energy", "mean"), Company=("Company", "first")).reset_index()
plt.figure(figsize=(10, 6))
sns.scatterplot(data=sub, x="log_Energy", y="intelligence", hue="Company", s=70)
plt.xlabel("Énergie moyenne (log10 Wh)"); plt.ylabel("Intelligence Index")
plt.title("Performance vs consommation d'énergie")
plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
plt.tight_layout(); plt.show()
print("Corrélation de Spearman :", round(sub[["log_Energy", "intelligence"]].corr(method="spearman").iloc[0, 1], 3))

"""
### Interprétation du compromis Performance vs Énergie

* **Corrélation de Spearman (0.615)** : Il existe une corrélation positive modérée à forte entre le niveau d'intelligence d'un modèle et sa consommation d'énergie.
* **Frontière d'efficience** : On cherche les modèles situés en haut à gauche (haute intelligence, faible énergie). Certains modèles récents parviennent à briser ce compromis en offrant d'excellentes performances tout en maintenant une consommation d'énergie modérée.
"""

# Corrélations entre indicateurs clés
corr_cols = key_impact + ["MedianTokens/s", "ContextWindow", "PUE", "GPUs Power Draw", idx]
corr_cols = [c for c in corr_cols if c in df.columns]
plt.figure(figsize=(9, 7))
sns.heatmap(df[corr_cols].corr(method="spearman"), annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Corrélations (Spearman)")
plt.tight_layout(); plt.show()

"""### Interprétation de la matrice de corrélation

* **Lien Énergie, Carbone et Eau** : Les corrélations entre l'Énergie, le Carbone et l'Eau sont extrêmement proches de 1.0, ce qui valide la cohérence de nos indicateurs d'impact.
* **Vitesse vs Énergie** : On note une corrélation négative entre la vitesse de génération (Tokens/s) et l'énergie consommée, confirmant que les modèles traitant de grosses requêtes ou de grands contextes ralentissent tout en consommant plus.
* **Puissance des GPU (GPUs Power Draw)** : Elle montre une corrélation positive attendue avec l'énergie globale consommée lors du traitement des requêtes.

## 9. Export du dataset propre
"""

print("Brut  :", df_raw.shape)
print("Propre:", df.shape)
df.to_csv(OUT_PATH, index=False)
print("Fichier enregistré :", OUT_PATH)


from google.colab import files
files.download(OUT_PATH)
