"""EcoRoute-LLM & GreenPrompt Optimizer - Interface Streamlit (Personne 3).

Branchée sur le backend réel : greenprompt_core.py (Catalog, optimize).
Lancer : python -m streamlit run app.py
Le fichier master_environmental_dataset*.csv doit être dans le dossier
du projet (ou dans dataset/). Sinon, l'app propose de le téléverser.
"""
import glob
import os
import tempfile

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from greenprompt_core import Catalog, optimize

st.set_page_config(page_title="EcoRoute-LLM", page_icon="🌱", layout="wide")

HERE = os.path.dirname(os.path.abspath(__file__))

OBJECTIVES = {
    "Énergie (Wh)": ("energy", "energy_wh", "Wh"),
    "Carbone (gCO2e)": ("carbon", "carbon_g", "gCO2e"),
    "Eau (mL)": ("water", "water_ml", "mL"),
}
# Contrainte du questionnaire -> perte de qualité maximale acceptée (%)
CONTRAINTES = {
    "Sobriété maximale": 30,
    "Équilibré": 20,
    "Précision élevée": 8,
}
EXEMPLE = (
    "Bonjour, merci de bien vouloir répondre à ma question en utilisant les documents ci-dessous.\n"
    "Document 1. La quantization réduit la précision des poids d'un modèle, de 16 bits à 4 bits.\n"
    "La quantization diminue la mémoire nécessaire et l'énergie à l'inférence.\n"
    "L'entreprise a été fondée en 1998 et son siège se trouve à Lyon.\n"
    "Document 2. Le routage de modèles envoie les requêtes simples vers un petit modèle.\n"
    "Les requêtes complexes vont vers un grand modèle, ce qui réduit l'énergie moyenne.\n"
    "Le restaurant du personnel propose un menu végétarien le jeudi.\n"
    "Question : comment réduire l'énergie consommée par un LLM à l'inférence ?"
)


# ---------------------------------------------------------------
# Données
# ---------------------------------------------------------------
def trouver_csv():
    """Cherche le CSV du hackathon dans le dossier du projet."""
    for pattern in ("master_environmental_dataset*.csv",
                    os.path.join("dataset", "master_environmental_dataset*.csv"),
                    os.path.join("dataset", "*.csv")):
        found = glob.glob(os.path.join(HERE, pattern))
        if found:
            return found[0]
    return None


@st.cache_resource(show_spinner="Chargement du jeu de données...")
def charger_catalogue(path: str) -> Catalog:
    return Catalog(path)


def get_catalog():
    path = trouver_csv()
    if path is None:
        st.warning("Jeu de données introuvable. Téléversez "
                   "`master_environmental_dataset...csv` ci-dessous.")
        up = st.file_uploader("CSV du hackathon", type="csv")
        if up is None:
            st.stop()
        tmp = os.path.join(tempfile.gettempdir(), "ecoroute_dataset.csv")
        with open(tmp, "wb") as f:
            f.write(up.getbuffer())
        path = tmp
    try:
        return charger_catalogue(path)
    except Exception as e:  # colonnes manquantes, fichier corrompu...
        st.error(f"Impossible de charger le jeu de données : {e}")
        st.stop()


# ---------------------------------------------------------------
# Mise en page
# ---------------------------------------------------------------
st.title("🌱 EcoRoute-LLM & GreenPrompt Optimizer")
st.caption("Compresser le prompt, puis router vers le modèle le plus sobre "
           "qui respecte la qualité demandée.")

catalog = get_catalog()

with st.sidebar:
    st.header("Votre besoin")
    objectif_label = st.selectbox(
        "Impact à minimiser", list(OBJECTIVES),
        help="Critère utilisé pour choisir le modèle le plus sobre.")
    contrainte = st.radio(
        "Contrainte", list(CONTRAINTES), index=1,
        help="Plus la précision exigée est haute, moins on accepte de perte de qualité.")
    perte_max = st.slider(
        "Perte de qualité maximale (%)", 0, 50, CONTRAINTES[contrainte],
        key=f"perte_{contrainte}",
        help="Écart autorisé avec le modèle le plus performant.")
    ratio = st.slider(
        "Part du prompt conservée", 0.3, 1.0, 0.6, 0.05,
        help="0,6 = on vise 40 % de tokens en moins.")
    vitesse = st.number_input(
        "Débit minimal (tokens/s, 0 = aucun)", 0, 1000, 0, step=10)
    nb_req = st.number_input("Requêtes par jour", 1, 10_000_000, 1000, step=100)

tab_opt, tab_methodo = st.tabs(["Optimiser", "Méthodologie"])

with tab_opt:
    c_a, c_b = st.columns([3, 1])
    with c_a:
        prompt = st.text_area(
            "Votre prompt", height=200, key="prompt",
            placeholder="Collez ici votre prompt (contexte RAG, few-shot, etc.)")
    with c_b:
        if st.button("Charger un exemple"):
            st.session_state["prompt"] = EXEMPLE
            st.rerun()
    query = st.text_input(
        "Votre question (optionnel)",
        help="Aide la compression à garder les phrases pertinentes.")
    lancer = st.button("Optimiser", type="primary")

    if lancer:
        if not prompt.strip():
            st.warning("Saisissez un prompt pour lancer l'optimisation.")
            st.stop()

        obj, col, unite = OBJECTIVES[objectif_label]
        try:
            res = optimize(catalog, prompt, query=query or None,
                           target_ratio=ratio, max_quality_loss_pct=perte_max,
                           objective=obj,
                           min_tokens_per_s=vitesse or None)
        except Exception as e:
            st.error(f"Erreur pendant l'optimisation : {e}")
            st.stop()

        comp, base, opt = res["compression"], res["baseline"], res["optimized"]
        comp_only, sav = res["compression_only"], res["savings_vs_baseline"]
        if not (base and opt and sav):
            st.error("Aucun modèle disponible pour cette longueur de prompt.")
            st.stop()

        # Routage seul : modèle recommandé, prompt non compressé
        rec_avant = catalog.recommend(res["length_before"], perte_max, obj,
                                      baseline_model=base["model"],
                                      min_tokens_per_s=vitesse or None)
        route_only = catalog.impact(rec_avant, res["length_before"]) if rec_avant else None

        # --- Recommandation ---
        st.subheader("Recommandation")
        if opt["model"] == base["model"]:
            st.info(f"Aucun modèle plus sobre ne respecte votre contrainte : "
                    f"**{opt['model']}** reste le meilleur choix.")
        else:
            st.success(f"**{opt['model']}** au lieu de **{base['model']}** "
                       f"(référence = modèle le plus performant).")
        st.write(f"Qualité perdue : **{sav['quality_loss_pct']} %** "
                 f"(limite : {perte_max} %). "
                 f"Longueur du prompt : {res['length_before']} → {res['length_after']}.")

        # --- KPI ---
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Tokens évités", f"{comp['reduction_pct']:.0f} %",
                  f"{comp['tokens_saved']} tokens")
        k2.metric("Énergie", f"{opt['energy_wh']:.3f} Wh",
                  f"-{sav['energy_pct']:.0f} %", delta_color="inverse")
        k3.metric("Carbone", f"{opt['carbon_g']:.3f} gCO2e",
                  f"-{sav['carbon_pct']:.0f} %", delta_color="inverse")
        k4.metric("Eau", f"{opt['water_ml']:.2f} mL",
                  f"-{sav['water_pct']:.0f} %", delta_color="inverse")
        k5.metric("Qualité", f"{opt['quality']:.1f}",
                  f"-{sav['quality_loss_pct']:.0f} %", delta_color="inverse")

        # --- Graphique 4 stratégies ---
        strategies = [("Pipeline brut", base), ("Compression seule", comp_only),
                      ("Routage seul", route_only), ("Compress & Route", opt)]
        strategies = [(n, d) for n, d in strategies if d]
        fig = go.Figure(go.Bar(
            x=[n for n, _ in strategies],
            y=[d[col] for _, d in strategies],
            text=[f"{d[col]:.3f}" for _, d in strategies],
            textposition="outside",
            marker_color=["#888", "#2a9d8f", "#1d4e89", "#06d6a0"][:len(strategies)],
        ))
        fig.update_layout(title=f"{objectif_label} par requête selon la stratégie",
                          yaxis_title=unite, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

        # --- Échelle ---
        st.subheader(f"À l'échelle : {nb_req:,} requêtes par jour")
        e1, e2, e3 = st.columns(3)
        e1.metric("Énergie économisée", f"{sav['energy_wh'] * nb_req * 365 / 1000:,.1f} kWh/an")
        e2.metric("Carbone économisé", f"{sav['carbon_g'] * nb_req * 365 / 1000:,.1f} kgCO2e/an")
        e3.metric("Eau économisée", f"{sav['water_ml'] * nb_req * 365 / 1000:,.1f} L/an")

        # --- Détails ---
        with st.expander("Prompt compressé"):
            st.text(comp["compressed_text"])
            qp = comp["quality_proxy"]
            st.caption(f"{comp['tokens_original']} → {comp['tokens_compressed']} tokens · "
                       f"similarité {qp['cosine_similarity']} · "
                       f"termes clés conservés {qp['key_terms_kept_pct']} % "
                       "(indicateur lexical, pas la qualité réelle de la réponse)")

        df = pd.DataFrame([
            {"stratégie": n, "modèle": d["model"], "énergie_Wh": d["energy_wh"],
             "carbone_gCO2e": d["carbon_g"], "eau_mL": d["water_ml"],
             "qualité": d["quality"]} for n, d in strategies])
        st.dataframe(df, use_container_width=True, hide_index=True)
        st.download_button("Exporter le rapport (CSV)", df.to_csv(index=False),
                           "rapport_ecoroute.csv", "text/csv")

with tab_methodo:
    st.markdown("""
**Pipeline « Compress & Route »**

1. **Compression** : suppression des formules de politesse et des phrases peu
   pertinentes (`greenprompt_core.compress_prompt`). Les tokens sont comptés avec `tiktoken`.
2. **Routage** : parmi les modèles du jeu de données, on garde ceux dont la qualité
   (*Artificial Analysis Intelligence Index*) perd au plus X % par rapport au meilleur,
   puis on choisit celui qui minimise l'impact choisi.
3. **Comparaison** : référence = modèle le plus performant avec le prompt d'origine.

**Données** : `master_environmental_dataset.csv` (impact moyen « Combined » par requête,
agrégé par modèle et classe de longueur).

**Limites** : l'indicateur de qualité du prompt compressé est lexical ; les modèles sans
indice de qualité sont exclus ; les gains dépendent des estimations du jeu de données.
""")
