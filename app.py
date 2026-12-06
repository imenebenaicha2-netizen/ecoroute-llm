"""EcoRoute-LLM & GreenPrompt Optimizer - Interface Streamlit (Personne 3).

Lancer : streamlit run app.py
Dépendances : streamlit, plotly, pandas
"""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------------
# 1. Intégration backend (étape 4) : décommenter quand P1 et P2 livrent
# ---------------------------------------------------------------
try:
    from decision_engine import evaluate_and_route  # Personne 1
    from prompt_compressor import compress_prompt   # Personne 2
    BACKEND = True
except ImportError:
    BACKEND = False


def mock_route(profile, task):
    """Contrat attendu de evaluate_and_route(profile, task) -> dict."""
    levels = {
        "Faible": ("Nano / Micro (<8B)", "Llama-3-8B", 0.08),
        "Moyen": ("MoE / Compact", "Mixtral-8x7B", 0.22),
        "Élevé": ("Large (70B+)", "Llama-3-70B", 1.20),
    }
    gamme, modele, wh = levels[profile["complexite"]]
    return {
        "gamme": gamme,
        "modele": modele,
        "energie_wh": wh,
        "eau_ml": wh * 2.2,
        "carbone_g": wh * 0.33,
        "justification": f"Tâche « {task} » : un modèle {gamme} suffit au niveau {profile['complexite']}.",
    }


def mock_compress(prompt):
    """Contrat attendu de compress_prompt(prompt) -> dict."""
    words = prompt.split()
    kept = words[: max(1, int(len(words) * 0.5))]
    return {
        "texte": " ".join(kept),
        "tokens_avant": len(words),
        "tokens_apres": len(kept),
    }


route_fn = evaluate_and_route if BACKEND else mock_route
compress_fn = compress_prompt if BACKEND else mock_compress

# Référence : GPT-4 100 % (valeurs du plan, à remplacer par celles de P1)
BASELINE = {"energie_wh": 1.25, "eau_ml": 2.80, "carbone_g": 0.42}

# ---------------------------------------------------------------
# 2. Mise en page
# ---------------------------------------------------------------
st.set_page_config(page_title="EcoRoute-LLM", page_icon="🌱", layout="wide")
st.title("🌱 EcoRoute-LLM & GreenPrompt Optimizer")
st.caption("Compresser le prompt, router vers le modèle le plus sobre adapté.")

if not BACKEND:
    st.info("Mode démo : données simulées (backend non branché).")

# Barre latérale : questionnaire
with st.sidebar:
    st.header("Votre besoin")
    task = st.selectbox(
        "Type de tâche",
        ["Classification / extraction", "Q&A / RAG", "Code / traduction",
         "Maths / raisonnement", "Analyse juridique"],
    )
    complexite = st.radio("Complexité", ["Faible", "Moyen", "Élevé"], index=1)
    qualite_min = st.slider("Qualité minimale (MMLU %)", 50, 90, 65)
    nb_req = st.number_input("Requêtes par jour", 1, 1_000_000, 1000, step=100)
    lancer = st.button("Optimiser", type="primary", use_container_width=True)

prompt = st.text_area(
    "Votre prompt",
    height=150,
    placeholder="Collez ici votre prompt (contexte RAG, few-shot, etc.)",
)

# ---------------------------------------------------------------
# 3. Résultats
# ---------------------------------------------------------------
if lancer:
    if not prompt.strip():
        st.warning("Saisissez un prompt pour lancer l'optimisation.")
        st.stop()

    profile = {"complexite": complexite, "qualite_min": qualite_min}
    comp = compress_fn(prompt)
    res = route_fn(profile, task)

    gain_tokens = 100 * (1 - comp["tokens_apres"] / max(comp["tokens_avant"], 1))
    gain_energie = 100 * (1 - res["energie_wh"] / BASELINE["energie_wh"])
    gain_eau = 100 * (1 - res["eau_ml"] / BASELINE["eau_ml"])
    gain_carbone = 100 * (1 - res["carbone_g"] / BASELINE["carbone_g"])

    st.subheader("Recommandation")
    st.success(f"**{res['modele']}** ({res['gamme']})")
    st.write(res["justification"])

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Tokens évités", f"{gain_tokens:.0f} %")
    c2.metric("Énergie", f"{res['energie_wh']:.2f} Wh", f"-{gain_energie:.0f} %",
              delta_color="inverse")
    c3.metric("Eau", f"{res['eau_ml']:.2f} mL", f"-{gain_eau:.0f} %",
              delta_color="inverse")
    c4.metric("Carbone", f"{res['carbone_g']:.2f} gCO2e", f"-{gain_carbone:.0f} %",
              delta_color="inverse")

    # Graphique Avant / Après
    fig = go.Figure()
    labels = ["Énergie (Wh)", "Eau (mL)", "Carbone (gCO2e)"]
    fig.add_bar(name="Référence GPT-4", x=labels, y=list(BASELINE.values()))
    fig.add_bar(name="EcoRoute",
                x=labels,
                y=[res["energie_wh"], res["eau_ml"], res["carbone_g"]])
    fig.update_layout(barmode="group", title="Avant / Après (par requête)")
    st.plotly_chart(fig, use_container_width=True)

    # Impact à l'échelle
    st.subheader(f"À l'échelle : {nb_req:,} requêtes/jour")
    econ_kwh = (BASELINE["energie_wh"] - res["energie_wh"]) * nb_req * 365 / 1000
    st.write(f"Économie d'énergie estimée : **{econ_kwh:,.0f} kWh/an**")

    with st.expander("Prompt compressé"):
        st.write(comp["texte"])
        st.caption(f"{comp['tokens_avant']} → {comp['tokens_apres']} tokens")

    # Export CSV
    df = pd.DataFrame([{
        "modele": res["modele"], "gamme": res["gamme"],
        "energie_wh": res["energie_wh"], "eau_ml": res["eau_ml"],
        "carbone_g": res["carbone_g"], "tokens_avant": comp["tokens_avant"],
        "tokens_apres": comp["tokens_apres"],
    }])
    st.download_button("Exporter le rapport (CSV)", df.to_csv(index=False),
                       "rapport_ecoroute.csv", "text/csv")
