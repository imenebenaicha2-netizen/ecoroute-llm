"""EcoRoute-LLM & GreenPrompt Optimizer - Interface Streamlit (Personne 3).

Lancer : streamlit run app.py
Dépendances : streamlit, plotly, pandas
"""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------------------------
# 1. Chargement du backend (si présent) ou repli sur le mode démo
# ---------------------------------------------------------------------------
BACKEND = True
try:
  from decision_engine import route_request as _real_route
  from prompt_compressor import compress_prompt as _real_compress
except ImportError:
  BACKEND = False


def mock_compress(text: str) -> dict:
  tokens_avant = max(len(text.split()), 1)
  tokens_apres = max(int(round(tokens_avant * 0.5)), 1)
  coupure = max(len(text) // 2, 1)
  return {
      "prompt_compresse": text[:coupure].strip(),
      "tokens_avant": tokens_avant,
      "tokens_apres": tokens_apres,
  }


def mock_route(profile: dict, task: str) -> dict:
  complexite = profile.get("complexite", "Moyen")
  if complexite == "Faible":
    return {
        "modele": "Llama-3-8B",
        "gamme": "Nano / Micro (<8B)",
        "energie_wh": 0.08,
        "eau_ml": 0.176,
        "carbone_g": 0.0264,
    }
  if complexite == "Moyen":
    return {
        "modele": "Mistral-7B / Gemma-2-9B",
        "gamme": "Compact (7B–9B)",
        "energie_wh": 0.22,
        "eau_ml": 0.48,
        "carbone_g": 0.072,
    }
  return {
      "modele": "Mixtral-8x7B / Qwen-2.5-32B",
      "gamme": "Intermédiaire (30B–70B)",
      "energie_wh": 0.52,
      "eau_ml": 1.15,
      "carbone_g": 0.17,
  }


def compress_fn(text: str) -> dict:
  if BACKEND:
    return _real_compress(text)
  return mock_compress(text)


def route_fn(profile: dict, task: str) -> dict:
  if BACKEND:
    return _real_route(profile, task)
  return mock_route(profile, task)


# Référence : modèle lourd sans compression (100 %)
BASELINE = {"energie_wh": 1.25, "eau_ml": 2.80, "carbone_g": 0.42}

# ---------------------------------------------------------------------------
# 2. Mise en page
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="EcoRoute-LLM", page_icon="🌱", layout="wide"
)
st.title("🌱 EcoRoute-LLM & GreenPrompt Optimizer")
st.caption("Compresser le prompt, router vers le modèle le plus sobre adapté.")

if not BACKEND:
  st.info("Mode démo : données simulées (backend non branché).")

# Barre latérale : questionnaire (visible sur tous les onglets)
with st.sidebar:
  st.header("Votre besoin")
  task = st.selectbox(
      "Type de tâche",
      [
          "Classification / extraction",
          "Q&A / RAG",
          "Code / traduction",
          "Maths / raisonnement",
          "Analyse juridique",
      ],
  )
  complexite = st.radio("Complexité", ["Faible", "Moyen", "Élevé"], index=1)
  qualite_min = st.slider("Qualité minimale (MMLU %)", 50, 90, 65)
  nb_req = st.number_input("Requêtes par jour", 1, 1_000_000, 1000, step=100)
  lancer = st.button("Optimiser", type="primary", use_container_width=True)

tab_analyse, tab_methodo, tab_rag = st.tabs(
    ["📊 Analyse & Optimisation", "📘 Méthodologie", "Assistant RAG"]
)

# ---------------------------------------------------------------------------
# 3. Onglet principal : Analyse & Optimisation
# ---------------------------------------------------------------------------
with tab_analyse:
  prompt = st.text_area(
      "Votre prompt",
      height=150,
      placeholder="Collez ici votre prompt (contexte RAG, few-shot, etc.)",
  )

  if lancer:
    if not prompt.strip():
      st.warning("Saisissez un prompt pour lancer l'optimisation.")
      st.stop()

    profile = {"complexite": complexite, "qualite_min": qualite_min}
    comp = compress_fn(prompt)
    res = route_fn(profile, task)

    gain_tokens = 100 * (
        1 - comp["tokens_apres"] / max(comp["tokens_avant"], 1)
    )
    gain_energie = 100 * (1 - res["energie_wh"] / BASELINE["energie_wh"])
    gain_eau = 100 * (1 - res["eau_ml"] / BASELINE["eau_ml"])
    gain_carbone = 100 * (1 - res["carbone_g"] / BASELINE["carbone_g"])

    st.subheader("Recommandation")
    st.success(f"{res['modele']} ({res['gamme']})")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Tokens évités", f"{gain_tokens:.0f} %")
    c2.metric(
        "Énergie", f"{res['energie_wh']:.2f} Wh", f"-{gain_energie:.0f} %"
    )
    c3.metric("Eau", f"{res['eau_ml']:.2f} mL", f"-{gain_eau:.0f} %")
    c4.metric(
        "Carbone", f"{res['carbone_g']:.2f} gCO2e", f"-{gain_carbone:.0f} %"
    )

    # Graphique à 4 stratégies (par requête)
    ratio_comp = comp["tokens_apres"] / max(comp["tokens_avant"], 1)
    strategies = [
        "Référence (modèle lourd sans compression)",
        "Modèle lourd + compression",
        "Routage seul (sans compression)",
        "EcoRoute complet (routage + compression)",
    ]
    energie_4 = [
        BASELINE["energie_wh"],
        BASELINE["energie_wh"] * ratio_comp,
        res["energie_wh"],
        res["energie_wh"] * ratio_comp,
    ]
    eau_4 = [
        BASELINE["eau_ml"],
        BASELINE["eau_ml"] * ratio_comp,
        res["eau_ml"],
        res["eau_ml"] * ratio_comp,
    ]
    carbone_4 = [
        BASELINE["carbone_g"],
        BASELINE["carbone_g"] * ratio_comp,
        res["carbone_g"],
        res["carbone_g"] * ratio_comp,
    ]

    df_4 = pd.DataFrame({
        "Stratégie": strategies,
        "Énergie (Wh)": energie_4,
        "Eau (mL)": eau_4,
        "Carbone (gCO2e)": carbone_4,
    })

    st.subheader("Comparaison des 4 stratégies (par requête)")
    fig_4 = go.Figure()
    fig_4.add_trace(
        go.Bar(
            name="Énergie (Wh)", x=df_4["Stratégie"], y=df_4["Énergie (Wh)"]
        )
    )
    fig_4.add_trace(
        go.Bar(name="Eau (mL)", x=df_4["Stratégie"], y=df_4["Eau (mL)"])
    )
    fig_4.add_trace(
        go.Bar(
            name="Carbone (gCO2e)",
            x=df_4["Stratégie"],
            y=df_4["Carbone (gCO2e)"],
        )
    )
    fig_4.update_layout(barmode="group")
    st.plotly_chart(fig_4, use_container_width=True)

    # Économies mises à l'échelle (1 an = 365 jours)
    eco_wh_jour = (BASELINE["energie_wh"] - res["energie_wh"]) * nb_req
    eco_kwh_an = (eco_wh_jour * 365) / 1000
    eco_g_an = (BASELINE["carbone_g"] - res["carbone_g"]) * nb_req * 365

    st.subheader(f"À l'échelle : {nb_req:,} requêtes/jour")
    st.write(f"**Économie d'énergie estimée :** {eco_kwh_an:.0f} kWh/an")

    # Équivalences concrètes annuelles (repères indicatifs)
    recharges_tel = (eco_kwh_an * 1000) / 15  # ~15 Wh par charge complète
    km_voiture = eco_g_an / 120  # ~120 gCO2e/km en moyenne

    e1, e2 = st.columns(2)
    e1.info(
        f"📱 **Équivalence énergie :** ~{recharges_tel:,.0f} charges de"
        " smartphone / an"
    )
    e2.info(
        f"🚗 **Équivalence carbone :** ~{km_voiture:,.1f} km en voiture / an"
    )

    # Prompt compressé + export CSV
    with st.expander("Prompt compressé", expanded=True):
      st.write(comp["prompt_compresse"])
      st.caption(f"{comp['tokens_avant']} → {comp['tokens_apres']} tokens")

    df_export = pd.DataFrame([{
        "modele": res["modele"],
        "gamme": res["gamme"],
        "energie_wh": res["energie_wh"],
        "eau_ml": res["eau_ml"],
        "carbone_g": res["carbone_g"],
        "tokens_avant": comp["tokens_avant"],
        "tokens_apres": comp["tokens_apres"],
    }])
    st.download_button(
        "Exporter le rapport (CSV)",
        df_export.to_csv(index=False).encode("utf-8"),
        file_name="ecoroute_rapport.csv",
        mime="text/csv",
    )

# ---------------------------------------------------------------------------
# 4. Onglet secondaire : Méthodologie
# ---------------------------------------------------------------------------
with tab_methodo:
  st.header("Méthodologie EcoRoute-LLM & GreenPrompt")
  st.write(
      "L'application combine deux leviers de sobriété numérique pour réduire"
      " l'empreinte des requêtes LLM sans sacrifier la qualité attendue."
  )

  st.subheader("1. Compression de prompt (GreenPrompt)")
  st.markdown("""
        - **Objectif :** réduire le nombre de tokens envoyés au modèle en supprimant le bruit (formules superflues, répétitions, formulations non essentielles).
        - **Principe :** conserver l'intention technique et les contraintes utiles tout en diminuant le coût de traitement.
        """)

  st.subheader("2. Routage adaptatif vers le modèle sobre")
  st.markdown("""
        - **Critères pris en compte :** type de tâche, niveau de complexité, seuil de qualité minimale (MMLU %) et volume de requêtes.
        - **Principe :** éviter de mobiliser systématiquement un modèle massif lorsqu'un modèle plus léger répond au besoin avec une qualité suffisante.
        """)

  st.subheader("3. Estimation d'énergie, d'eau et de carbone")
  st.markdown("""
        - **Métriques suivies :** énergie (**Wh**), eau (**mL**) et émissions de carbone (**gCO₂e**) par requête, comparées à une référence et projetées à l'échelle journalière / annuelle.
        - **Transparence :** tant que le backend complet n'est pas connecté, certaines valeurs proviennent d'une simulation de démonstration.
        """)

  if not BACKEND:
    st.info(
        "Mode démo actif : les résultats chiffrés sont actuellement simulés en"
        " attendant l'intégration des modules de routage et de compression."
    )




import streamlit as st
import plotly.graph_objects as go
from rag_module import EcoRAG

from pathlib import Path

BASE = Path(__file__).parent          # le dossier où se trouve app.py
DATASET = BASE / "dataset" / "master_environmental_dataset (2).csv"
QA_FILE = BASE / "qa_knowledge_base.csv"

@st.cache_resource            # charge le dataset une seule fois, pas à chaque clic
def load_rag():
    return EcoRAG(str(DATASET), qa_path=str(QA_FILE))

rag = load_rag()
with tab_rag:
    st.header("Assistant EcoRoute")
    question = st.text_input("Posez votre question",
                            placeholder="Quel modèle pour traduire un long document ?")
    extra = st.text_area("Contexte long (optionnel)",
                        placeholder="Collez ici des documents ou un historique de conversation…")
    if question:
        res = rag.answer(question, extra_context=extra)
        st.write(res["answer"])

        if res["mode"] == "rag":
            c1, c2, c3 = st.columns(3)
            c1.metric("Modèle recommandé", res["route"]["model"])
            if res["energy_saved_pct"] is not None:
                c2.metric("Énergie économisée", f'{res["energy_saved_pct"]} %')
            c3.metric("Tokens économisés", f'{res["tokens"]["saved_pct"]} %')

            imp, base = res["impact"], res["baseline"]
            if imp and base:
                from plotly.subplots import make_subplots
                labels = {"energy": "Énergie (Wh)", "water": "Eau (mL)", "co2": "Carbone (gCO2e)"}
                keys = [k for k in labels if imp.get(k) is not None and base.get(k) is not None]
                fig = make_subplots(rows=1, cols=len(keys), subplot_titles=[labels[k] for k in keys])
                for i, k in enumerate(keys, start=1):
                    fig.add_bar(x=[res["route"]["model"], "Référence"],
                                y=[imp[k], base[k]],
                                marker_color=["#1f9e6e", "#9aa5b1"],
                                text=[f"{imp[k]:.3g}", f"{base[k]:.3g}"],
                                textposition="outside", showlegend=False, row=1, col=i)
                fig.update_yaxes(rangemode="tozero")
                fig.update_layout(title=f'Impact par requête : {res["route"]["model"]} vs {base["model"]}')
                st.plotly_chart(fig, use_container_width=True)

                
            with st.expander("Lignes du dataset utilisées"):
                for h in res["sources"]:
                    st.write(h["data"].get(rag.cols["model"]), "(score", round(h["score"], 2), ")")


from greenprompt_core import compress_prompt

res = rag.answer(
    question,
    compress_fn=lambda p: {"compressed_prompt":
        compress_prompt(p, target_ratio=0.6, query=question)["compressed_text"]},
)