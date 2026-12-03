"""Dashboard : score d'un client et simulation d'une campagne de rétention."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.campaign import profit_curve, simulate
from src.customer_options import INTERNET_DEPENDENT, LABELS, OPTIONS
from src.model_trainer import reference_profits
from src.predictor import ChurnPredictor

st.set_page_config(page_title="Churn télécoms", page_icon="📡", layout="wide")


@st.cache_resource
def load_predictor():
    return ChurnPredictor(ROOT / "models")


@st.cache_data
def load_scores():
    return pd.read_csv(ROOT / "models" / "test_scores.csv")


predictor = load_predictor()
card = predictor.card
assumptions = card["assumptions"]

# ---------------------------------------------------------------- barre latérale
st.sidebar.header("Hypothèses de campagne")
ltv = st.sidebar.slider("Valeur vie client (LTV, €)", 50, 1000, int(assumptions["ltv"]), step=10)
success = st.sidebar.slider("Taux de succès de la rétention", 0.05, 0.90,
                            float(assumptions["success_rate"]), step=0.05)
cost = st.sidebar.slider("Coût d'un contact (€)", 1, 100, int(assumptions["cost_per_contact"]))
threshold = cost / (success * ltv)
st.sidebar.metric("Seuil de rentabilité", f"{threshold:.2f}")
st.sidebar.caption(
    "Un client est contacté si sa probabilité de départ dépasse coût / (succès x LTV). "
    "Ces trois valeurs sont des hypothèses reprises du projet, pas des mesures."
)
if threshold >= 1:
    st.sidebar.warning("Avec ces hypothèses, aucun contact n'est rentable.")

st.title("Prédiction de churn client - Télécoms")
tab_client, tab_campaign, tab_model = st.tabs(["Évaluer un client", "Simuler une campagne", "À propos du modèle"])

# ---------------------------------------------------------------- onglet 1
with tab_client:
    st.subheader("Profil du client")
    record = {}
    c1, c2, c3 = st.columns(3)

    with c1:
        record["tenure"] = st.slider(LABELS["tenure"], 0, 72, 12, key="tenure")
        record["Contract"] = st.selectbox(LABELS["Contract"], OPTIONS["Contract"], key="Contract")
        record["PaymentMethod"] = st.selectbox(LABELS["PaymentMethod"], OPTIONS["PaymentMethod"], key="PaymentMethod")
        record["PaperlessBilling"] = st.selectbox(LABELS["PaperlessBilling"], OPTIONS["PaperlessBilling"], key="PaperlessBilling")
        record["SeniorCitizen"] = st.radio(LABELS["SeniorCitizen"], OPTIONS["SeniorCitizen"], horizontal=True,
                                           format_func=lambda v: "Oui" if v else "Non", key="SeniorCitizen")
    with c2:
        record["Partner"] = st.selectbox(LABELS["Partner"], OPTIONS["Partner"], key="Partner")
        record["Dependents"] = st.selectbox(LABELS["Dependents"], OPTIONS["Dependents"], key="Dependents")
        record["PhoneService"] = st.selectbox(LABELS["PhoneService"], OPTIONS["PhoneService"], key="PhoneService")
        if record["PhoneService"] == "No":
            record["MultipleLines"] = "No phone service"
            st.caption("Plusieurs lignes : sans objet (pas de téléphone).")
        else:
            record["MultipleLines"] = st.selectbox(LABELS["MultipleLines"], ["Yes", "No"], key="MultipleLines")
        record["InternetService"] = st.selectbox(LABELS["InternetService"], OPTIONS["InternetService"], key="InternetService")
    with c3:
        if record["InternetService"] == "No":
            for name in INTERNET_DEPENDENT:
                record[name] = "No internet service"
            st.caption("Options internet : sans objet (pas d'abonnement internet).")
        else:
            for name in INTERNET_DEPENDENT:
                record[name] = st.selectbox(LABELS[name], ["Yes", "No"], key=name)

    result = predictor.predict(record, top_k=5)
    proba = result["churn_probability"]
    contact = proba >= threshold
    net_value = proba * success * ltv - cost

    st.divider()
    g1, g2 = st.columns([1, 1])
    with g1:
        gauge = go.Figure(go.Indicator(
            mode="gauge+number", value=proba * 100, number={"suffix": " %"},
            title={"text": "Probabilité de départ"},
            gauge={"axis": {"range": [0, 100]},
                   "bar": {"color": "#C44E52" if contact else "#4C72B0"},
                   "threshold": {"line": {"color": "black", "width": 3}, "thickness": 0.8,
                                 "value": min(threshold, 1) * 100}},
        ))
        gauge.update_layout(height=300, margin=dict(t=60, b=10, l=30, r=30))
        st.plotly_chart(gauge, width="stretch")
        st.caption("Le trait noir marque le seuil de rentabilité.")
    with g2:
        if contact:
            st.error("Décision : **contacter ce client** (campagne de rétention).")
        else:
            st.success("Décision : **ne pas contacter** ce client.")
        st.metric("Gain espéré du contact", f"{net_value:,.0f} €".replace(",", " "))
        st.caption("Probabilité x taux de succès x LTV - coût du contact. Positif au-dessus du seuil.")

    st.subheader("Raisons principales")
    drivers = result["top_drivers"]
    bars = go.Figure(go.Bar(
        x=[d["contribution"] for d in drivers][::-1],
        y=[f"{LABELS[d['feature']]} = {d['value']}" for d in drivers][::-1],
        orientation="h",
        marker_color=["#C44E52" if d["contribution"] > 0 else "#4C72B0" for d in drivers][::-1],
    ))
    bars.update_layout(height=300, margin=dict(t=10, b=10), xaxis_title="Contribution au score (log-odds)")
    st.plotly_chart(bars, width="stretch")
    st.caption(
        "Rouge : augmente le risque. Bleu : le réduit. Une contribution de +0,5 multiplie les cotes de départ "
        "par 1,65. Ce sont des associations observées dans les données, pas des causes."
    )

# ---------------------------------------------------------------- onglet 2
with tab_campaign:
    scores = load_scores()
    y_s, p_s = scores["churn"].to_numpy(), scores["churn_probability"].to_numpy()
    st.subheader("Campagne simulée sur les clients du jeu de test")
    st.caption(f"{len(scores)} clients non utilisés pour entraîner le modèle évalué. "
               "Le seuil proposé est le seuil de rentabilité arrondi au centième. "
               "Le gain dépend des trois hypothèses de la barre latérale.")

    thr_default = float(min(max(round(threshold, 2), 0.05), 0.95))
    thr_user = st.slider("Seuil de décision", 0.05, 0.95, thr_default, 0.01, key=f"thr_{thr_default:.3f}")
    sim = simulate(y_s, p_s, thr_user, ltv, success, cost)
    refs = reference_profits(y_s, ltv, success, cost)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Clients contactés", f"{sim['contacted']}")
    m2.metric("Rappel", f"{sim['recall']:.0%}")
    m3.metric("Précision", f"{sim['precision']:.0%}")
    m4.metric("Gain net", f"{sim['gain']:,.0f} €".replace(",", " "))
    m5, m6, m7 = st.columns(3)
    m5.metric("ROI de la campagne", "n/a" if np.isnan(sim["roi"]) else f"{sim['roi']:.0%}")
    m6.metric("Part du gain maximal", "n/a" if np.isnan(sim["share_of_max"]) else f"{sim['share_of_max']:.0%}")
    m7.metric("Contacter tout le monde", f"{refs['tout le monde']:,.0f} €".replace(",", " "))

    curve = profit_curve(y_s, p_s, ltv, success, cost)
    fig = go.Figure(go.Scatter(x=curve["threshold"], y=curve["gain"], mode="lines", name="Gain net"))
    fig.add_vline(x=thr_user, line_dash="dash", annotation_text="seuil choisi")
    fig.add_vline(x=min(threshold, 1), line_color="black", annotation_text="seuil de rentabilité",
                  annotation_position="bottom right")
    fig.add_hline(y=0, line_color="grey")
    fig.add_hline(y=refs["modèle parfait"], line_dash="dot", annotation_text="modèle parfait")
    fig.update_layout(height=380, xaxis_title="Seuil de décision", yaxis_title="Gain net (€)",
                      margin=dict(t=20, b=10))
    st.plotly_chart(fig, width="stretch")
    st.caption(
        "Le « modèle parfait » ne contacterait que les vrais futurs partants : c'est un maximum théorique. "
        "Une courbe plate autour du seuil de rentabilité signifie que le choix exact du seuil change peu le gain."
    )

# ---------------------------------------------------------------- onglet 3
with tab_model:
    st.subheader("Modèle en production")
    test = card["test"]
    a, b, c = st.columns(3)
    a.metric("PR-AUC (validation croisée)", f"{card['cv_pr_auc']:.3f}")
    b.metric("PR-AUC (test)", f"{test['pr_auc']:.3f}")
    c.metric("ROC-AUC (test)", f"{test['roc_auc']:.3f}")
    st.write(f"**Modèle** : {card['model']} sur {len(card['input_columns'])} variables. "
             f"Au seuil de rentabilité d'origine, rappel {test['recall_at_threshold']:.0%} "
             f"et précision {test['precision_at_threshold']:.0%} sur le test.")
    st.write("**Variables** : " + ", ".join(card["input_columns"]))
    st.markdown(
        """
**Limites**
- Le jeu de données est un instantané : le modèle repère les clients à risque, sans horizon de 3 mois.
- Le gain et le ROI reposent sur des hypothèses (LTV, taux de succès, coût de contact), pas sur des mesures.
- Le taux de succès est supposé identique pour tous les clients.
- Les raisons affichées sont des associations, pas des causes.
- La variable `SeniorCitizen` est sensible : son usage réel demanderait une validation de conformité.
- Le modèle n'est pas surveillé : aucune détection de dérive.
"""
    )
