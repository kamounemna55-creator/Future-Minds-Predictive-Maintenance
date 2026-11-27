import streamlit as st
import pandas as pd
import numpy as np
import joblib
import sklearn
from pathlib import Path

# Configuration de la page
st.set_page_config(
    page_title="Future Minds | Maintenance prédictive",
    page_icon="⚙️",
    layout="wide"
)

# Chargement du pipeline
@st.cache_resource
def charger_modele():
    chemin = Path(__file__).parent / "model.joblib"
    return joblib.load(chemin)

try:
    modele = charger_modele()
except Exception as e:
    st.error(f"Impossible de charger le modèle : {e}")
    st.stop()

# En-tête
st.title("⚙️ Future Minds")
st.subheader("Maintenance prédictive des machines industrielles")

st.markdown("""
Cette application utilise un arbre de décision optimisé
pour identifier les situations associées à une panne industrielle.
""")

# Barre latérale
with st.sidebar:
    st.header("À propos du projet")
    st.write("Équipe : Future Minds")
    st.write("Sujet 19 — Maintenance prédictive")
    st.write("Machine Learning — L3 GLSI")

    st.divider()

    st.header("Modèle utilisé")
    st.write("Arbre de décision optimisé")
    st.write("Dataset : AI4I 2020")
    st.write(f"Scikit-learn : {sklearn.__version__}")

    st.divider()

    st.header("Membres de l'équipe")
    st.write("• Aycha Dammak")
    st.write("• Mahdi Chtourou")
    st.write("• Emna Kammoun")
    st.write("• Nour Imen Gaamouri")
    st.write("• Edam Belakhal")

# Performances du modèle
st.header("Performances sur le jeu de test")

c1, c2, c3, c4, c5 = st.columns(5)

c1.metric("Accuracy", "94,40 %")
c2.metric("Precision", "36,75 %")
c3.metric("Recall", "89,71 %")
c4.metric("F1-score", "52,14 %")
c5.metric("ROC-AUC", "92,93 %")

st.divider()

# Saisie des paramètres
st.header("Paramètres de fonctionnement")

with st.form("prediction_form"):

    col1, col2 = st.columns(2)

    with col1:
        type_produit = st.selectbox(
            "Type de produit",
            ["L", "M", "H"]
        )

        air_temperature = st.number_input(
            "Température de l'air (K)",
            min_value=0.0,
            value=300.0,
            step=0.1
        )

        process_temperature = st.number_input(
            "Température du processus (K)",
            min_value=0.0,
            value=310.0,
            step=0.1
        )

    with col2:
        rotational_speed = st.number_input(
            "Vitesse de rotation (tr/min)",
            min_value=0,
            value=1500,
            step=10
        )

        torque = st.number_input(
            "Couple mécanique (Nm)",
            min_value=0.0,
            value=40.0,
            step=0.1
        )

        tool_wear = st.number_input(
            "Usure de l'outil (min)",
            min_value=0,
            value=100,
            step=1
        )

    submitted = st.form_submit_button(
        "Analyser la machine",
        type="primary",
        width="stretch"
    )

if submitted:

    # Calcul des caractéristiques physiques
    temperature_difference = (
        process_temperature - air_temperature
    )

    power = (
        torque * rotational_speed * 2 * np.pi / 60
    )

    st.header("Caractéristiques physiques calculées")

    a, b = st.columns(2)

    a.metric(
        "Écart de température",
        f"{temperature_difference:.2f} K"
    )

    b.metric(
        "Puissance mécanique",
        f"{power:.2f} W"
    )

    # Construction des données d'entrée
    donnees = pd.DataFrame({
        "Type": [type_produit],
        "Air temperature": [air_temperature],
        "Process temperature": [process_temperature],
        "Rotational speed": [rotational_speed],
        "Torque": [torque],
        "Tool wear": [tool_wear],
        "Temperature difference": [temperature_difference],
        "Power": [power]
    })

    # Respect de l'ordre des variables du pipeline
    donnees = donnees[list(modele.feature_names_in_)]

    # Prédiction
    prediction = modele.predict(donnees)[0]
    probabilite = modele.predict_proba(donnees)[0][1]

    st.divider()
    st.header("Résultat de la prédiction")

    if prediction == 1:
        st.warning("Panne prédite par le modèle.")
        st.write(
            "Une vérification par le responsable de "
            "maintenance est recommandée."
        )
    else:
        st.success("Absence de panne prédite.")
        st.write(
            "Ce résultat ne garantit pas l'absence "
            "de défaillance réelle."
        )

    st.metric(
        "Score estimé de panne",
        f"{probabilite:.2%}"
    )

    st.progress(float(probabilite))

    st.caption(
        "Ce score n'est pas une probabilité industrielle "
        "calibrée ni une garantie de fiabilité."
    )

    with st.expander("Afficher les données analysées"):
        st.dataframe(donnees, width="stretch")

st.divider()

# Limites du modèle
st.header("Limites et précautions")

st.markdown("""
- Le modèle est entraîné sur des données synthétiques.
- Il détecte 61 pannes sur 68 dans le jeu de test.
- Il génère 105 fausses alertes.
- Sept pannes restent non détectées.
- Le type H est faiblement représenté.
- Les performances sur des machines réelles ne sont pas validées.
- Les valeurs hors du domaine d'entraînement peuvent produire
  des prédictions peu fiables.
- Le modèle ne prédit pas la date exacte d'une panne.
- L'application ne remplace pas l'expertise humaine.
""")

st.info(
    "Cette application constitue un prototype académique "
    "d'aide à la décision."
)

st.caption(
    "Future Minds — Sujet 19 | Machine Learning 2026-2027"
)
