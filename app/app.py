"""Interface de prédiction Streamlit."""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.predict import load_model, predict_price

st.set_page_config(page_title="Nuit juste | Estimation Airbnb",page_icon="🏡",layout="wide")
st.markdown("""
<style>
.block-container {max-width: 1150px; padding-top: 2rem;}
.stButton button, .stFormSubmitButton button {border-radius:8px; min-height:46px;}
.hero {padding: 25px 28px; background:#102a31; color:#fff; border-radius:16px; margin-bottom:22px;}
.hero h1 {margin:0; color:#fff; font-size:2.4rem;}
.hero p {margin:8px 0 0; color:#c8e7e4;}
.result {padding:22px; background:#e4f3ef; color:#12362f; border-radius:14px;}
.result strong {font-size:2.8rem; color:#087c64;}
</style>
<div class="hero"><h1>Nuit juste</h1><p>Estimation du coût d'une nuit Airbnb à Bordeaux, Lyon, Paris et au Pays Basque, par Machine Learning.</p></div>
""",unsafe_allow_html=True)

@st.cache_resource
def model():
    return load_model()

@st.cache_data
def report():
    return json.loads((ROOT/"reports/metrics.json").read_text())

@st.cache_data
def property_options():
    d=pd.read_csv(ROOT/"data/processed/listings_clean.csv.gz",usecols=["city","room_type","property_type"])
    return d.groupby(["city","room_type"]).property_type.apply(lambda x:sorted(x.dropna().unique())).to_dict()

try:
    bundle, metrics = model(), report()
    if set(bundle["options"]) != {"Bordeaux","Lyon","Paris","Pays Basque"}:
        raise ValueError("Ancien modèle Paris/Lyon : réentraîner avec python -m src.train")
except Exception as error:
    st.error("Le modèle ou les métriques sont absents/incompatibles. Lancez python -m src.train depuis la racine du projet.")
    st.caption(str(error))
    st.stop()

st.sidebar.header("Nuit juste")
page = st.sidebar.radio("Navigation",["Estimer un prix","Performances du modèle","Données et méthode"])
st.sidebar.caption("Projet pédagogique indépendant d'Airbnb · Inside Airbnb, archives de décembre 2025 à décembre 2026")

if page == "Estimer un prix":
    left,right=st.columns([1.45,1])
    with left:
        st.subheader("Votre logement")
        city=st.selectbox("Ville",list(bundle["options"]))
        opts=bundle["options"][city]
        room=st.selectbox("Type de location",opts["room_type"],format_func=lambda x:{"Entire home/apt":"Logement entier","Private room":"Chambre privée","Shared room":"Chambre partagée","Hotel room":"Chambre d'hôtel"}.get(x,x))
        properties=property_options().get((city,room),opts["property_type"])
        properties=[p for p in properties if p in opts["property_type"]] or opts["property_type"]
        with st.form("estimate"):
            a,b=st.columns(2)
            with a:
                neighborhood=st.selectbox("Quartier / arrondissement",opts["neighbourhood_cleansed"])
                prop=st.selectbox("Type de bien",properties,index=properties.index("Entire rental unit") if "Entire rental unit" in properties else 0)
                guests=st.number_input("Voyageurs",1,16,2)
                bedrooms=st.number_input("Chambres",0,20,1)
            with b:
                beds=st.number_input("Lits",0,30,1)
                baths=st.number_input("Salles de bain",0.0,20.0,1.0,step=.5)
                nights=st.number_input("Séjour minimum (nuits)",1,365,2)
                reviews=st.number_input("Nombre d'avis (0 si nouveau logement)",0,10000,0)
                rating=st.number_input("Note / 5 (0 si aucune note)",0.0,5.0,0.0,step=.1)
            submitted=st.form_submit_button("Estimer le prix",type="primary",width="stretch")
    with right:
        st.subheader("Estimation")
        if submitted:
            values={"city":city,"neighbourhood_cleansed":neighborhood,"room_type":room,"property_type":prop,
                    "accommodates":guests,"bedrooms":bedrooms,"beds":beds,"bathrooms":baths,
                    "minimum_nights":nights,"number_of_reviews":reviews,"review_scores_rating":rating if rating>0 and reviews>0 else np.nan}
            st.session_state["last_estimate"]=(predict_price(bundle,values),city,guests)
        if "last_estimate" in st.session_state:
            val,estimated_city,estimated_guests=st.session_state["last_estimate"]
            st.markdown(f'<div class="result">Coût estimé par nuit<br><strong>{val:,.0f} €</strong><br>{estimated_city}, {estimated_guests} voyageur(s)</div>',unsafe_allow_html=True)
            st.caption("Dernier calcul : cliquez sur Estimer le prix après toute modification.")
            if val<20 or val>1000: st.warning("Prédiction hors du périmètre d'entraînement (20–1 000 €). À interpréter avec prudence.")
            st.metric("Erreur absolue moyenne du modèle (test)",f'{metrics["test"]["mae"]:.1f} €')
            st.info("L'erreur moyenne est un indicateur global, pas un intervalle de confiance individuel.")
        else:
            st.info("Renseignez le logement et cliquez sur Estimer le prix.")
        st.caption("Ce montant représente un prix par nuit du prochain séjour disponible, frais inclus selon la source. Il ne garantit ni le revenu du propriétaire ni le prix d'une réservation future.")
elif page == "Performances du modèle":
    st.subheader(f'Modèle retenu : {metrics["model"]}')
    a,b,c=st.columns(3)
    a.metric("MAE test",f'{metrics["test"]["mae"]:.2f} €')
    b.metric("RMSE test",f'{metrics["test"]["rmse"]:.2f} €')
    c.metric("R² test",f'{metrics["test"]["r2"]:.3f}')
    st.caption(f'{metrics["n_test"]:,} annonces dans le test indépendant.')
    st.subheader("Comparaison sur validation (MAE, en euros)")
    comparison=pd.DataFrame(metrics["validation"]).set_index("model")
    st.bar_chart(comparison["mae"],horizontal=True)
    st.dataframe(comparison[["mae","rmse","r2"]].round(3),width="stretch")
    st.subheader("Performance par ville sur le test")
    st.dataframe(pd.DataFrame(metrics["by_city"]).T.round(3),width="stretch")
    st.image(str(ROOT/"reports/figures/actual_vs_predicted.png"),caption="Valeurs réelles contre prédictions sur test")
else:
    st.subheader("Données d'entraînement")
    st.markdown("Source : [Inside Airbnb](https://insideairbnb.com/get-the-data/), 20 archives publiques couvrant quatre destinations, de décembre 2025 à décembre 2026. L'entraînement utilise les dates depuis mars 2026 pour conserver une cible comparable. \nPrix en devise locale : l'export affiche le symbole dollar, mais les annonces françaises sont en euros.")
    audit=json.loads((ROOT/"reports/cleaning.json").read_text())
    st.dataframe(pd.DataFrame(audit).T,width="stretch")
    st.image(str(ROOT/"reports/figures/price_distribution.png"))
    st.markdown("**Méthode :** suppression des identifiants en double, exclusion des prix absents et hors 20–1 000 €, puis imputation et encodage appris sur l'entraînement. Séparation 60/20/20 environ par groupes de logements (pas de même annonce entre jeux). Sélection sur MAE de validation puis réentraînement et test final.")
    st.warning("Limites : beaucoup de prix absents, déséquilibre entre destinations, pas de variable de saison ou d'événement, prix de séjour et non revenu net. Les résultats ne prouvent pas de causalité.")
