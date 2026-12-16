"""Contrat d'inférence partagé par l'interface et les tests."""
import joblib
import pandas as pd
import numpy as np
from src.preprocessing import ROOT, FEATURES

def load_model():
    return joblib.load(ROOT / "models/best_model.joblib")

def predict_price(bundle, values):
    missing = set(FEATURES) - set(values)
    if missing:
        raise ValueError(f"Champs manquants : {sorted(missing)}")
    row = pd.DataFrame([{c: values[c] for c in FEATURES}])
    return max(0.0,float(bundle["model"].predict(row)[0]))
