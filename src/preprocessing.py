"""Nettoyage déterministe, puis préparation apprise uniquement dans le pipeline."""
from pathlib import Path
import json
import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
NUM = ["accommodates", "bedrooms", "beds", "bathrooms", "minimum_nights", "number_of_reviews", "review_scores_rating"]
CAT = ["city", "room_type", "property_type", "neighbourhood_cleansed"]
FEATURES = CAT + NUM
TARGET = "price"
PRICE_MIN, PRICE_MAX = 20, 1000
BOUNDS = {"accommodates": (1, 16), "bedrooms": (0, 20), "beds": (0, 30),
          "bathrooms": (0, 20), "minimum_nights": (1, 365),
          "number_of_reviews": (0, 10000), "review_scores_rating": (0, 5)}

def parse_price(series):
    return pd.to_numeric(series.astype("string").str.replace(r"[$€,\s]", "", regex=True), errors="coerce")

def clean_file(path, city):
    cols = ["id", "price", "bathrooms_text"] + [c for c in FEATURES if c != "city"]
    raw = pd.read_csv(path, usecols=lambda c: c in cols, low_memory=False)
    required = {"id", "price", "accommodates", "room_type", "property_type", "neighbourhood_cleansed"}
    if not required.issubset(raw.columns):
        raise ValueError(f"{path}: colonnes absentes {required - set(raw.columns)}. Utiliser listings.csv.gz détaillé.")
    initial = len(raw)
    df = raw.drop_duplicates(subset="id").copy()
    duplicates = initial - len(df)
    df["city"] = city
    df["price"] = parse_price(df["price"])
    missing_price = int(df.price.isna().sum())
    df = df.dropna(subset=["price"])
    outside = int((~df.price.between(PRICE_MIN, PRICE_MAX)).sum())
    df = df[df.price.between(PRICE_MIN, PRICE_MAX)].copy()
    for c in NUM:
        df[c] = pd.to_numeric(df[c], errors="coerce") if c in df else np.nan
    if "bathrooms_text" in df:
        text = df.bathrooms_text.astype("string")
        extracted = pd.to_numeric(text.str.extract(r"(\d+(?:\.\d+)?)", expand=False))
        extracted = extracted.fillna(text.str.contains("half", case=False, na=False).map({True: 0.5, False: np.nan}))
        df["bathrooms"] = df.bathrooms.fillna(extracted)
    for c, (low, high) in BOUNDS.items():
        df[c] = df[c].where(df[c].between(low, high))
    for c in CAT:
        df[c] = df[c].astype("object").where(df[c].notna(), np.nan)
    unusable = int(df.accommodates.isna().sum())
    df = df.dropna(subset=["accommodates"])
    report = {"raw_rows": initial, "duplicates": duplicates, "price_missing": missing_price,
              "price_outside_scope": outside, "invalid_capacity": unusable, "clean_rows": len(df)}
    return df[FEATURES + [TARGET]], report

def prepare():
    rows, audit = [], {}
    for city in ["Paris", "Lyon"]:
        folder = ROOT / "data/raw"
        path = folder / f"{city.lower()}.csv.gz"
        if not path.exists(): path = folder / f"{city.lower()}.csv"
        if not path.exists(): raise FileNotFoundError("Données absentes : python -m src.download")
        data, audit[city] = clean_file(path, city)
        rows.append(data)
    df = pd.concat(rows, ignore_index=True)
    (ROOT / "data/processed").mkdir(parents=True, exist_ok=True)
    df.to_csv(ROOT / "data/processed/listings_clean.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports/cleaning.json").write_text(json.dumps(audit, indent=2))
    print(json.dumps(audit, indent=2))
    return df

def load_clean():
    return pd.read_csv(ROOT / "data/processed/listings_clean.csv.gz")

def preprocessor(simple=False, dense=False):
    numeric = ["accommodates"] if simple else NUM
    steps = [("num", Pipeline([("fill", SimpleImputer(strategy="median", add_indicator=True)),
                                 ("scale", StandardScaler())]), numeric)]
    if not simple:
        steps.append(("cat", Pipeline([("fill", SimpleImputer(strategy="most_frequent")),
                                       ("encode", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                                               min_frequency=12, sparse_output=not dense))]), CAT))
    return ColumnTransformer(steps, sparse_threshold=0 if dense else 1)

if __name__ == "__main__":
    prepare()
