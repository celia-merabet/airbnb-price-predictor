"""Nettoyage déterministe, puis préparation apprise uniquement dans le pipeline."""
from pathlib import Path
import json
import hashlib
from src.download import CITIES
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

def clean_file(path, city, snapshot_date):
    cols = ["id", "price", "bathrooms_text", "price_quote_price_per_night"] + [c for c in FEATURES if c != "city"]
    raw = pd.read_csv(path, usecols=lambda c: c in cols, low_memory=False)
    required = {"id", "price", "accommodates", "room_type", "property_type", "neighbourhood_cleansed"}
    if not required.issubset(raw.columns):
        raise ValueError(f"{path}: colonnes absentes {required - set(raw.columns)}. Utiliser listings.csv.gz détaillé.")
    initial = len(raw)
    df = raw.drop_duplicates(subset="id").copy()
    duplicates = initial - len(df)
    df["city"] = city
    df["snapshot_date"] = snapshot_date
    df["listing_group"] = df.id.map(lambda x: hashlib.sha256(str(x).encode()).hexdigest()[:24])
    price_definition = "next_stay_with_fees" if "price_quote_price_per_night" in raw.columns else "search_result_legacy"
    df["price_definition"] = price_definition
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
              "price_outside_scope": outside, "invalid_capacity": unusable, "clean_rows": len(df), "price_definition": price_definition}
    return df[FEATURES + [TARGET, "snapshot_date", "listing_group", "price_definition"]], report

def prepare():
    rows, audit = [], {}
    records = json.loads((ROOT / "sources_disponibles.json").read_text())
    for item in records:
        city, slug, date = item["city"], item["slug"], item["date"]
        path = ROOT / "data/raw" / slug / date / "listings.csv.gz"
        if not path.exists():
            raise FileNotFoundError(f"Archive absente : {path}. Lancer python -m src.download.")
        data, stats = clean_file(path, city, date)
        audit[f"{city} / {date}"] = stats
        rows.append(data)
    df = pd.concat(rows, ignore_index=True)
    df = df.drop_duplicates(subset=["listing_group", "snapshot_date"]).copy()
    folder = ROOT / "data/processed"
    folder.mkdir(parents=True, exist_ok=True)
    # Conserver TOUTES les dates, mais ne pas mélanger deux cibles différentes pour le ML.
    df.to_csv(folder / "listings_all_dates.csv.gz", index=False, compression={"method":"gzip", "mtime":0})
    current = df[df.price_definition == "next_stay_with_fees"].copy()
    if set(current.city) != set(CITIES.values()):
        raise ValueError("Le jeu d'entraînement ne couvre pas les quatre destinations.")
    current.to_csv(folder / "listings_clean.csv.gz", index=False, compression={"method":"gzip", "mtime":0})
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports/cleaning.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2))
    print("Toutes dates nettoyées :", len(df), "| Cible comparable (depuis mars 2026) :", len(current))
    return current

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
