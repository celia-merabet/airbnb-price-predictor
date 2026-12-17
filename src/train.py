"""Sélection sur validation, évaluation finale sur un test indépendant."""
from pathlib import Path
import json, time, argparse
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from src.preprocessing import ROOT, FEATURES, TARGET, NUM, CAT, preprocessor, prepare, load_clean
SEED = 42

def scores(y, pred):
    return {"mae": float(mean_absolute_error(y,pred)), "rmse": float(np.sqrt(mean_squared_error(y,pred))),
            "r2": float(r2_score(y,pred))}

def candidates():
    return {
        "Baseline médiane": Pipeline([("prep", preprocessor(simple=True)), ("model", DummyRegressor(strategy="median"))]),
        "Linéaire simple": Pipeline([("prep", preprocessor(simple=True)), ("model", LinearRegression())]),
        "Linéaire multiple": Pipeline([("prep", preprocessor()), ("model", LinearRegression())]),
        "Random Forest": Pipeline([("prep", preprocessor(dense=False)),
                                    ("model", RandomForestRegressor(n_estimators=90, max_depth=17, min_samples_leaf=8,
                                                                   max_features=.8, n_jobs=2, random_state=SEED))]),
        "Gradient Boosting": Pipeline([("prep", preprocessor(dense=True)),
                                       ("model", HistGradientBoostingRegressor(max_iter=180, learning_rate=.08,
                                                                             max_leaf_nodes=31, l2_regularization=1,
                                                                             random_state=SEED))])
    }

def split(df):
    # L'identifiant anonymisé est utilisé seulement pour la séparation, jamais comme feature.
    splitter = GroupShuffleSplit(n_splits=1, test_size=.2, random_state=SEED)
    a, b = next(splitter.split(df,groups=df.listing_group))
    trainval, test = df.iloc[a], df.iloc[b]
    splitter = GroupShuffleSplit(n_splits=1, test_size=.25, random_state=SEED)
    a, b = next(splitter.split(trainval,groups=trainval.listing_group))
    train, val = trainval.iloc[a], trainval.iloc[b]
    return train, val, test

def predict_nonnegative(model, x):
    return np.maximum(0, model.predict(x))

def train(df):
    trainset, val, test = split(df)
    results, fitted = [], {}
    for name, model in candidates().items():
        start = time.perf_counter()
        model.fit(trainset[FEATURES], trainset[TARGET])
        metrics = scores(val[TARGET], predict_nonnegative(model,val[FEATURES]))
        results.append({"model":name, **metrics, "seconds":round(time.perf_counter()-start,2)})
        fitted[name] = model
        print(name, metrics, flush=True)
    leaderboard = pd.DataFrame(results).sort_values("mae")
    best_name = leaderboard.iloc[0].model
    best = fitted[best_name]
    trainval = pd.concat([trainset,val])
    best.fit(trainval[FEATURES],trainval[TARGET])
    prediction = predict_nonnegative(best,test[FEATURES])
    eval_df = test[["city","room_type","price"]].copy()
    eval_df["prediction"] = prediction
    eval_df["error"] = eval_df.prediction - eval_df.price
    city_scores = {city: {"n":len(group), **scores(group.price, group.prediction)} for city,group in eval_df.groupby("city")}
    options = {city: {c: sorted(group[c].dropna().unique().tolist()) for c in CAT if c != "city"}
               for city,group in trainval.groupby("city")}
    limits = {c: [float(trainval[c].min()), float(trainval[c].max())] for c in NUM}
    bundle = {"model":best,"features":FEATURES,"model_name":best_name,"options":options,"limits":limits,
              "sklearn_version":sklearn.__version__}
    metrics = {"model":best_name,"n_total":len(df),"n_train":len(trainset),"n_validation":len(val),"n_test":len(test),
               "validation":leaderboard.to_dict("records"),"test":scores(test.price,prediction),"by_city":city_scores,
               "sklearn_version":sklearn.__version__,"seed":SEED,"split_method":"GroupShuffleSplit par identifiant de logement"}
    (ROOT/"models").mkdir(exist_ok=True)
    (ROOT/"reports").mkdir(exist_ok=True)
    joblib.dump(bundle, ROOT/"models/best_model.joblib", compress=3)
    (ROOT/"reports/metrics.json").write_text(json.dumps(metrics,ensure_ascii=False,indent=2))
    leaderboard.to_csv(ROOT/"reports/model_comparison.csv",index=False)
    eval_df.to_csv(ROOT/"reports/test_predictions.csv.gz",index=False)
    print("Test final :",metrics["test"],flush=True)
    return metrics

if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--prepare",action="store_true",help="Recréer les données nettoyées depuis les fichiers bruts")
    args=p.parse_args()
    train(prepare() if args.prepare else load_clean())
