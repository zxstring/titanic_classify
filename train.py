"""Titanic survival classification — single fast run."""

import json, os, re, sys, time, warnings
from pathlib import Path

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import (RandomizedSearchCV, StratifiedKFold,
                                     cross_val_score, train_test_split)
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

import config

warnings.filterwarnings("ignore")

SEED = int(os.environ.get("SEED", config.RANDOM_STATE))
OUTPUT_DIR = Path(__file__).resolve().parent / f"output_s{SEED}"
OUTPUT_DIR.mkdir(exist_ok=True)

DATA_URL = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"


def load_and_prep():
    df = pd.read_csv(DATA_URL)

    # Drop non-predictive columns early
    df.drop(columns=["PassengerId", "Ticket", "Cabin"], inplace=True)

    # Fill missing Age with median grouped by Pclass and Sex
    df["Age"] = df.groupby(["Pclass", "Sex"])["Age"].transform(
        lambda x: x.fillna(x.median()))

    # Fill missing Embarked with mode
    df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])
    df["Fare"] = df["Fare"].fillna(df["Fare"].median())

    # ---- Feature engineering ----

    # Extract Title from Name
    df["Title"] = df["Name"].str.extract(r",\s*([A-Za-z]+)\.")
    title_map = {
        "Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs",
        "Don": "Rare", "Rev": "Rare", "Dr": "Rare", "Major": "Rare",
        "Lady": "Rare", "Sir": "Rare", "Col": "Rare", "Capt": "Rare",
        "Countess": "Rare", "Jonkheer": "Rare",
    }
    df["Title"] = df["Title"].replace(title_map)
    # Titles with < 10 occurrences → Rare
    rare_titles = df["Title"].value_counts()[df["Title"].value_counts() < 10].index
    df.loc[df["Title"].isin(rare_titles), "Title"] = "Rare"

    df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
    df["IsAlone"] = (df["FamilySize"] == 1).astype(int)

    # Drop originals replaced by engineered features
    df.drop(columns=["Name", "SibSp", "Parch"], inplace=True)

    # Encode Sex
    df["Sex"] = df["Sex"].map({"male": 0, "female": 1})

    # One-hot encode Embarked and Title
    df = pd.get_dummies(df, columns=["Embarked"], drop_first=True)
    df = pd.get_dummies(df, columns=["Title"], drop_first=True)

    # Split
    y = df["Survived"].values
    X = df.drop(columns=["Survived"])
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE, random_state=SEED, stratify=y)

    # Scale numerical features
    num_cols = ["Age", "Fare", "FamilySize"]
    scaler = StandardScaler()
    X_train[num_cols] = scaler.fit_transform(X_train[num_cols])
    X_test[num_cols] = scaler.transform(X_test[num_cols])

    return X_train, X_test, y_train, y_test, X.columns.tolist()


def build(name):
    if name == "LogisticRegression":
        return LogisticRegression(class_weight="balanced", max_iter=2000, random_state=SEED)
    if name == "SVC":
        return SVC(class_weight="balanced", random_state=SEED)
    if name == "DecisionTree":
        return DecisionTreeClassifier(class_weight="balanced", random_state=SEED)
    if name == "RandomForest":
        return RandomForestClassifier(class_weight="balanced", random_state=SEED)
    if name == "XGBoost":
        neg, pos = None, None  # computed at fit-time from training labels
        return XGBClassifier(random_state=SEED, tree_method="hist", device="cpu",
                             verbosity=0, eval_metric="logloss")
    if name == "LightGBM":
        return LGBMClassifier(random_state=SEED, device="cpu", verbose=-1,
                              class_weight="balanced")


def tune(name, Xt, yt, Xe, ye):
    t0 = time.perf_counter()
    cv = StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=SEED)
    est = build(name)

    # Compute scale_pos_weight for XGBoost from training data
    if name == "XGBoost":
        n_neg = (yt == 0).sum()
        n_pos = (yt == 1).sum()
        est.set_params(scale_pos_weight=n_neg / n_pos)

    search = RandomizedSearchCV(
        est, config.MODEL_PARAMS[name][0], n_iter=config.MODEL_PARAMS[name][1],
        cv=cv, scoring="roc_auc", n_jobs=1, random_state=SEED)
    search.fit(Xt, yt)

    best = search.best_estimator_
    dt = time.perf_counter() - t0

    if name == "SVC":
        y_score = best.decision_function(Xe)
    else:
        y_score = best.predict_proba(Xe)[:, 1]
    y_pred = best.predict(Xe)

    auc = roc_auc_score(ye, y_score)
    acc = accuracy_score(ye, y_pred)
    prec = precision_score(ye, y_pred)
    rec = recall_score(ye, y_pred)
    f1 = f1_score(ye, y_pred)

    cv_scores = cross_val_score(best, Xt, yt, cv=cv, scoring="roc_auc")

    return {
        "model": name, "auc": round(auc, 4), "accuracy": round(acc, 4),
        "precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4),
        "cv_auc": round(cv_scores.mean(), 4), "seed": SEED,
        "time_s": round(dt, 1), "best_params": json.dumps(search.best_params_, default=str),
    }


def main():
    print(f"SEED={SEED}")
    Xt, Xe, yt, ye, feature_names = load_and_prep()
    print(f"Train={Xt.shape[0]}  Test={Xe.shape[0]}  Features={Xt.shape[1]}")

    results = []
    for m in ["LogisticRegression", "SVC", "DecisionTree", "RandomForest", "XGBoost", "LightGBM"]:
        r = tune(m, Xt, yt, Xe, ye)
        results.append(r)
        print(f"  {r['model']:>20s}  AUC={r['auc']:.4f}  Acc={r['accuracy']:.4f}  F1={r['f1']:.4f}  {r['time_s']:.0f}s")

    df_out = pd.DataFrame(results).drop(columns=["best_params"])
    df_out.sort_values("auc", ascending=False).to_csv(OUTPUT_DIR / "results.csv", index=False)

    best = max(results, key=lambda r: r["auc"])
    print(f"\nBest: {best['model']}  AUC={best['auc']:.4f}  Acc={best['accuracy']:.4f}  F1={best['f1']:.4f}")

    # Check AUC threshold from demand.md
    over_threshold = [r for r in results if r["auc"] > 0.8]
    print(f"Models with AUC > 0.8: {len(over_threshold)}/{len(results)}")
    for r in over_threshold:
        print(f"  {r['model']} AUC={r['auc']:.4f}")


if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parent)
    main()
