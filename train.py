"""Train an Amharic news topic classifier.

Usage:
    python train.py data.csv --text-col article --label-col category

Any CSV with a text column and a label column works, e.g. the public
Amharic News Text Classification dataset (Azime & Mohammed, 2021).
"""
import argparse

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from normalize import normalize


def build_pipeline():
    features = FeatureUnion([
        # character n-grams handle Amharic's rich morphology (prefixes/suffixes)
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, sublinear_tf=True, max_features=300_000)),
        ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=200_000)),
    ])
    return Pipeline([("features", features), ("clf", LinearSVC(C=0.5, class_weight="balanced"))])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("csv")
    p.add_argument("--text-col", default="article")
    p.add_argument("--label-col", default="category")
    p.add_argument("--model-out", default="amharic_clf.joblib")
    args = p.parse_args()

    df = pd.read_csv(args.csv).dropna(subset=[args.text_col, args.label_col])
    df["clean"] = df[args.text_col].astype(str).map(normalize)
    df = df[df["clean"].str.len() > 20]
    print(df[args.label_col].value_counts(), "\n")

    X_train, X_test, y_train, y_test = train_test_split(
        df["clean"], df[args.label_col], test_size=0.2, stratify=df[args.label_col], random_state=42
    )
    model = build_pipeline().fit(X_train, y_train)
    pred = model.predict(X_test)
    print(classification_report(y_test, pred, digits=3))
    print(confusion_matrix(y_test, pred))

    joblib.dump(model, args.model_out)
    print(f"\nSaved model to {args.model_out}")


if __name__ == "__main__":
    main()
