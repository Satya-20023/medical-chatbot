"""Train an intent classifier on symptom phrases."""

import json
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).parent
INTENTS = ROOT / "data" / "intents.json"
MODEL = ROOT / "models" / "intent.joblib"


def load_xy():
    payload = json.loads(INTENTS.read_text(encoding="utf-8"))
    texts, labels = [], []
    prefixes = ["I have ", "I'm having ", "experiencing ", ""]
    for intent in payload["intents"]:
        for pattern in intent["patterns"]:
            for prefix in prefixes:
                texts.append(f"{prefix}{pattern}".strip())
                labels.append(intent["tag"])
    return texts, labels, payload


def train() -> None:
    texts, labels, payload = load_xy()
    pipe = Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1)),
            ("clf", LogisticRegression(max_iter=500, C=2.0)),
        ]
    )
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    preds = cross_val_predict(pipe, texts, labels, cv=folds)
    acc = accuracy_score(labels, preds)
    f1 = f1_score(labels, preds, average="macro")
    pipe.fit(texts, labels)
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": pipe, "intents": payload["intents"]}, MODEL)
    print(f"Accuracy: {acc:.1%}  Macro F1: {f1:.1%}")


if __name__ == "__main__":
    train()
