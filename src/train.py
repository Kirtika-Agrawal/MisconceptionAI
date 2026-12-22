from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "responses.csv"
MODEL_PATH = ROOT / "models" / "best_model.joblib"


def load_data():
    df = pd.read_csv(DATA_PATH)
    df = df.dropna(subset=["answer", "label"])
    return df


def get_models():
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Naive Bayes": MultinomialNB(),
        "SVM": LinearSVC(),
    }


def main():
    df = load_data()
    X = df["answer"]
    y = df["label"]
    print(f"Loaded {len(df)} answers")
    print(y.value_counts().to_string())
    print()

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    models = get_models()
    best_name, best_score = None, -1.0

    for name, model in models.items():
        pipeline = make_pipeline(TfidfVectorizer(), model)
        scores = cross_val_score(pipeline, X, y, cv=cv, scoring="accuracy")
        mean_score = scores.mean()
        print(f"{name}: {mean_score:.2f}  (individual runs: {scores.round(2)})")
        if mean_score > best_score:
            best_name, best_score = name, mean_score

    print()
    print(f"Best model: {best_name} ({best_score:.2f})")

    final_model = make_pipeline(TfidfVectorizer(), models[best_name])
    final_model.fit(X, y)
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(final_model, MODEL_PATH)
    print(f"Saved to {MODEL_PATH}")


if __name__ == "__main__":
    main()