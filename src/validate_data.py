from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "responses.csv"

VALID_LABELS = {
    "correct",
    "definition_error",
    "concept_confusion",
    "application_error",
    "partial_understanding",
    "unclear",
}
REQUIRED_COLUMNS = ["id", "topic", "question_type", "question", "answer", "label"]


def main():
    df = pd.read_csv(DATA_PATH)
    problems = []

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        print("Missing columns:", missing)
        return

    bad_labels = df[~df["label"].isin(VALID_LABELS)]
    for _, row in bad_labels.iterrows():
        problems.append(f"id {row['id']}: unknown label {row['label']!r}")

    empty = df[df[["question", "answer", "label"]].isna().any(axis=1)]
    for _, row in empty.iterrows():
        problems.append(f"id {row['id']}: empty question, answer or label")

    dup_ids = df[df["id"].duplicated()]["id"].tolist()
    if dup_ids:
        problems.append(f"duplicate ids: {dup_ids}")

    dup_answers = df[df.duplicated(subset=["question", "answer"])]
    for _, row in dup_answers.iterrows():
        problems.append(f"id {row['id']}: duplicate answer for the same question")

    print(f"Rows: {len(df)}")
    print()
    print("Rows per label:")
    print(df["label"].value_counts().to_string())
    print()
    print("Rows per question:")
    print(df.groupby(["topic", "question"]).size().to_string())
    print()

    if problems:
        print("PROBLEMS FOUND:")
        for p in problems:
            print(" -", p)
    else:
        print("No problems found.")


if __name__ == "__main__":
    main()