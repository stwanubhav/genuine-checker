"""Train and evaluate the genuine-checker TF-IDF + LogisticRegression classifier."""

import os
import pickle
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.pipeline import Pipeline

from text_utils import normalize_text

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data.csv"
TEST_PATH = BASE_DIR / "test.csv"
MODEL_PATH = BASE_DIR / "model.pkl"


def load_dataset(csv_path: Path) -> pd.DataFrame:
    """Load a CSV with 'text' and 'label' columns and clean missing values."""
    df = pd.read_csv(csv_path)
    if "text" not in df.columns or "label" not in df.columns:
        raise ValueError(f"{csv_path} must contain 'text' and 'label' columns.")
    df = df[["text", "label"]].dropna(subset=["text", "label"]).copy()
    df["text"] = df["text"].astype(str)
    df["label"] = df["label"].astype(int)
    return df


def load_training_data(
    data_path: Path = DATA_PATH,
    extra_paths: list[Path] | None = None,
) -> pd.DataFrame:
    """Load primary training data plus any extra CSVs, dropping duplicate texts."""
    frames = [load_dataset(data_path)]
    for path in extra_paths or []:
        if path.exists() and path.stat().st_size > 0:
            extra_df = load_dataset(path)
            if not extra_df.empty:
                frames.append(extra_df)

    combined = pd.concat(frames, ignore_index=True)
    # Keep the latest label if the exact same text was logged again.
    combined = combined.drop_duplicates(subset=["text"], keep="last").reset_index(drop=True)
    return combined


def build_pipeline() -> Pipeline:
    """Create the char_wb (1-2) TF-IDF + balanced LogisticRegression pipeline."""
    return Pipeline([
        ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 2))),
        ("clf", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)),
    ])


def train_model(train_df: pd.DataFrame) -> Pipeline:
    """Fit the classifier on normalized training texts."""
    X_train = [normalize_text(text) for text in train_df["text"]]
    y_train = train_df["label"].to_numpy()
    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)
    return pipeline


def evaluate_model(model: Pipeline, test_df: pd.DataFrame) -> tuple[float, str]:
    """Evaluate a trained model on test_df and return (macro_f1, report)."""
    X_test = [normalize_text(text) for text in test_df["text"]]
    y_test = test_df["label"].to_numpy()
    y_pred = model.predict(X_test)
    f1 = float(f1_score(y_test, y_pred, average="macro"))
    report = classification_report(y_test, y_pred, digits=4)
    return f1, report


def save_model(model: Pipeline, model_path: Path = MODEL_PATH) -> None:
    """Atomically save the pickled model to disk."""
    tmp_path = model_path.with_suffix(".pkl.tmp")
    with open(tmp_path, "wb") as f:
        pickle.dump(model, f)
    os.replace(tmp_path, model_path)


def load_model(model_path: Path = MODEL_PATH) -> Pipeline:
    """Load a pickled model from disk."""
    with open(model_path, "rb") as f:
        return pickle.load(f)


def main() -> None:
    """Train on data.csv, report metrics on test.csv, and save model.pkl."""
    train_df = load_training_data(DATA_PATH)
    test_df = load_dataset(TEST_PATH)

    model = train_model(train_df)
    f1, report = evaluate_model(model, test_df)

    print(f"Trained on {len(train_df)} rows from {DATA_PATH.name}")
    print(f"Evaluation on {TEST_PATH.name} ({len(test_df)} rows) — Macro F1: {f1:.4f}")
    print(report)

    save_model(model, MODEL_PATH)
    print(f"Saved model to {MODEL_PATH}")


if __name__ == "__main__":
    main()
