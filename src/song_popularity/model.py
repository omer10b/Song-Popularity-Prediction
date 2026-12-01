"""Train and evaluate KNN or Random Forest classifiers."""

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler


def train_and_evaluate(
    features: pd.DataFrame,
    labels: pd.Series,
    *,
    model: str,
    seed: int,
    test_size: float,
    neighbors: int,
    max_depth: int,
) -> tuple[Pipeline, dict]:
    """Fit preprocessing and classifier on train rows and score the held-out rows."""
    x_train, x_test, y_train, y_test = train_test_split(
        features, labels, test_size=test_size, random_state=seed, stratify=labels,
    )
    if y_train.nunique() != 2 or y_test.nunique() != 2:
        raise ValueError("Choose a split that places both labels in each partition")
    if x_train.isna().all().any():
        raise ValueError("Every feature needs an observed value in the training split")
    if model == "knn":
        if not 1 <= neighbors <= len(x_train):
            raise ValueError("Choose a neighbor count between one and the training row count")
        classifier = KNeighborsClassifier(n_neighbors=neighbors)
    elif model == "random-forest":
        classifier = RandomForestClassifier(max_depth=max_depth, random_state=seed)
    else:
        raise ValueError(f"Unknown classifier: {model}")
    pipeline = Pipeline([
        ("impute", SimpleImputer(strategy="mean")),
        ("scale", MinMaxScaler()),
        ("classifier", classifier),
    ]).fit(x_train, y_train)
    predictions = pipeline.predict(x_test)
    baseline = DummyClassifier(strategy="most_frequent").fit(x_train, y_train)
    return pipeline, {
        "model": model,
        "seed": seed,
        "train_rows": len(x_train),
        "test_rows": len(x_test),
        "accuracy": accuracy_score(y_test, predictions),
        "precision_liked": precision_score(y_test, predictions, zero_division=0),
        "recall_liked": recall_score(y_test, predictions, zero_division=0),
        "f1_liked": f1_score(y_test, predictions, zero_division=0),
        "majority_baseline_accuracy": accuracy_score(y_test, baseline.predict(x_test)),
    }
