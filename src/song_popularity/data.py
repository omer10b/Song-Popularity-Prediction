"""Read audio features and the notebook's binary target from CSV."""

from pathlib import Path

import numpy as np
import pandas as pd

FEATURES = (
    "danceability", "energy", "loudness", "speechiness", "acousticness",
    "instrumentalness", "valence", "tempo", "duration_ms",
)
TARGET = "liked"


def load_tracks(path: Path, *, labeled: bool) -> tuple[pd.DataFrame, pd.Series | None]:
    """Check CSV headers and binary labels, preserving gaps for the fitted imputer."""
    rows = pd.read_csv(path)
    required = (*FEATURES, TARGET) if labeled else FEATURES
    missing = sorted(set(required) - set(rows.columns))
    if missing:
        raise ValueError(f"{path.name} is missing columns: {', '.join(missing)}")
    if rows.empty:
        raise ValueError(f"{path.name} has no track rows")
    features = rows.loc[:, list(FEATURES)].apply(pd.to_numeric, errors="raise")
    if np.isinf(features.to_numpy(dtype=float)).any():
        raise ValueError("Track features must be finite numbers or blank cells")
    if features.isna().all(axis=1).any():
        raise ValueError("Each track needs at least one observed feature")
    if not labeled:
        return features, None
    labels = pd.to_numeric(rows[TARGET], errors="raise")
    if not labels.isin([0, 1]).all() or labels.nunique() != 2:
        raise ValueError("Training labels must include both liked=0 and liked=1")
    return features, labels.astype(int)
