"""Shared compatibility helpers for the notebooks.

``load_boston`` was removed from scikit-learn 1.2 and the fallback URL used by
``mglearn`` is often unreachable, so the Boston Housing data is shipped in
``data/boston.csv`` (exported from OpenML, dataset "boston", version 1) and
``mglearn`` is pointed at that copy.
"""
from pathlib import Path

import mglearn
import pandas as pd
from sklearn.utils import Bunch

_BOSTON_CSV = Path(__file__).resolve().parent / "data" / "boston.csv"


def load_boston():
    """Return Boston Housing as a Bunch (data, target, feature_names)."""
    frame = pd.read_csv(_BOSTON_CSV)
    features = frame.drop(columns="MEDV")
    return Bunch(data=features.to_numpy(), target=frame["MEDV"].to_numpy(),
                 feature_names=features.columns.to_numpy())


# mglearn.datasets.load_extended_boston() looks this name up at call time.
mglearn.datasets.load_boston = load_boston
