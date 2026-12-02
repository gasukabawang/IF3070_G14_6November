"""Helpers shared by all models: saving/loading and reading the input data."""
import pickle
from pathlib import Path

import numpy as np


class BaseModel:
    """Parent class of every model. A fitted model only holds NumPy arrays and
    plain Python objects, so the whole object can be stored with pickle."""

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'wb') as f:
            pickle.dump(self, f)
        return path

    @classmethod
    def load(cls, path):
        with open(path, 'rb') as f:
            model = pickle.load(f)
        if not isinstance(model, cls):
            raise TypeError(f'{path} contains a {type(model).__name__}, not a {cls.__name__}')
        return model


def to_float_matrix(X):
    """Turn a DataFrame or array into a 2-D float array (missing values become NaN)."""
    if hasattr(X, 'to_numpy'):
        X = X.to_numpy(dtype=float, na_value=np.nan)
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    return X
