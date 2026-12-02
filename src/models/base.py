import pickle
import numpy as np
from pathlib import Path

from pathlib import Path

import numpy as np


class BaseModel:
    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'wb') as f:
            pickle.dump(self, f)    # a fitted model only holds NumPy arrays, so pickle can store it
        return path

    @classmethod
    def load(cls, path):
        with open(path, 'rb') as f:
            model = pickle.load(f)
        if not isinstance(model, cls):
            raise TypeError(f'{path} contains a {type(model).__name__}, not a {cls.__name__}')
        return model

def to_float_matrix(X):
    if hasattr(X, 'to_numpy'):
        X = X.to_numpy(dtype=float, na_value=np.nan)

def to_float_matrix(X):
    if hasattr(X, 'to_numpy'):
        X = X.to_numpy(dtype=float, na_value=np.nan)    # DataFrame -> array, missing values become NaN
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    return X

def split_columns(X, names=None):
    # one array per column plus its missing mask, so each column can be handled on its own
    names = list(X.columns) if names is None else list(names)
    return names, [X[n].to_numpy() for n in names], [X[n].isna().to_numpy() for n in names]
