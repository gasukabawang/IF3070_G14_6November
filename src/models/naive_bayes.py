import numpy as np
import pandas as pd
from .base import BaseModel

def to_frame(X):
    return X.reset_index(drop=True) if isinstance(X, pd.DataFrame) else pd.DataFrame(X)

class NaiveBayes(BaseModel):
    def __init__(self, categorical_features='auto', alpha=1.0, var_smoothing=1e-9, max_categories=10):
        # 'auto': text columns and numeric columns with at most max_categories distinct values are categorical
        self.categorical_features = categorical_features
        self.alpha = alpha
        self.var_smoothing = var_smoothing
        self.max_categories = max_categories

    def _pick_categorical(self, X):
        if self.categorical_features != 'auto':
            return list(self.categorical_features)
        return [c for c in X.columns
                if not pd.api.types.is_numeric_dtype(X[c]) or X[c].nunique() <= self.max_categories]

    def _value_log_probs(self, col, values):
        counts = col.value_counts()
        # K + 1 leaves one slot for a value never seen in training,
        # so P(a|v) is never 0 like P(overcast|no) in the slides
        denom = counts.sum() + self.alpha * (len(values) + 1)
        logp = {v: np.log((counts.get(v, 0) + self.alpha) / denom) for v in values}
        unseen = np.log(self.alpha / denom) if self.alpha > 0 else -np.inf
        return {'logp': logp, 'unseen': unseen}

    def fit(self, X, y):
        X = to_frame(X)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        self.cat_features_ = self._pick_categorical(X)
        self.num_features_ = [c for c in X.columns if c not in self.cat_features_]

        counts = np.array([np.sum(y == c) for c in self.classes_])
        self.class_log_prior_ = np.log(counts / counts.sum())

        self.cat_tables_ = {}
        for f in self.cat_features_:
            values = X[f].dropna().unique()
            self.cat_tables_[f] = {c: self._value_log_probs(X.loc[y == c, f], values) for c in self.classes_}

        if self.num_features_:
            num = X[self.num_features_].to_numpy(dtype=float, na_value=np.nan)
            # without this, a feature that is constant within a class has variance 0
            eps = self.var_smoothing * np.nanmax(np.nanvar(num, axis=0))
            self.theta_ = np.vstack([np.nanmean(num[y == c], axis=0) for c in self.classes_])
            self.var_ = np.vstack([np.nanvar(num[y == c], axis=0) for c in self.classes_]) + eps
        return self

    def joint_log_likelihood(self, X):
        X = to_frame(X)
        jll = np.tile(self.class_log_prior_, (len(X), 1))
        for f in self.cat_features_:
            col = X[f]
            known = col.notna().to_numpy()
            for j, c in enumerate(self.classes_):
                table = self.cat_tables_[f][c]
                logp = col[known].map(table['logp']).fillna(table['unseen'])
                jll[known, j] += logp.to_numpy(dtype=float)

        if self.num_features_:
            num = X[self.num_features_].to_numpy(dtype=float, na_value=np.nan)
            for j in range(len(self.classes_)):
                ll = -0.5 * (np.log(2 * np.pi * self.var_[j]) + (num - self.theta_[j]) ** 2 / self.var_[j])
                jll[:, j] += np.nansum(ll, axis=1)
        return jll

    def predict_proba(self, X):
        jll = self.joint_log_likelihood(X)
        # subtract the row maximum so exp() does not turn every value into 0
        p = np.exp(jll - jll.max(axis=1, keepdims=True))
        return p / p.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.classes_[np.argmax(self.joint_log_likelihood(X), axis=1)]