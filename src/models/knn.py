import pickle
from pathlib import Path
import numpy as np

class KNN:
    def __init__(self, k=5, metric='euclidean', p=2, batch_size=64):
        if k < 1:
            raise ValueError('k must be >= 1')
        if metric not in ('euclidean', 'manhattan', 'minkowski'):
            raise ValueError("metric must be 'euclidean', 'manhattan', or 'minkowski'")
        if metric == 'minkowski' and p < 1:
            raise ValueError('p must be >= 1 for minkowski distance')

        self.k = int(k)
        self.metric = metric
        self.p = float(p)
        self.batch_size = int(batch_size)

    def fit(self, X, y): # X adalah fitur/input sampel, y adalah label dari sampel di X 
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y).ravel()
        if len(X_arr) != len(y_arr):
            raise ValueError('X and y must have the same number of samples')
        if self.k > len(X_arr):
            raise ValueError('k cannot exceed number of training samples')

        self.X_train_ = X_arr
        self.y_train_ = y_arr
        self.classes_, self._y_idx_ = np.unique(y_arr, return_inverse=True)
        return self

    def _distances_batch(self, X_batch):
        if self.metric == 'euclidean':
            q_sq = np.sum(X_batch ** 2, axis=1, keepdims=True)
            t_sq = np.sum(self.X_train_ ** 2, axis=1)[None, :]
            return np.sqrt(np.maximum(q_sq + t_sq - 2.0 * (X_batch @ self.X_train_.T), 0.0))

        diff = np.abs(X_batch[:, None, :] - self.X_train_[None, :, :])
        if self.metric == 'manhattan':
            return np.sum(diff, axis=2)
        return np.power(np.sum(np.power(diff, self.p), axis=2), 1.0 / self.p)

    def kneighbors(self, X):
        X_arr = np.asarray(X, dtype=np.float64)
        n = len(X_arr)
        dists = np.empty((n, self.k), dtype=np.float64)
        indices = np.empty((n, self.k), dtype=np.int64)

        for start in range(0, n, self.batch_size):
            end = min(start + self.batch_size, n)
            d_batch = self._distances_batch(X_arr[start:end])
            idx_k = np.argsort(d_batch, axis=1, kind='stable')[:, :self.k]
            rows = np.arange(end - start)[:, None]
            indices[start:end] = idx_k
            dists[start:end] = d_batch[rows, idx_k]

        return dists, indices

    def predict_proba(self, X):
        _, indices = self.kneighbors(X)
        neighbor_y = self._y_idx_[indices]
        probs = np.zeros((len(indices), len(self.classes_)), dtype=np.float64)
        for cls_idx in range(len(self.classes_)):
            probs[:, cls_idx] = np.mean(neighbor_y == cls_idx, axis=1)
        return probs

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]

    def score(self, X, y):
        return float(np.mean(self.predict(X) == np.asarray(y).ravel()))

    def save(self, filepath):
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('wb') as f:
            pickle.dump(self, f)
        return path

    @classmethod
    def load(cls, filepath):
        with Path(filepath).open('rb') as f:
            return pickle.load(f)