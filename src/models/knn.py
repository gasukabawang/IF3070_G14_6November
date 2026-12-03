import numpy as np

from .base import BaseModel, to_float_matrix

class KNN(BaseModel):
    def __init__(self, k=5, metric='euclidean', p=2, batch_size=64, weights='uniform'):
        if k < 1:
            raise ValueError('k must be >= 1')
        if metric not in ('euclidean', 'manhattan', 'minkowski'):
            raise ValueError("metric must be 'euclidean', 'manhattan', or 'minkowski'")
        if metric == 'minkowski' and p < 1:
            raise ValueError('p must be >= 1 for minkowski distance')
        if weights not in ('uniform', 'distance'):
            raise ValueError("weights must be 'uniform' or 'distance'")

        self.k = int(k)
        self.metric = metric
        self.p = float(p)
        self.batch_size = int(batch_size)
        self.weights = weights    # 'uniform' = every neighbour has one vote, 'distance' = vote 1 / distance

    def fit(self, X, y): # X adalah fitur/input sampel, y adalah label dari sampel di X 
        X_arr = to_float_matrix(X)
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
        X_arr = to_float_matrix(X)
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
        dists, indices = self.kneighbors(X)
        neighbor_y = self._y_idx_[indices]
        probs = np.zeros((len(indices), len(self.classes_)), dtype=np.float64)
        # weighted vote, a closer neighbour counts more (weight 1 / distance). A query with a
        # neighbour at distance 0 only counts those neighbours, so there is no division by zero.
        # Sources: S. A. Dudani, "The Distance-Weighted k-Nearest-Neighbor Rule", IEEE Transactions on
        # Systems, Man, and Cybernetics, SMC-6(4), 1976, pp. 325-327 (the distance-weighted vote);
        # P. Cunningham and S. J. Delany, "k-Nearest Neighbour Classifiers: 2nd Edition",
        # arXiv:2004.04523, 2020 (the 1 / distance weight, also used by scikit-learn weights='distance').
        if self.weights == 'distance':
            exact = dists == 0
            with np.errstate(divide='ignore'):
                vote = np.where(exact.any(axis=1, keepdims=True), exact.astype(float), 1.0 / dists)
            for cls_idx in range(len(self.classes_)):
                probs[:, cls_idx] = np.sum(vote * (neighbor_y == cls_idx), axis=1)
            return probs / probs.sum(axis=1, keepdims=True)
        for cls_idx in range(len(self.classes_)):
            probs[:, cls_idx] = np.mean(neighbor_y == cls_idx, axis=1)
        return probs

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]

    def score(self, X, y):
        return float(np.mean(self.predict(X) == np.asarray(y).ravel()))
