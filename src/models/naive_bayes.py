import numpy as np
from .base import BaseModel, split_columns

class NaiveBayes(BaseModel):
    def __init__(self, categorical_features=None, alpha=1.0, var_smoothing=1e-9):
        self.categorical_features = categorical_features    # None = every column uses a frequency table
        self.alpha = alpha                                  # Laplace smoothing
        self.var_smoothing = var_smoothing                  # share of the largest variance added to every variance

    def fit(self, X, y):
        names, columns, missing = split_columns(X)
        y = np.asarray(y)
        self.classes_, y_index = np.unique(y, return_inverse=True)
        n_classes = len(self.classes_)
        self.feature_names_ = names
        categorical = names if self.categorical_features is None else list(self.categorical_features)
        self.is_categorical_ = [name in categorical for name in names]

        # P(v_j) = freq(v_j) / N
        class_sizes = np.bincount(y_index, minlength=n_classes)
        self.class_log_prior_ = np.log(class_sizes / class_sizes.sum())

        self.value_index_ = {}      # categorical: value -> column of its frequency table
        self.log_likelihood_ = {}   # categorical: log P(a_i | v_j), shape (classes, values + 1)
        self.mean_, self.var_ = {}, {}
        for values, is_missing, name, is_cat in zip(columns, missing, names, self.is_categorical_):
            known = ~is_missing                             # missing training values are not counted
            if is_cat:
                self._fit_categorical(name, values[known], y_index[known], n_classes)
            else:
                self._fit_numeric(name, values.astype(float), y_index, n_classes)

        if self.var_:
            # a constant attribute would divide by zero, so every variance gets a little extra
            # (same idea as var_smoothing in scikit-learn's GaussianNB)
            largest_variance = max(np.nanmax(v) for v in self.var_.values())
            for name in self.var_:
                self.var_[name] = self.var_[name] + self.var_smoothing * largest_variance
        return self

    def _fit_categorical(self, name, values, labels, n_classes):
        seen_values = list(dict.fromkeys(values))           # keeps the order of first appearance
        index = {v: k for k, v in enumerate(seen_values)}
        codes = np.array([index[v] for v in values], dtype=int)

        counts = np.zeros((n_classes, len(seen_values)))    # freq(a_i, v_j)
        np.add.at(counts, (labels, codes), 1)
        class_totals = counts.sum(axis=1, keepdims=True)    # freq(v_j) among the known values
        # Laplace smoothing: (freq(a_i, v_j) + alpha) / (freq(v_j) + alpha * K), so a value never seen
        # with a class does not make the whole product 0.
        # Source: T. M. Mitchell, "Machine Learning", McGraw-Hill, 1997, Section 6.9.1.1
        # (m-estimate; alpha = 1 with a uniform prior gives Laplace smoothing)
        denominator = class_totals + self.alpha * len(seen_values)
        with np.errstate(divide='ignore'):
            log_p = np.log((counts + self.alpha) / denominator)
            log_p_unseen = np.log(self.alpha / denominator)    # a value never seen in training
        self.value_index_[name] = index
        self.log_likelihood_[name] = np.hstack([log_p, log_p_unseen])

    def _fit_numeric(self, name, values, labels, n_classes):
        # numeric attribute: normal density with a mean and variance per class.
        # Source: G. H. John and P. Langley, "Estimating Continuous Distributions in Bayesian
        # Classifiers", Proc. UAI, 1995
        self.mean_[name] = np.array([np.nanmean(values[labels == c]) for c in range(n_classes)])
        self.var_[name] = np.array([np.nanvar(values[labels == c]) for c in range(n_classes)])

    def joint_log_likelihood(self, X):
        # log P(v_j) + sum_i log P(a_i | v_j); a sum of logs instead of a product of
        # probabilities, because the product of many small numbers underflows to 0
        # Source: C. D. Manning, P. Raghavan and H. Schütze, "Introduction to Information Retrieval",
        # Cambridge University Press, 2008, Section 13.2
        names, columns, missing = split_columns(X, names=self.feature_names_)
        scores = np.tile(self.class_log_prior_, (len(columns[0]), 1))
        for values, is_missing, name, is_cat in zip(columns, missing, names, self.is_categorical_):
            if is_cat:
                table = self.log_likelihood_[name]
                unseen = table.shape[1] - 1
                codes = np.array([self.value_index_[name].get(v, unseen) for v in values], dtype=int)
                log_p = table[:, codes].T
            else:
                x = values.astype(float)[:, None]
                mean, var = self.mean_[name], self.var_[name]
                log_p = -0.5 * (np.log(2 * np.pi * var) + (x - mean) ** 2 / var)
            log_p[is_missing] = 0.0          # a missing value gives no evidence
            scores += log_p
        return scores

    def predict_proba(self, X):
        scores = self.joint_log_likelihood(X)
        # normalise exp(scores) to sum to 1; subtracting the row maximum first keeps exp() from underflowing
        scores = scores - scores.max(axis=1, keepdims=True)
        proba = np.exp(scores)
        return proba / proba.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.classes_[np.argmax(self.joint_log_likelihood(X), axis=1)]