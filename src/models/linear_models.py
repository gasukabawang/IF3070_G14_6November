"""Linear Regression trained with gradient descent.

The model minimises

    J(w, b) = (1 / 2m) * sum (h(x_i) - y_i)^2 + alpha * (l1_ratio * sum|w_j| + (1 - l1_ratio) / 2 * sum w_j^2)

* penalty 'l2' uses l1_ratio = 0, 'l1' uses l1_ratio = 1 and 'none' sets alpha to 0.
  The bias b is never regularised.

Matching regularisation strength in scikit-learn (m = number of training rows):
    Ridge(alpha=a)  ->  alpha = a / m
    Lasso(alpha=a)  ->  alpha = a
"""
import numpy as np

from .base import BaseModel, to_float_matrix


class _GradientDescentModel(BaseModel):
    """Gradient descent training loop. A subclass only defines the output
    function h(z) and the data loss."""

    def __init__(self, penalty='none', alpha=0.0, l1_ratio=0.5, optimizer='gd', learning_rate=0.01,
                 n_epochs=1000, batch_size=None, tol=1e-7, random_state=42, record_history=False):
        """
        penalty : 'none', 'l1', 'l2' or 'elasticnet'.
        alpha : regularisation strength. l1_ratio : L1 share for 'elasticnet'.
        optimizer : 'gd' (gradient descent) or 'adam'.
        batch_size : None = batch gradient descent, 1 = stochastic (one example per
            update), anything in between = mini-batch.
        n_epochs, tol : stop after n_epochs, or earlier when J changes by less than
            tol (relative) between two epochs.
        record_history : keep (b, w) after every update (used for the loss contour video).
        """
        if penalty not in ('none', 'l1', 'l2', 'elasticnet'):
            raise ValueError("penalty must be 'none', 'l1', 'l2' or 'elasticnet'")
        if optimizer not in ('gd', 'adam'):
            raise ValueError("optimizer must be 'gd' or 'adam'")
        self.penalty = penalty
        self.alpha = alpha
        self.l1_ratio = l1_ratio
        self.optimizer = optimizer
        self.learning_rate = learning_rate
        self.n_epochs = n_epochs
        self.batch_size = batch_size
        self.tol = tol
        self.random_state = random_state
        self.record_history = record_history

    def _output(self, z):
        raise NotImplementedError

    def _data_loss(self, y, output, sample_weight):
        raise NotImplementedError

    def _penalty_weights(self):
        """(alpha, l1_ratio) actually used for the chosen penalty."""
        if self.penalty == 'none':
            return 0.0, 0.0
        l1_ratio = {'l1': 1.0, 'l2': 0.0}.get(self.penalty, self.l1_ratio)
        return self.alpha, l1_ratio

    def objective(self, X, y, sample_weight=None):
        """J(w, b) with the current weights."""
        X = to_float_matrix(X)
        y = np.asarray(y, dtype=float)
        sample_weight = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, dtype=float)
        output = self._output(X @ self.coef_ + self.intercept_)
        alpha, l1_ratio = self._penalty_weights()
        penalty = alpha * (l1_ratio * np.sum(np.abs(self.coef_)) + (1 - l1_ratio) / 2 * np.sum(self.coef_ ** 2))
        return self._data_loss(y, output, sample_weight) + penalty

    def fit(self, X, y, sample_weight=None):
        X = to_float_matrix(X)
        y = np.asarray(y, dtype=float)
        if np.isnan(X).any():
            raise ValueError('X contains NaN, fill the missing values first')
        n_rows, n_features = X.shape
        sample_weight = np.ones(n_rows) if sample_weight is None else np.asarray(sample_weight, dtype=float)
        alpha, l1_ratio = self._penalty_weights()
        batch_size = n_rows if self.batch_size is None else int(self.batch_size)
        lr = float(self.learning_rate)
        rng = np.random.default_rng(self.random_state)

        weights, bias = np.zeros(n_features), 0.0
        self.coef_, self.intercept_ = weights, bias
        self.learning_rate_ = lr
        self.loss_history_ = [self.objective(X, y, sample_weight)]
        self.param_history_ = [(bias, weights.copy())] if self.record_history else None

        # Adam state: running averages of the gradient and of the squared gradient
        mean_w, sq_w, mean_b, sq_b, step = np.zeros(n_features), np.zeros(n_features), 0.0, 0.0, 0
        beta1, beta2, eps = 0.9, 0.999, 1e-8

        for epoch in range(self.n_epochs):
            # shuffle every epoch for (mini-)batch updates; the seed keeps it reproducible
            order = rng.permutation(n_rows) if batch_size < n_rows else np.arange(n_rows)
            for start in range(0, n_rows, batch_size):
                batch = order[start:start + batch_size]
                X_b, y_b, sw_b = X[batch], y[batch], sample_weight[batch]

                # gradient of the data loss:
                #   dJ/dw = X^T (h(Xw + b) - y) / m,   dJ/db = sum(h(Xw + b) - y) / m
                error = (self._output(X_b @ weights + bias) - y_b) * sw_b
                grad_w = X_b.T @ error / sw_b.sum()
                grad_b = error.sum() / sw_b.sum()
                grad_w = grad_w + alpha * (1 - l1_ratio) * weights      # L2 part of the penalty

                if self.optimizer == 'gd':
                    weights = weights - lr * grad_w
                    bias = bias - lr * grad_b
                    if alpha * l1_ratio > 0:
                        # L1 part with soft-thresholding (proximal gradient / ISTA): every
                        # weight moves lr * alpha * l1_ratio towards zero and stops at zero.
                        # Source: N. Parikh and S. Boyd, "Proximal Algorithms", 2014, Section 6.5.
                        shrink = lr * alpha * l1_ratio
                        weights = np.sign(weights) * np.maximum(np.abs(weights) - shrink, 0.0)
                else:
                    # Adam. Source: D. P. Kingma and J. Ba, "Adam: A Method for Stochastic
                    # Optimization", ICLR 2015, Algorithm 1. L1 uses the sub-gradient sign(w).
                    if alpha * l1_ratio > 0:
                        grad_w = grad_w + alpha * l1_ratio * np.sign(weights)
                    step += 1
                    mean_w = beta1 * mean_w + (1 - beta1) * grad_w
                    sq_w = beta2 * sq_w + (1 - beta2) * grad_w ** 2
                    mean_b = beta1 * mean_b + (1 - beta1) * grad_b
                    sq_b = beta2 * sq_b + (1 - beta2) * grad_b ** 2
                    fix1, fix2 = 1 - beta1 ** step, 1 - beta2 ** step     # bias correction
                    weights = weights - lr * (mean_w / fix1) / (np.sqrt(sq_w / fix2) + eps)
                    bias = bias - lr * (mean_b / fix1) / (np.sqrt(sq_b / fix2) + eps)

                if self.record_history:
                    self.param_history_.append((bias, weights.copy()))

            self.coef_, self.intercept_ = weights, bias
            loss = self.objective(X, y, sample_weight)
            if not np.isfinite(loss):
                raise FloatingPointError('the loss diverged, try a smaller learning_rate')
            previous = self.loss_history_[-1]
            self.loss_history_.append(loss)
            if abs(previous - loss) <= self.tol * max(1.0, abs(previous)):
                break
        self.n_epochs_run_ = epoch + 1
        return self

    def decision_function(self, X):
        return to_float_matrix(X) @ self.coef_ + self.intercept_


class LinearRegression(_GradientDescentModel):
    """Linear Regression h(x) = w^T x + b with optional L1 (Lasso) or L2 (Ridge).

    solver='gd' trains with gradient descent. solver='normal' solves the normal
    equation (X^T X + m*alpha*I') theta = X^T y directly, where I' leaves the bias
    out of the penalty; it is only a reference for 'none' and 'l2' because L1 has
    no closed form. Standardise the features first.
    """

    def __init__(self, penalty='none', alpha=0.0, solver='gd', optimizer='gd', learning_rate=0.01,
                 n_epochs=1000, batch_size=None, tol=1e-9, random_state=42, record_history=False):
        if penalty == 'elasticnet':
            raise ValueError("LinearRegression supports penalty 'none', 'l1' or 'l2'")
        super().__init__(penalty=penalty, alpha=alpha, optimizer=optimizer, learning_rate=learning_rate,
                         n_epochs=n_epochs, batch_size=batch_size, tol=tol, random_state=random_state,
                         record_history=record_history)
        self.solver = solver

    def _output(self, z):
        return z

    def _data_loss(self, y, output, sample_weight):
        return float(np.sum(sample_weight * (output - y) ** 2) / (2 * sample_weight.sum()))

    def fit(self, X, y, sample_weight=None):
        if self.solver == 'gd':
            return super().fit(X, y, sample_weight)
        if self.solver != 'normal':
            raise ValueError("solver must be 'gd' or 'normal'")
        if self.penalty == 'l1':
            raise ValueError("L1 has no closed form, use solver='gd'")
        X = to_float_matrix(X)
        y = np.asarray(y, dtype=float)
        n_rows, n_features = X.shape
        X1 = np.c_[np.ones(n_rows), X]                     # x_0 = 1 for the bias
        alpha, _ = self._penalty_weights()
        penalty = n_rows * alpha * np.eye(n_features + 1)
        penalty[0, 0] = 0.0                                # do not regularise the bias
        theta = np.linalg.solve(X1.T @ X1 + penalty, X1.T @ y)
        self.intercept_, self.coef_ = float(theta[0]), theta[1:]
        self.loss_history_ = [self.objective(X, y)]
        self.n_epochs_run_ = 0
        return self

    def predict(self, X):
        return self.decision_function(X)

