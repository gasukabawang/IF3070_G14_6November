import numpy as np

from .base import BaseModel, to_float_matrix


class LinearRegression(BaseModel):
    def __init__(self, penalty='none', alpha=0.0, solver='gd', learning_rate=0.01,
                 n_epochs=1000, batch_size=None, tol=1e-9, random_state=42, l1_step='proximal'):
        if penalty not in ('none', 'l1', 'l2'):
            raise ValueError("penalty must be 'none', 'l1' or 'l2'")
        if solver not in ('gd', 'normal'):
            raise ValueError("solver must be 'gd' or 'normal'")
        if l1_step not in ('proximal', 'subgradient'):
            raise ValueError("l1_step must be 'proximal' or 'subgradient'")
        self.penalty = penalty
        self.alpha = alpha
        self.solver = solver                    # 'normal' = closed form, only a reference for 'none' and 'l2'
        self.learning_rate = learning_rate
        self.n_epochs = n_epochs
        self.batch_size = batch_size            # None = batch GD, 1 = stochastic, otherwise mini-batch
        self.tol = tol                          # stop early when J changes by less than tol (relative)
        self.random_state = random_state
        self.l1_step = l1_step                  # 'proximal' = soft-thresholding, 'subgradient' = plain GD step on |w|

    def _alpha(self):
        return 0.0 if self.penalty == 'none' else self.alpha

    def objective(self, X, y):
        X = to_float_matrix(X)
        y = np.asarray(y, dtype=float)
        error = X @ self.coef_ + self.intercept_ - y
        # J(w, b) = (1 / 2m) * sum (h(x) - y)^2 + penalty, b is not penalised
        loss = np.sum(error ** 2) / (2 * len(y))
        if self.penalty == 'l1':
            loss += self._alpha() * np.sum(np.abs(self.coef_))
        elif self.penalty == 'l2':
            loss += self._alpha() / 2 * np.sum(self.coef_ ** 2)
        return float(loss)

    def fit(self, X, y):
        if self.solver == 'normal':
            return self._fit_normal_equation(X, y)

        X = to_float_matrix(X)
        y = np.asarray(y, dtype=float)
        if np.isnan(X).any():
            raise ValueError('X contains NaN, fill the missing values first')
        n_rows, n_features = X.shape
        alpha = self._alpha()
        batch_size = n_rows if self.batch_size is None else int(self.batch_size)
        lr = float(self.learning_rate)
        rng = np.random.default_rng(self.random_state)

        weights, bias = np.zeros(n_features), 0.0
        self.coef_, self.intercept_ = weights, bias
        self.loss_history_ = [self.objective(X, y)]

        for epoch in range(self.n_epochs):
            # shuffle every epoch for (mini-)batch updates; the seed keeps it reproducible
            order = rng.permutation(n_rows) if batch_size < n_rows else np.arange(n_rows)
            for start in range(0, n_rows, batch_size):
                batch = order[start:start + batch_size]
                X_b, y_b = X[batch], y[batch]

                # gradient of the data loss:
                #   dJ/dw = X^T (Xw + b - y) / m,   dJ/db = sum(Xw + b - y) / m
                error = X_b @ weights + bias - y_b
                grad_w = X_b.T @ error / len(batch)
                grad_b = error.sum() / len(batch)
                if self.penalty == 'l2':
                    grad_w = grad_w + alpha * weights
                elif self.penalty == 'l1' and self.l1_step == 'subgradient':
                    # subgradient of alpha * |w|: alpha * sign(w), with sign(0) = 0
                    grad_w = grad_w + alpha * np.sign(weights)

                weights = weights - lr * grad_w
                bias = bias - lr * grad_b
                if self.penalty == 'l1' and self.l1_step == 'proximal' and alpha > 0:
                    # L1 with soft-thresholding (proximal gradient / ISTA): every weight
                    # moves lr * alpha towards zero and stops at zero.
                    # Source: N. Parikh and S. Boyd, "Proximal Algorithms", 2014, Section 6.5.
                    shrink = lr * alpha
                    weights = np.sign(weights) * np.maximum(np.abs(weights) - shrink, 0.0)

            self.coef_, self.intercept_ = weights, bias
            loss = self.objective(X, y)
            if not np.isfinite(loss):
                raise FloatingPointError('the loss diverged, try a smaller learning_rate')
            previous = self.loss_history_[-1]
            self.loss_history_.append(loss)
            if abs(previous - loss) <= self.tol * max(1.0, abs(previous)):
                break
        self.n_epochs_run_ = epoch + 1
        return self

    def _fit_normal_equation(self, X, y):
        if self.penalty == 'l1':
            raise ValueError("L1 has no closed form, use solver='gd'")
        X = to_float_matrix(X)
        y = np.asarray(y, dtype=float)
        n_rows, n_features = X.shape
        X1 = np.c_[np.ones(n_rows), X]                     # x_0 = 1 for the bias
        penalty = n_rows * self._alpha() * np.eye(n_features + 1)
        penalty[0, 0] = 0.0                                # do not regularise the bias
        # normal equation: (X^T X + m * alpha * I') theta = X^T y
        theta = np.linalg.solve(X1.T @ X1 + penalty, X1.T @ y)
        self.intercept_, self.coef_ = float(theta[0]), theta[1:]
        self.loss_history_ = [self.objective(X, y)]
        self.n_epochs_run_ = 0
        return self

    def predict(self, X):
        return to_float_matrix(X) @ self.coef_ + self.intercept_
