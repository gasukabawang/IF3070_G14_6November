"""Implement a CART classifier from scratch."""

from decimal import Decimal

import numpy as np
import pandas as pd

from .base import BaseModel


class Node:
    def __init__(
        self, feature_idx=None, threshold=None, gini_gain=None,
        left=None, right=None, value=None, missing_go_left=False,
        class_counts=None, depth=0,
    ):
        """Store a split rule and its children, or the predicted class for a leaf."""
        self.feature_idx = feature_idx
        self.threshold = threshold
        self.gini_gain = gini_gain
        self.left = left
        self.right = right
        self.missing_go_left = missing_go_left
        self.value = value
        self.class_counts = class_counts
        self.depth = depth

    @property
    def is_leaf(self):
        """Return whether this node makes a class prediction."""
        return self.value is not None

    @property
    def children(self):
        """Return the children in left-to-right order."""
        return [] if self.is_leaf else [self.left, self.right]


class CARTDecisionTree(BaseModel):
    algorithm_name = "CART"

    def __init__(
        self, min_samples_split=2, max_depth=2, categorical_features=(), min_samples_leaf=1,
    ):
        """Set tree growth limits and mark any categorical feature indices."""
        self.min_samples_split = min_samples_split
        self.max_depth = max_depth
        self.categorical_features = set(categorical_features)
        self.min_samples_leaf = min_samples_leaf

    def fit(self, X, y):
        """Assemble training rows with Pandas, then grow the tree with NumPy."""
        if not isinstance(X, pd.DataFrame):
            X = np.asarray(X, dtype=object)
        labels = np.asarray(y, dtype=object).reshape(-1)

        if X.ndim != 2 or not len(labels) or len(X) != len(labels):
            raise ValueError("X must be a matrix with one target label per training row.")
        if any(self.is_missing(label) for label in labels):
            raise ValueError("All training target labels must be present.")
        if self.min_samples_split < 2 or self.min_samples_leaf < 1:
            raise ValueError("min_samples_split must be at least 2 and min_samples_leaf at least 1.")

        dataset = pd.DataFrame(X)
        self.feature_names_ = list(dataset.columns)
        self.classes_ = np.unique(labels)
        n_features = dataset.shape[1]
        self.feature_importances_ = np.zeros(n_features)
        dataset = dataset.set_axis(range(n_features), axis=1)
        dataset[n_features] = labels
        self.root = self.build_tree(dataset.to_numpy(dtype=object, na_value=np.nan))

        total_gain = self.feature_importances_.sum()
        if total_gain > 0:
            self.feature_importances_ /= total_gain
        return self

    def build_tree(self, dataset, curr_depth=0):
        """Find a split and grow both branches, or return a majority-class leaf."""
        n_samples, n_columns = dataset.shape
        counts = {}
        for label in dataset[:, -1]:
            counts[label] = counts.get(label, 0) + 1
        class_counts = np.array([counts.get(label, 0) for label in self.classes_])

        is_pure = len(counts) == 1
        depth_limit_reached = self.max_depth is not None and curr_depth >= self.max_depth
        enough_samples = n_samples >= max(self.min_samples_split, 2 * self.min_samples_leaf)
        best_split = None
        if not is_pure and not depth_limit_reached and enough_samples:
            best_split = self.best_split(dataset, n_columns - 1)
        if best_split is None:
            return Node(value=max(counts, key=counts.get), class_counts=class_counts, depth=curr_depth)

        feature_idx = best_split["feature_idx"]
        gini_gain = best_split["gini_gain"]
        self.feature_importances_[feature_idx] += n_samples * gini_gain

        return Node(
            feature_idx=feature_idx,
            threshold=best_split["threshold"],
            gini_gain=gini_gain,
            left=self.build_tree(best_split["left_dataset"], curr_depth + 1),
            right=self.build_tree(best_split["right_dataset"], curr_depth + 1),
            missing_go_left=best_split["missing_go_left"],
            class_counts=class_counts,
            depth=curr_depth,
        )

    def best_split(self, dataset, n_features):
        """Find the best valid split, including a zero-gain split for patterns such as XOR."""
        parent_y = dataset[:, -1]
        classes, labels = np.unique(parent_y, return_inverse=True)
        total = np.bincount(labels, minlength=len(classes))
        positive_class = classes[1] if len(classes) == 2 else None
        parent_gini = self.gini_from_counts(total)
        best_split = None

        for feature_idx in range(n_features):
            values = dataset[:, feature_idx]
            missing = np.array([self.is_missing(value) for value in values], dtype=bool)
            known = values[~missing]
            if not len(known):
                continue

            if self.is_numeric_feature(known, feature_idx):
                candidates = self.numeric_split_candidates(values, missing, labels, total, parent_gini)
            else:
                candidates = self.categorical_split_candidates(
                    dataset, feature_idx, values, missing, parent_y, positive_class
                )

            for threshold, missing_go_left, gain in candidates:
                if best_split is None or gain > best_split["gini_gain"]:
                    best_split = {
                        "feature_idx": feature_idx,
                        "threshold": threshold,
                        "gini_gain": gain,
                        "missing_go_left": missing_go_left,
                    }
                    best_feature_has_missing = bool(missing.any())

        if best_split is None:
            return None

        left, right = self.split(
            dataset, best_split["feature_idx"], best_split["threshold"], best_split["missing_go_left"]
        )
        if not best_feature_has_missing:
            best_split["missing_go_left"] = len(left) >= len(right)
        best_split.update(left_dataset=left, right_dataset=right)
        return best_split

    def numeric_split_candidates(self, values, missing, labels, total, parent_gini):
        """Try midpoints between distinct values and yield the best valid split.

        Each cut is the number of known values on the left. Cut zero tests a
        branch containing only missing values.
        """
        known_values = values[~missing]
        order = np.argsort(known_values)
        sorted_values = known_values[order]
        sorted_labels = labels[~missing][order]

        row_counts = sorted_labels[:, None] == np.arange(len(total))
        zero_counts = np.zeros_like(total)
        cumulative_counts = np.vstack((zero_counts, np.cumsum(row_counts, axis=0)))
        cuts = np.flatnonzero(sorted_values[:-1] < sorted_values[1:]) + 1
        # missing values go to the side with the larger Gini decrease, a default direction learned
        # per split. Source: T. Chen and C. Guestrin, "XGBoost: A Scalable Tree Boosting System",
        # Proc. KDD, 2016, Section 3.4 (sparsity-aware split finding)
        missing_routes = [zero_counts]
        if missing.any():
            cuts = np.append(cuts, 0)
            missing_routes.append(np.bincount(labels[missing], minlength=len(total)))

        left_counts = cumulative_counts[cuts, None, :] + np.array(missing_routes)
        right_counts = total - left_counts
        n_left = left_counts.sum(axis=-1)
        n_right = right_counts.sum(axis=-1)
        valid = np.minimum(n_left, n_right) >= self.min_samples_leaf
        if not valid.any():
            return

        gini_left = self.gini_from_counts(left_counts[valid])
        gini_right = self.gini_from_counts(right_counts[valid])
        left_weight = n_left[valid] / len(labels)
        right_weight = n_right[valid] / len(labels)
        weighted_gini = left_weight * gini_left + right_weight * gini_right
        gains = np.maximum(0.0, parent_gini - weighted_gini)

        cut_indices, routes = np.nonzero(valid)
        best = gains.argmax()
        cut = cuts[cut_indices[best]]
        threshold = self.midpoint(sorted_values[cut - 1], sorted_values[cut]) if cut else None
        yield threshold, bool(routes[best]), gains[best]

    def categorical_split_candidates(self, dataset, feature_idx, values, missing, y, positive_class):
        """Score category groups and skip candidates with too few rows in either child."""
        for threshold, missing_go_left in self.category_split_rules(values, missing, y, positive_class):
            left, right = self.split(dataset, feature_idx, threshold, missing_go_left)
            if min(len(left), len(right)) >= self.min_samples_leaf:
                yield threshold, missing_go_left, self.gini_gain(y, left[:, -1], right[:, -1])

    def split(self, dataset, feature_idx, threshold, missing_go_left=False):
        """Partition dataset rows into left and right children using the split rule."""
        goes_left = [self.goes_left(value, threshold, missing_go_left) for value in dataset[:, feature_idx]]
        left_mask = np.array(goes_left, dtype=bool)
        return dataset[left_mask], dataset[~left_mask]

    def category_split_rules(self, feature_values, missing, y, positive_class):
        """Yield category groups and possible routes for missing values."""
        if positive_class is not None and self.min_samples_leaf == 1:
            yield from self.ordered_category_splits(feature_values, missing, y, positive_class)
            return

        categories = list(dict.fromkeys(feature_values[~missing]))
        has_missing = missing.any()

        def add_categories(group, start, remaining):
            """Keep the first category on the left and each group size unique."""
            if remaining == 0:
                yield frozenset(group)
                return
            for index in range(start, len(categories) - remaining + 1):
                yield from add_categories((*group, categories[index]), index + 1, remaining - 1)

        for extra in range(len(categories) - 1):
            for group in add_categories((categories[0],), 1, extra):
                yield group, False
                if has_missing:
                    yield group, True
        if has_missing:
            yield None, True

    # with two classes, sorting the categories by their share of the positive class and cutting only
    # between neighbours finds the best Gini split without trying every subset (Breiman et al., 1984)
    def ordered_category_splits(self, feature_values, missing, y, positive_class):
        """Try cuts between categories sorted by their positive-class proportions."""
        counts = {}
        for value, is_missing, label in zip(feature_values, missing, y):
            category = None if is_missing else value
            if category not in counts:
                counts[category] = [0, 0]
            counts[category][0] += 1
            counts[category][1] += int(label == positive_class)

        ordered = sorted(counts, key=lambda group: counts[group][1] / counts[group][0])
        all_groups = set(counts)
        known_categories = all_groups - {None}
        first_category = next(group for group in counts if group is not None)

        left_groups = set()
        for group in ordered[:-1]:
            left_groups.add(group)
            groups = left_groups if first_category in left_groups else all_groups - left_groups
            threshold = frozenset(groups - {None})
            if threshold == known_categories:
                yield None, True
            else:
                yield threshold, None in groups

    def is_numeric_feature(self, known_values, feature_idx):
        """Identify numeric columns, excluding categorical codes and booleans."""
        if feature_idx in self.categorical_features:
            return False
        if all(isinstance(value, Decimal) for value in known_values):
            return True
        return all(
            isinstance(value, (int, float, np.integer, np.floating))
            and not isinstance(value, (bool, np.bool_))
            for value in known_values
        )

    @staticmethod
    def midpoint(lower, upper):
        """Find a midpoint, falling back to the lower value if rounding crosses the cut."""
        threshold = lower / 2 + upper / 2
        return threshold if lower <= threshold < upper else lower

    def is_missing(self, value):
        """Check whether a feature value is missing."""
        if isinstance(value, Decimal):
            return value.is_nan()
        return pd.isna(value)

    def goes_left(self, value, threshold, missing_go_left):
        """Decide whether a feature value follows the left branch of a split."""
        if self.is_missing(value):
            return missing_go_left
        if threshold is None:
            return False
        if isinstance(threshold, frozenset):
            return value in threshold
        return value <= threshold

    # Source: L. Breiman, J. H. Friedman, R. A. Olshen and C. J. Stone, "Classification and
    # Regression Trees", Wadsworth, 1984 (binary splits chosen by the largest Gini impurity decrease);
    # see also GeeksforGeeks, "CART (Classification And Regression Tree) in Machine Learning"
    def gini_gain(self, parent_y, left_y, right_y):
        """Subtract the sample-weighted impurity of both children from the parent's Gini impurity."""
        left_weight = len(left_y) / len(parent_y)
        right_weight = len(right_y) / len(parent_y)
        weighted_gini = left_weight * self.gini(left_y) + right_weight * self.gini(right_y)

        return max(0.0, self.gini(parent_y) - weighted_gini)

    def gini(self, y):
        """Compute one minus the sum of the squared class proportions."""
        _, counts = np.unique(y, return_counts=True)
        return self.gini_from_counts(counts)

    @staticmethod
    def gini_from_counts(counts):
        """Compute Gini for one node or for several candidate branches."""
        probabilities = counts / counts.sum(axis=-1, keepdims=True)
        return 1.0 - np.sum(probabilities ** 2, axis=-1)

    def input_rows(self, X):
        """Read prediction rows in the feature order used when fitting."""
        if hasattr(X, "to_numpy"):
            return X.loc[:, self.feature_names_].to_numpy(dtype=object, na_value=np.nan)
        return np.asarray(X, dtype=object)

    def predict(self, X):
        """Return one predicted class per input row in the original order."""
        return [self.predict_class(row, self.root) for row in self.input_rows(X)]

    def predict_class(self, row, node):
        """Predict the class of one row by following the split rules."""
        return self.find_leaf(row, node).value

    def find_leaf(self, row, node):
        """Follow the split rules until the row reaches a leaf."""
        while not node.is_leaf:
            value = row[node.feature_idx]
            node = node.left if self.goes_left(value, node.threshold, node.missing_go_left) else node.right
        return node

    def predict_proba(self, X):
        """Return class proportions at the leaf reached by each row."""
        probabilities = [self.leaf_probability(self.find_leaf(row, self.root)) for row in self.input_rows(X)]
        return np.array(probabilities).reshape(-1, len(self.classes_))

    @staticmethod
    def leaf_probability(node):
        """Return the node's class distribution as probabilities."""
        return node.class_counts / node.class_counts.sum()

    @property
    def root_(self):
        """Expose the fitted root for the shared visualization."""
        return self.root

    def nodes(self):
        """Return all nodes in the fitted tree."""
        pending, result = [self.root], []
        while pending:
            node = pending.pop()
            result.append(node)
            pending.extend(node.children)
        return result

    @property
    def n_nodes_(self):
        """Return the total number of nodes."""
        return len(self.nodes())

    @property
    def n_leaves_(self):
        """Return the number of leaves."""
        return sum(node.is_leaf for node in self.nodes())

    @property
    def depth_(self):
        """Return the deepest fitted node's depth."""
        return max(node.depth for node in self.nodes())

    def split_description(self, node):
        """Return the split text and branch labels for the existing plot."""
        name = self.feature_names_[node.feature_idx]
        branches = ["yes", "no"]
        if node.threshold is None:
            return f"{name}\nis missing?", branches
        if isinstance(node.threshold, frozenset):
            categories = ", ".join(sorted(map(str, node.threshold)))
            condition = f"in {{{categories}}}"
        else:
            condition = f"<= {node.threshold:.4g}"
        branches[0 if node.missing_go_left else 1] += " or missing"
        return f"{name}\n{condition}", branches
