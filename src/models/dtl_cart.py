"""Implement a CART classifier from scratch."""

from decimal import Decimal

import numpy as np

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

    def build_tree(self, dataset, curr_depth=0):
        """Grow the tree recursively from the rows at this node.

        Return a majority-class leaf when a stopping condition is met. Allow valid
        zero-gain splits so the tree can learn patterns such as XOR.
        """
        X, y = dataset[:, :-1], dataset[:, -1]
        n_samples, n_features = X.shape

        counts = {}
        for label in y:
            counts[label] = counts.get(label, 0) + 1
        leaf_value = max(counts, key=counts.get)
        class_counts = np.array([counts.get(label, 0) for label in self.classes_])

        if (
            len(counts) == 1
            or (self.max_depth is not None and curr_depth >= self.max_depth)
            or n_samples < max(self.min_samples_split, 2 * self.min_samples_leaf)
        ):
            return Node(value=leaf_value, class_counts=class_counts, depth=curr_depth)

        best_split = self.best_split(dataset, n_features)
        if best_split is None:
            return Node(value=leaf_value, class_counts=class_counts, depth=curr_depth)

        self.feature_importances_[best_split["feature_idx"]] += n_samples * best_split["gini_gain"]

        left_node = self.build_tree(best_split["left_dataset"], curr_depth + 1)
        right_node = self.build_tree(best_split["right_dataset"], curr_depth + 1)
        return Node(
            best_split["feature_idx"],
            best_split["threshold"],
            best_split["gini_gain"],
            left_node,
            right_node,
            missing_go_left=best_split["missing_go_left"],
            class_counts=class_counts,
            depth=curr_depth,
        )

    def best_split(self, dataset, n_features):
        """Find the valid split with the largest Gini decrease."""
        parent_y = dataset[:, -1]
        classes, labels = np.unique(parent_y, return_inverse=True)
        total = np.bincount(labels, minlength=len(classes))
        positive_class = classes[1] if len(classes) == 2 else None
        parent_gini = 1.0 - np.sum((total / len(labels)) ** 2)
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
                    has_missing = bool(missing.any())

        if best_split is None:
            return None

        left, right = self.split(
            dataset, best_split["feature_idx"], best_split["threshold"], best_split["missing_go_left"]
        )
        best_split["left_dataset"] = left
        best_split["right_dataset"] = right
        if not has_missing:
            best_split["missing_go_left"] = len(left) >= len(right)
        return best_split

    def numeric_split_candidates(self, values, missing, labels, total, parent_gini):
        """Score numeric boundaries from cumulative class counts and yield the best one."""
        known = values[~missing]
        order = np.argsort(known)
        known = known[order]
        cuts = np.flatnonzero(known[:-1] < known[1:])
        ordered_labels = labels[~missing][order]
        counts = np.zeros((len(known), len(total)), dtype=int)
        counts[np.arange(len(known)), ordered_labels] = 1
        left = np.cumsum(counts, axis=0)[cuts]

        has_missing = bool(missing.any())
        directions = 2 if has_missing else 1
        if has_missing:
            unknown = np.bincount(labels[missing], minlength=len(total))
            left = np.stack((left, left + unknown), axis=1).reshape(-1, len(total))
            left = np.vstack((left, unknown))

        right = total - left
        n_left, n_right = left.sum(axis=1), right.sum(axis=1)
        valid = (n_left >= self.min_samples_leaf) & (n_right >= self.min_samples_leaf)
        if not valid.any():
            return

        indices = np.flatnonzero(valid)
        n_left, n_right = n_left[valid], n_right[valid]
        gini_left = 1.0 - np.sum((left[valid] / n_left[:, None]) ** 2, axis=1)
        gini_right = 1.0 - np.sum((right[valid] / n_right[:, None]) ** 2, axis=1)
        gains = np.maximum(0.0, parent_gini - (
            (n_left / len(labels)) * gini_left + (n_right / len(labels)) * gini_right
        ))
        best = int(np.argmax(gains))
        index = indices[best]
        if index == len(cuts) * directions:
            yield None, True, gains[best]
        else:
            cut = cuts[index // directions]
            threshold = self.midpoint(known[cut], known[cut + 1])
            yield threshold, bool(index % directions), gains[best]

    def categorical_split_candidates(self, dataset, feature_idx, values, missing, y, positive_class):
        """Score category groups and skip candidates with too few rows in either child."""
        for threshold, missing_go_left in self.split_candidates(
            values, feature_idx, missing, y, positive_class
        ):
            left, right = self.split(dataset, feature_idx, threshold, missing_go_left)
            if min(len(left), len(right)) >= self.min_samples_leaf:
                yield threshold, missing_go_left, self.gini_gain(y, left[:, -1], right[:, -1])

    def split(self, dataset, feature_idx, threshold, missing_go_left=False):
        """Partition dataset rows into left and right children using the split rule."""
        left_mask = np.array(
            [
                self.goes_left(value, threshold, missing_go_left)
                for value in dataset[:, feature_idx]
            ],
            dtype=bool,
        )
        return dataset[left_mask], dataset[~left_mask]

    def split_candidates(self, feature_values, feature_idx, missing, y, positive_class):
        """Yield split candidates and their routing for missing values.

        Use midpoints for numeric features and category groups for categorical features.
        A threshold of None represents a split on whether the feature is missing.
        """
        known_values = feature_values[~missing]
        if not len(known_values):
            return

        if self.is_numeric_feature(known_values, feature_idx):
            unique_values = np.unique(known_values)
            thresholds = [
                self.midpoint(lower, upper)
                for lower, upper in zip(unique_values[:-1], unique_values[1:])
            ]
        elif positive_class is not None and self.min_samples_leaf == 1:
            yield from self.ordered_category_splits(feature_values, missing, y, positive_class)
            return
        else:
            categories = list(dict.fromkeys(known_values))
            thresholds = self.category_groups(categories)

        has_missing = bool(missing.any())
        missing_directions = (False, True) if has_missing else (False,)
        for threshold in thresholds:
            for missing_go_left in missing_directions:
                yield threshold, missing_go_left

        if has_missing:
            yield None, True

    def is_numeric_feature(self, known_values, feature_idx):
        """Check whether the non-missing values can be compared to a numeric threshold."""
        numeric = all(
            isinstance(value, (int, float, np.integer, np.floating))
            and not isinstance(value, (bool, np.bool_))
            for value in known_values
        )
        return feature_idx not in self.categorical_features and (
            numeric or all(isinstance(value, Decimal) for value in known_values)
        )

    @staticmethod
    def midpoint(lower, upper):
        """Find a midpoint and keep the cut valid if floating-point rounding reaches an endpoint."""
        threshold = lower / 2 + upper / 2
        return threshold if lower <= threshold < upper else lower

    def ordered_category_splits(self, feature_values, missing, y, positive_class):
        """Generate categorical splits for a node with two classes.

        Order groups by their positive-class proportions and try cuts between adjacent
        groups. Count missing values as their own group.
        """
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
            threshold = frozenset(groups & known_categories)
            if threshold == known_categories:
                yield None, True
            else:
                yield threshold, None in groups

    def category_groups(self, categories):
        """Generate each distinct binary partition of the categories once."""
        def choose(group, start, remaining):
            """Recursively add categories until the group reaches the requested size."""
            if remaining == 0:
                yield frozenset(group)
                return

            stop = len(categories) - remaining + 1
            for i in range(start, stop):
                yield from choose((*group, categories[i]), i + 1, remaining - 1)

        for extra in range(len(categories) - 1):
            yield from choose((categories[0],), 1, extra)

    def is_missing(self, value):
        """Check whether a feature value is None, NaN, or NaT."""
        if value is None:
            return True
        if isinstance(value, Decimal):
            return value.is_nan()
        if isinstance(value, (np.datetime64, np.timedelta64)):
            return np.isnat(value)
        return isinstance(value, (float, np.floating)) and np.isnan(value)

    def goes_left(self, value, threshold, missing_go_left):
        """Decide whether a feature value follows the left branch of a split."""
        if self.is_missing(value):
            return missing_go_left
        if threshold is None:
            return False
        if isinstance(threshold, frozenset):
            return value in threshold
        return value <= threshold

    def gini_gain(self, parent_y, left_y, right_y):
        """Subtract the sample-weighted impurity of both children from the parent's Gini impurity."""
        left_weight = len(left_y) / len(parent_y)
        right_weight = len(right_y) / len(parent_y)
        weighted_gini = left_weight * self.gini(left_y) + right_weight * self.gini(right_y)

        return max(0.0, self.gini(parent_y) - weighted_gini)

    def gini(self, y):
        """Compute one minus the sum of the squared class proportions."""
        _, counts = np.unique(y, return_counts=True)
        probabilities = counts / len(y)
        return 1.0 - np.sum(probabilities ** 2)

    def fit(self, X, y):
        """Grow the tree and store its root and training feature names."""
        features = X.to_numpy(dtype=object, na_value=np.nan) if hasattr(X, "to_numpy") else np.asarray(X, dtype=object)
        if hasattr(y, "to_numpy"):
            y = y.to_numpy(dtype=object, na_value=np.nan)
        labels = np.asarray(y, dtype=object).reshape(-1)
        if features.ndim != 2 or not len(labels) or len(features) != len(labels):
            raise ValueError("X must be a matrix with one target label per training row.")
        if any(self.is_missing(label) for label in labels):
            raise ValueError("All training target labels must be present.")
        if self.min_samples_split < 2 or self.min_samples_leaf < 1:
            raise ValueError("min_samples_split must be at least 2 and min_samples_leaf at least 1.")

        self.feature_names_ = list(X.columns) if hasattr(X, "columns") else list(range(features.shape[1]))
        self.classes_ = np.unique(labels)
        self.feature_importances_ = np.zeros(features.shape[1])
        self.root = self.build_tree(np.column_stack((features, labels)))
        total_gain = self.feature_importances_.sum()
        if total_gain > 0:
            self.feature_importances_ /= total_gain
        return self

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
        rows = self.input_rows(X)
        probabilities = np.empty((len(rows), len(self.classes_)))
        for index, row in enumerate(rows):
            probabilities[index] = self.leaf_probability(self.find_leaf(row, self.root))
        return probabilities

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
