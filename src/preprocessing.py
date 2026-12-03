import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression as SkLogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler as SkStandardScaler
from sklearn.pipeline import make_pipeline as sk_make_pipeline

class Step:

    def fit(self, X, y=None):
        return self                 

    def transform(self, X):
        raise NotImplementedError

    def fit_transform(self, X, y=None):
        return self.fit(X, y).transform(X)

    def __repr__(self):
        args = ', '.join(f'{k}={v!r}' for k, v in self.__dict__.items() if not k.endswith('_'))
        return f'{type(self).__name__}({args})'

class Pipeline(Step):

    def __init__(self, steps):
        self.steps = steps          

    def fit(self, X, y=None):
        self.fit_transform(X, y)
        return self

    def fit_transform(self, X, y=None):
        for _, step in self.steps:
            X = step.fit_transform(X, y)
        return X

    def transform(self, X):
        for _, step in self.steps:
            X = step.transform(X)
        return X

    def __getitem__(self, name):
        return dict(self.steps)[name]

GK_ATTRS = ['kiper_menyelam', 'kiper_menangkap', 'kiper_menendang', 'kiper_posisi', 'kiper_refleks']
MONEY = ['nilai_pasar', 'gaji', 'klausul_pelepasan']
PROFILE = ['potensi', 'usia', 'tinggi_cm', 'berat_kg', 'level_liga', 'kaki_lemah',
           'gerakan_skill', 'reputasi_internasional']
SKILLS = ['umpan_silang', 'penyelesaian', 'akurasi_sundulan', 'umpan_pendek', 'tendangan_voli',
          'skill_dribel', 'lengkung_bola', 'akurasi_tendangan_bebas', 'umpan_panjang',
          'kontrol_bola', 'akselerasi', 'kecepatan_sprint', 'kelincahan', 'reaksi',
          'keseimbangan', 'kekuatan_tembakan', 'lompatan', 'stamina', 'kekuatan',
          'tembakan_jarak_jauh', 'agresivitas', 'intersepsi', 'posisi_mental', 'visi',
          'penalti', 'ketenangan', 'kesadaran_menjaga', 'tekel_berdiri', 'tekel_meluncur']

# Data Cleaning 

class SentinelToNaN(Step):
    def __init__(self, columns, sentinel=-1, add_flag=True):
        self.columns = list(columns)
        self.sentinel = sentinel
        self.add_flag = add_flag

    def transform(self, X):
        X = X.copy()
        for c in self.columns:
            tidak_tersedia = X[c] == self.sentinel
            if self.add_flag:
                X[c + '_tidak_tersedia'] = tidak_tersedia.astype(float)
            X[c] = X[c].where(~tidak_tersedia)
        return X

class ClipRange(Step):
    def __init__(self, bounds):
        self.bounds = dict(bounds)   

    def transform(self, X):
        X = X.copy()
        for c, (lo, hi) in self.bounds.items():
            X[c] = X[c].clip(lo, hi)
        return X


class MedianImputer(Step):
    def __init__(self, columns=None):
        self.columns = columns      

    def fit(self, X, y=None):
        cols = self.columns or list(X.select_dtypes('number').columns)
        self.medians_ = X[cols].median()
        return self

    def transform(self, X):
        X = X.copy()
        cols = self.medians_.index
        X[cols] = X[cols].fillna(self.medians_)
        return X


class GoalkeeperAttributeImputer(Step):
    def transform(self, X):
        X = X.copy()
        rata_rata = X[GK_ATTRS].mean(axis=1)     # rata-rata per pemain
        for c in GK_ATTRS:
            X[c] = X[c].fillna(rata_rata)
        return X


class PositionImputer(Step):
    def __init__(self, gk_threshold=40.0, method='logistic'):
        self.gk_threshold = gk_threshold
        self.method = method

    def fit(self, X, y=None):
        self.med_ = X[SKILLS].median()
        known = X['posisi_utama'].notna()                 
        skills = X[SKILLS].fillna(self.med_)

        outfield = known & (X[GK_ATTRS].mean(axis=1) < self.gk_threshold)
        self.clf_ = None
        if self.method == 'logistic' and outfield.sum() > 0:
            self.clf_ = sk_make_pipeline(
                SkStandardScaler(),
                SkLogisticRegression(max_iter=1500, random_state=42)
            )
            self.clf_.fit(skills[outfield], X.loc[outfield, 'posisi_utama'])

        self.mu_, self.sd_ = skills.mean(), skills.std(ddof=0).replace(0, 1)
        Z = ((skills - self.mu_) / self.sd_).to_numpy()[known]
        pos = X.loc[known, 'posisi_utama'].to_numpy()
        self.positions_ = np.array(sorted(set(pos) - {'Kiper'}))
        self.centroids_ = np.vstack([Z[pos == p].mean(axis=0) for p in self.positions_])
        return self

    def transform(self, X):
        X = X.copy()
        pos = X['posisi_utama'].astype(object)    # object, juga saat seluruh kolom kosong
        X['posisi_diimputasi'] = pos.isna().astype(float)

        is_gk = X[GK_ATTRS].mean(axis=1) >= self.gk_threshold
        pos[pos.isna() & is_gk] = 'Kiper'

        miss = pos.isna()                        
        if miss.any():
            skills = X[SKILLS].fillna(self.med_)
            if self.clf_ is not None:
                pos[miss] = self.clf_.predict(skills[miss])
            else:
                Z = ((skills - self.mu_) / self.sd_).to_numpy()[miss]
                jarak = ((Z[:, None, :] - self.centroids_[None, :, :]) ** 2).sum(axis=2)
                pos[miss] = self.positions_[np.argmin(jarak, axis=1)]
        X['posisi_utama'] = pos
        return X


def iqr_outlier_counts(X, k=1.5):
    num = X.select_dtypes('number')
    q1, q3 = num.quantile(0.25), num.quantile(0.75)
    iqr = q3 - q1
    out = ((num < q1 - k * iqr) | (num > q3 + k * iqr)).sum()
    return out.sort_values(ascending=False)

#  Data Transformation

class Log1pTransform(Step):
    def __init__(self, columns='auto', skew_threshold=2.0, exclude=()):
        self.columns = columns
        self.skew_threshold = skew_threshold
        self.exclude = tuple(exclude)

    def fit(self, X, y=None):
        if self.columns != 'auto':
            self.columns_ = list(self.columns)
            return self
        num = X.select_dtypes('number')
        self.columns_ = [c for c in num.columns
                         if c not in self.exclude
                         and num[c].dropna().nunique() > 2          # bukan kolom 0/1
                         and num[c].dropna().skew() > self.skew_threshold
                         and num[c].min() >= 0]
        return self

    def transform(self, X):
        X = X.copy()
        for c in self.columns_:
            X[c] = np.log1p(X[c].clip(lower=0))
        return X


class PlayerFeatures(Step):
    def __init__(self, interactions=True, keeper_interactions=True):
        self.interactions = interactions
        self.keeper_interactions = keeper_interactions

    def fit(self, X, y=None):
        self.positions_ = sorted(X['posisi_utama'].dropna().unique())
        self.skill_means_ = {p: X.loc[X['posisi_utama'] == p, SKILLS].mean() for p in self.positions_}
        self.gk_means_ = X.loc[X['posisi_utama'] == 'Kiper', GK_ATTRS].mean()
        logged = X[['usia', 'potensi', 'level_liga'] + MONEY].copy()
        logged[MONEY] = np.log1p(logged[MONEY].clip(lower=0))
        self.centre_ = logged.mean()
        return self

    def transform(self, X):
        X = X.copy()
        for c in MONEY:
            X[c] = np.log1p(X[c].clip(lower=0))
        X['tipe_badan'] = X['tipe_badan'].str.split(' ').str[0]
        X['kaki_kiri'] = (X['kaki_dominan'] == 'Kiri').astype(float)
        X = X.drop(columns=['kaki_dominan'])

        d = {c: X[c] - self.centre_[c] for c in self.centre_.index}
        new = {
            'usia_kuadrat': d['usia'] ** 2,
            'potensi_x_usia': d['potensi'] * d['usia'],
            'nilai_pasar_x_usia': d['nilai_pasar'] * d['usia'],
            'klausul_x_usia': d['klausul_pelepasan'] * d['usia'],
            'nilai_pasar_x_liga': d['nilai_pasar'] * d['level_liga'],
            'gaji_x_liga': d['gaji'] * d['level_liga'],
        }
        if self.interactions:
            for p in self.positions_:
                flag = (X['posisi_utama'] == p).astype(float)
                for c in SKILLS:
                    new[f'{c}_x_{p}'] = (X[c] - self.skill_means_[p][c]) * flag
        if self.keeper_interactions:
            flag = (X['posisi_utama'] == 'Kiper').astype(float)
            for c in GK_ATTRS:
                new[f'{c}_x_Kiper'] = (X[c] - self.gk_means_[c]) * flag
        return pd.concat([X, pd.DataFrame(new, index=X.index)], axis=1)


class QuantileBinner(Step):
    def __init__(self, columns='auto', n_bins=10, output='onehot', keep_original=True,
                 max_distinct=2):
        self.columns = columns
        self.n_bins = n_bins
        self.output = output
        self.keep_original = keep_original
        self.max_distinct = max_distinct   # 'auto' melewati kolom dengan variasi <= angka ini

    def fit(self, X, y=None):
        if self.columns == 'auto':
            num = X.select_dtypes('number')
            cols = [c for c in num.columns if num[c].dropna().nunique() > self.max_distinct]
        else:
            cols = list(self.columns)
        qs = np.linspace(0, 1, self.n_bins + 1)[1:-1]
        self.edges_ = {c: np.unique(np.nanquantile(X[c].to_numpy(dtype=float), qs)) for c in cols}
        return self

    def transform(self, X):
        X = X.copy()
        new = {}
        for c, edges in self.edges_.items():
            v = X[c].to_numpy(dtype=float)
            b = np.searchsorted(edges, v, side='right').astype(float)   # nomor bin
            b[np.isnan(v)] = np.nan
            if self.output == 'ordinal':
                X[c] = b
            else:
                for k in range(len(edges) + 1):
                    new[f'{c}__bin{k}'] = (b == k).astype(float)
                if not self.keep_original:
                    X = X.drop(columns=c)
        if new:
            X = pd.concat([X, pd.DataFrame(new, index=X.index)], axis=1)
        return X


class OneHotEncoder(Step):
    def __init__(self, columns, missing_label='Tidak_Diketahui', drop_original=True):
        self.columns = list(columns)
        self.missing_label = missing_label
        self.drop_original = drop_original

    def fit(self, X, y=None):
        self.categories_ = {c: sorted(X[c].fillna(self.missing_label).unique()) for c in self.columns}
        return self

    def transform(self, X):
        X = X.copy()
        new = {}
        for c, cats in self.categories_.items():
            v = X[c].fillna(self.missing_label)
            for k in cats:
                new[f'{c}={k}'] = (v == k).astype(float)
        if self.drop_original:
            X = X.drop(columns=self.columns)
        return pd.concat([X, pd.DataFrame(new, index=X.index)], axis=1)


class StandardScaler(Step):
    def fit(self, X, y=None):
        self.mean_ = X.mean()
        self.std_ = X.std(ddof=0).replace(0, 1.0)     # hindari pembagian dengan 0
        return self

    def transform(self, X):
        return (X - self.mean_) / self.std_


class MinMaxScaler(Step):
    def fit(self, X, y=None):
        self.min_ = X.min()
        self.range_ = (X.max() - X.min()).replace(0, 1.0)
        return self

    def transform(self, X):
        return (X - self.min_) / self.range_

# Feature Selection 

class DropColumns(Step):
    def __init__(self, columns):
        self.columns = list(columns)

    def transform(self, X):
        return X.drop(columns=[c for c in self.columns if c in X.columns])


class CorrelationFilter(Step):
    def __init__(self, threshold=0.95):
        self.threshold = threshold

    def fit(self, X, y=None):
        corr = X.select_dtypes('number').corr().abs()
        cols = list(corr.columns)
        drop = set()
        for i, a in enumerate(cols):
            if a in drop:
                continue
            for b in cols[i + 1:]:
                if corr.loc[a, b] > self.threshold:
                    drop.add(b)
        self.dropped_ = sorted(drop)
        return self

    def transform(self, X):
        return X.drop(columns=self.dropped_)

# Dimensionality Reduction 

class PCA(Step):
    """Ringkas banyak kolom menjadi lebih sedikit."""

    def __init__(self, n_components=None):
        self.n_components = n_components

    def fit(self, X, y=None):
        A = np.asarray(X, dtype=float)
        self.mean_ = A.mean(axis=0)
        _, s, vt = np.linalg.svd(A - self.mean_, full_matrices=False)
        var = s ** 2 / (len(A) - 1)
        self.explained_variance_ratio_ = var / var.sum()
        k = self.n_components or len(s)
        if isinstance(k, float) and k < 1:
            k = int(np.searchsorted(np.cumsum(self.explained_variance_ratio_), k) + 1)
        self.components_ = vt[:k]
        return self

    def transform(self, X):
        Z = (np.asarray(X, dtype=float) - self.mean_) @ self.components_.T
        return pd.DataFrame(Z, columns=[f'PC{i + 1}' for i in range(Z.shape[1])],
                            index=getattr(X, 'index', None))

class MDLPDiscretizer(Step):
    # Supervised binning: split a numeric column where the information gain is highest (as in a
    # decision tree), repeat on both halves, and stop once the gain is too small to be worth an
    # extra bin under the Minimum Description Length rule.
    # Source: U. M. Fayyad and K. B. Irani, "Multi-Interval Discretization of Continuous-Valued
    # Attributes for Classification Learning", Proc. IJCAI, 1993, pp. 1022-1027
    def __init__(self, columns):
        self.columns = columns

    def fit(self, X, y=None):
        y = np.asarray(y)
        self.cuts_ = {}
        for c in self.columns:
            known = X[c].notna().to_numpy()
            order = np.argsort(X[c].to_numpy(dtype=float)[known], kind='stable')
            self.cuts_[c] = sorted(self._split(X[c].to_numpy(dtype=float)[known][order], y[known][order]))
        return self

    def _split(self, x, y):
        best = None
        for i in np.nonzero(x[1:] != x[:-1])[0] + 1:     # a cut can only sit between two different values
            e = (i * _entropy(y[:i]) + (len(y) - i) * _entropy(y[i:])) / len(y)
            if best is None or e < best[0]:
                best = (e, i)
        if best is None:
            return []
        e, i = best
        k, k1, k2 = len(np.unique(y)), len(np.unique(y[:i])), len(np.unique(y[i:]))
        gain = _entropy(y) - e
        delta = np.log2(3 ** k - 2) - (k * _entropy(y) - k1 * _entropy(y[:i]) - k2 * _entropy(y[i:]))
        if gain <= (np.log2(len(y) - 1) + delta) / len(y):
            return []
        return self._split(x[:i], y[:i]) + [(x[i - 1] + x[i]) / 2] + self._split(x[i:], y[i:])

    def transform(self, X):
        X = X.copy()
        for c, cuts in self.cuts_.items():
            bins = np.searchsorted(cuts, X[c].to_numpy(dtype=float), side='right').astype(float)
            bins[X[c].isna().to_numpy()] = np.nan
            X[c] = bins
        return X

def _entropy(y):
    p = np.bincount(y) / len(y)
    p = p[p > 0]
    return -np.sum(p * np.log2(p))

def forward_select(model_class, X_tr, y_tr, X_va, y_va, min_gain=0.001):
    # Naive Bayes counts two similar attributes as two separate pieces of evidence, so adding
    # every attribute makes it overconfident. Greedy forward selection keeps only the ones that
    # help, and stops once the validation AUC improves by less than min_gain.
    # Source: P. Langley and S. Sage, "Induction of Selective Bayesian Classifiers", Proc. UAI,
    # 1994, pp. 399-406
    selected, best = [], 0.0
    while True:
        scores = {}
        for c in X_tr.columns.difference(selected):
            model = model_class().fit(X_tr[selected + [c]], y_tr)
            scores[c] = roc_auc_score(y_va, model.predict_proba(X_va[selected + [c]])[:, 1])
        c = max(scores, key=scores.get)
        if scores[c] - best < min_gain:
            return selected
        selected.append(c)
        best = scores[c]
        print(f'  + {c:30s} auc {best:.4f}')
