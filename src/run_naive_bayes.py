from pathlib import Path
import numpy as np
import pandas as pd
from src import preprocessing as pp
from src.models.naive_bayes import NaiveBayes

DATA = Path('data/classification')
OUT = Path('output/classification')
SEED = 42
TRAIN_FRAC = 0.8
MAX_CATEGORIES = 10    # NaiveBayes treats columns with at most this many distinct values as categorical

def continuous_columns(X):
    # the columns NaiveBayes models as Gaussian
    return [c for c in X.columns if X[c].nunique() > MAX_CATEGORIES]

def build_steps(X, variant):
    cont = continuous_columns(X)
    if variant == 'baseline':
        return []
    if variant == 'log1p':
        # discrete columns are counted per category, so a log transform changes nothing there
        return [('log', pp.Log1pTransform(columns='auto', exclude=[c for c in X.columns if c not in cont]))]
    if variant == 'binning':
        # many features pile up at 0 and are far from Gaussian, so bin numbers are counted as categories instead
        return [('bin', pp.QuantileBinner(columns=cont, n_bins=10, output='ordinal'))]
    if variant == 'log1p+binning':
        return build_steps(X, 'log1p') + build_steps(X, 'binning')
    raise ValueError(variant)

def evaluate(y_true, y_pred):
    tp = np.sum((y_pred == 1) & (y_true == 1))
    fp = np.sum((y_pred == 1) & (y_true == 0))
    fn = np.sum((y_pred == 0) & (y_true == 1))
    tn = np.sum((y_pred == 0) & (y_true == 0))
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {'accuracy': (tp + tn) / len(y_true), 'precision': prec, 'recall': rec, 'f1': f1,
            'cm': np.array([[tn, fp], [fn, tp]])}

def fit_predict(X_tr, y_tr, X_te, variant):
    pipe = pp.Pipeline(build_steps(X_tr, variant))
    X_tr = pipe.fit_transform(X_tr, y_tr)
    X_te = pipe.transform(X_te)
    model = NaiveBayes(max_categories=MAX_CATEGORIES).fit(X_tr, y_tr)
    return model, X_te

train = pd.read_csv(DATA / 'train.csv')
test = pd.read_csv(DATA / 'test.csv')
X = train.drop(columns=['id', 'target'])
y = train['target'].to_numpy()

idx = np.random.default_rng(SEED).permutation(len(X))
cut = int(TRAIN_FRAC * len(X))
tr, va = idx[:cut], idx[cut:]

results = {}
for variant in ['baseline', 'log1p', 'binning', 'log1p+binning']:
    model, X_va = fit_predict(X.iloc[tr], y[tr], X.iloc[va], variant)
    results[variant] = evaluate(y[va], model.predict(X_va))

table = pd.DataFrame({v: {k: m for k, m in r.items() if k != 'cm'} for v, r in results.items()}).T
print(table.round(4).to_string())

best = table['f1'].idxmax()
print(f'\nBest: {best}')
print('Confusion matrix (rows = actual, columns = predicted):')
print(pd.DataFrame(results[best]['cm'], index=['actual 0', 'actual 1'], columns=['pred 0', 'pred 1']))

model, X_test = fit_predict(X, y, test.drop(columns=['id']), best)
proba = model.predict_proba(X_test)[:, list(model.classes_).index(1)]
OUT.mkdir(parents=True, exist_ok=True)
path = OUT / 'submission_naive_bayes.csv'
pd.DataFrame({'id': test['id'], 'target': proba}).to_csv(path, index=False)
print(f'\nSubmission saved to {path}')