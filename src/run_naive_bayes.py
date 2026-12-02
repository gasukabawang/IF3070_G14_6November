from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import CategoricalNB
from src import preprocessing as pp
from src.models.naive_bayes import NaiveBayes
from src.visualization import plot_feature_graph

DATA = Path('data/classification')
OUT = Path('output/classification')
SEED = 42

def report(y, proba):
    return {'accuracy': accuracy_score(y, proba >= 0.5), 'f1': f1_score(y, proba >= 0.5),
            'roc_auc': roc_auc_score(y, proba)}

train = pd.read_csv(DATA / 'train.csv', dtype={'id': str})
test = pd.read_csv(DATA / 'test.csv', dtype={'id': str})
X = train.drop(columns=['id', 'target'])
y = train['target'].to_numpy()
continuous = [c for c in X.columns if X[c].nunique() > 10]

X_tr, X_va, y_tr, y_va = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
mdlp = pp.MDLPDiscretizer(continuous).fit(X_tr, y_tr)
X_tr_bin, X_va_bin = mdlp.transform(X_tr), mdlp.transform(X_va)

# the selection uses a split of the training part only, so the validation score stays honest
X_fit, X_sel, y_fit, y_sel = train_test_split(X_tr_bin, y_tr, test_size=0.25, stratify=y_tr, random_state=SEED)
print('Forward selection:')
selected = pp.forward_select(NaiveBayes, X_fit, y_fit, X_sel, y_sel)

results = {}
model = NaiveBayes().fit(X_tr, y_tr)
results['NaiveBayes (raw values)'] = report(y_va, model.predict_proba(X_va)[:, 1])
model = NaiveBayes().fit(X_tr_bin, y_tr)
results['NaiveBayes + MDLP'] = report(y_va, model.predict_proba(X_va_bin)[:, 1])
model = NaiveBayes().fit(X_tr_bin[selected], y_tr)
results['NaiveBayes + MDLP + selection'] = report(y_va, model.predict_proba(X_va_bin[selected])[:, 1])

# CategoricalNB needs codes 0, 1, 2, ...; missing values get a code of their own
codes = pd.concat([X_tr_bin[selected], X_va_bin[selected]]).fillna(-999).apply(lambda s: s.rank(method='dense') - 1).astype(int)
sk = CategoricalNB(min_categories=codes.max().to_numpy() + 1).fit(codes.iloc[:len(X_tr)], y_tr)
results['sklearn CategoricalNB (same attributes)'] = report(y_va, sk.predict_proba(codes.iloc[len(X_tr):])[:, 1])
print(f'\nValidation ({len(y_va)} rows), {len(selected)} of {X.shape[1]} attributes selected:')
print(pd.DataFrame(results).T.round(4).to_string())

mdlp = pp.MDLPDiscretizer(continuous).fit(X, y)
model = NaiveBayes().fit(mdlp.transform(X)[selected], y)
path = model.save(OUT / 'models' / 'naive_bayes.pkl')
model = NaiveBayes.load(path)
proba = model.predict_proba(mdlp.transform(test.drop(columns=['id']))[selected])[:, 1]
pd.DataFrame({'id': test['id'], 'target': proba}).to_csv(OUT / 'submission_naive_bayes.csv', index=False)
plot_feature_graph(mdlp.transform(X), y, OUT / 'naive_bayes_graph.png', selected)
print(f'\nSaved {path}, the submission, and the graph to {OUT}')
