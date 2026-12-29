"""Rebuild the customer churn analysis from the two local course CSV files."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

SEED = 42


def merge_customers(left, right):
    for frame in (left, right):
        ids = frame['customerID']
        if ids.isna().any() or ids.duplicated().any() or ids.astype(str).str.strip().eq('').any():
            raise ValueError('Each file must contain unique, non-empty customer IDs.')
    if set(left.customerID) != set(right.customerID):
        raise ValueError('The customer ID sets differ.')
    data = left.merge(right, on='customerID', validate='one_to_one').drop(columns='customerID')
    y = data.pop('Churn').map({'Yes': 1, 'No': 0})
    if y.isna().any() or y.nunique() != 2:
        raise ValueError('Churn must contain both Yes and No, with no other values.')
    data['TotalCharges'] = pd.to_numeric(data.TotalCharges.replace(r'^\s*$', np.nan, regex=True))
    return data, y


def pipeline(model, columns):
    numeric = ['SeniorCitizen', 'tenure', 'MonthlyCharges', 'TotalCharges']
    categorical = [c for c in columns if c not in numeric]
    prep = ColumnTransformer([
        ('numbers', make_pipeline(SimpleImputer(strategy='median', add_indicator=True),
                                  StandardScaler()), numeric),
        ('categories', make_pipeline(SimpleImputer(strategy='most_frequent'),
                                     OneHotEncoder(handle_unknown='ignore', sparse_output=False)),
         categorical)
    ])
    return make_pipeline(prep, model)


def shortlist(y, scores, fraction):
    count = max(1, int(len(y) * fraction))
    selected = np.argsort(-np.asarray(scores), kind='stable')[:count]
    hits = int(np.asarray(y)[selected].sum())
    return dict(reviewed=count, churners_found=hits, false_positives=count-hits,
                precision=hits/count, recall=hits/int(y.sum()), lift=hits/count/float(y.mean()))


def run(folder, out):
    X, y = merge_customers(*(pd.read_csv(folder / f'TelcomCustomer-Churn_{i}.csv') for i in [1, 2]))
    train, test, yt, yh = train_test_split(X, y, test_size=.20, random_state=SEED, stratify=y)
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    models = {
        'Majority': DummyClassifier(strategy='prior'),
        'Logistic regression': LogisticRegression(max_iter=2000, random_state=SEED),
        'Decision tree': DecisionTreeClassifier(max_depth=5, min_samples_leaf=20, random_state=SEED),
        'Random forest': RandomForestClassifier(n_estimators=150, min_samples_leaf=5, random_state=SEED),
        'AdaBoost': AdaBoostClassifier(n_estimators=80, random_state=SEED),
        'Gradient boosting': GradientBoostingClassifier(n_estimators=100, max_depth=2, random_state=SEED)
    }
    rows = []
    for name, model in models.items():
        scores = cross_val_score(pipeline(model, X.columns), train, yt, cv=cv,
                                 scoring='average_precision', error_score='raise')
        rows.append(dict(model=name, mean_ap=scores.mean(), sd_ap=scores.std(ddof=1)))
    comparison = pd.DataFrame(rows).sort_values('mean_ap', ascending=False)
    winner = comparison.iloc[0].model
    fitted = pipeline(models[winner], X.columns).fit(train, yt)
    score = fitted.predict_proba(test)[:, 1]
    pred = (score >= .5).astype(int)
    summary = dict(customers=len(X), churned=int(y.sum()), missing_total=int(X.TotalCharges.isna().sum()),
                   training=len(train), test=len(test), test_churners=int(yh.sum()), selected=winner,
                   average_precision=average_precision_score(yh, score), roc_auc=roc_auc_score(yh, score),
                   accuracy=accuracy_score(yh, pred), precision=precision_score(yh, pred, zero_division=0),
                   recall=recall_score(yh, pred), f1=f1_score(yh, pred),
                   confusion_matrix=confusion_matrix(yh, pred, labels=[0,1]).tolist(),
                   review_top_20_pct=shortlist(yh, score, .2))
    out.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(out/'comparison.csv', index=False, float_format='%.8f')
    (out/'holdout.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(comparison.to_string(index=False))
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('data', type=Path, help='Folder containing both telecom CSVs')
    cli.add_argument('--out', type=Path, default=Path('results'))
    args = cli.parse_args()
    run(args.data, args.out)
