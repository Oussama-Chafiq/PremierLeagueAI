"""Reproduce the notebook training process and save the model and its metrics.

Run from the project folder:   python -m ml.train_model

Outputs
    models/trained_model.pkl   selected pipeline, refitted on all data since 2000-01
    models/metrics.json        every figure shown by the web application
"""
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, log_loss, precision_score, recall_score)
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from ml.preprocessing import (MODEL_START, TEST_START, candidate_columns,
                              inconsistent_shots, load_matches, modelling_data,
                              select_features)

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / 'data' / 'dataset.csv'
MODEL_PATH = ROOT / 'models' / 'trained_model.pkl'
METRICS_PATH = ROOT / 'models' / 'metrics.json'
CLASSES = ['H', 'D', 'A']

# Model names as in the notebook (French) -> names shown in the application
LABELS = {'Régression logistique': 'Logistic Regression', 'KNN': 'K-Nearest Neighbors',
          'Arbre de décision': 'Decision Tree', 'Random Forest': 'Random Forest'}


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def candidates():
    """The four algorithms and hyperparameter grids of notebook section 7."""
    return {
        'Régression logistique': (LogisticRegression(max_iter=5000),
                                  {'clf__C': [0.001, 0.01, 0.1, 1, 10]}, True),
        'KNN': (KNeighborsClassifier(),
                {'clf__n_neighbors': [5, 15, 31, 51, 101, 151, 201]}, True),
        'Arbre de décision': (DecisionTreeClassifier(random_state=42),
                              {'clf__max_depth': [2, 3, 4, 5, 6, 8],
                               'clf__min_samples_leaf': [1, 20, 50]}, False),
        'Random Forest': (RandomForestClassifier(n_estimators=300, random_state=42),
                          {'clf__max_depth': [4, 6, 8],
                           'clf__min_samples_leaf': [5, 20]}, False),
    }


def search(pipeline, grid, cv, X, y):
    return GridSearchCV(pipeline, grid, cv=cv, scoring=['accuracy', 'f1_macro'],
                        refit='accuracy', return_train_score=True, n_jobs=-1).fit(X, y)


def validation_summary(g):
    r, i = g.cv_results_, g.best_index_
    return {'train_accuracy': float(r['mean_train_accuracy'][i]),
            'accuracy': float(r['mean_test_accuracy'][i]),
            'std': float(r['std_test_accuracy'][i]),
            'f1_macro': float(r['mean_test_f1_macro'][i])}


def test_scores(y_true, y_pred):
    opt = {'average': 'macro', 'zero_division': 0}
    return {'accuracy': float(accuracy_score(y_true, y_pred)),
            'precision': float(precision_score(y_true, y_pred, **opt)),
            'recall': float(recall_score(y_true, y_pred, **opt)),
            'f1': float(f1_score(y_true, y_pred, **opt)),
            'draw_recall': float(recall_score(y_true, y_pred, labels=['D'],
                                              average='macro', zero_division=0))}


def calibration(model, X, y, train_labels):
    """Extra check (not in the notebook): do predicted probabilities match reality?"""
    proba = model.predict_proba(X)
    classes = list(model.classes_)
    prior = np.array([(train_labels == c).mean() for c in classes])
    bins = [0, .2, .3, .4, .5, .6, .7, 1.0001]
    table = {}
    for c in CLASSES:
        p = proba[:, classes.index(c)]
        rows = []
        for low, high in zip(bins[:-1], bins[1:]):
            mask = (p >= low) & (p < high)
            if mask.sum() >= 20:      # small groups are not informative
                rows.append({'low': low, 'high': min(high, 1.0), 'matches': int(mask.sum()),
                             'predicted': float(p[mask].mean()),
                             'observed': float((y[mask] == c).mean())})
        table[c] = rows
    return {'log_loss': float(log_loss(y, proba, labels=classes)),
            'baseline_log_loss': float(log_loss(y, np.tile(prior, (len(y), 1)),
                                                labels=classes)),
            'bins': table}


def main():
    raw = pd.read_csv(DATASET, encoding='cp1252')
    df = load_matches(DATASET)
    print('Building the features...')
    data = modelling_data(df)
    all_columns = candidate_columns(data)

    train = data[data.Season < TEST_START]
    test = data[data.Season >= TEST_START]
    y_train, y_test = train.FTR, test.FTR
    features, removed = select_features(train, all_columns)
    X_train, X_test = train[features], test[features]

    cv = TimeSeriesSplit(n_splits=5)
    searches = {}
    for name, (model, grid, scale) in candidates().items():
        print(f'Cross-validation: {LABELS[name]}...')
        steps = [('imp', SimpleImputer(strategy='median'))]
        if scale:
            steps.append(('sc', StandardScaler()))
        steps.append(('clf', model))
        searches[name] = search(Pipeline(steps), grid, cv, X_train, y_train)

    # Selection on validation accuracy, before looking at the test set
    chosen = max(searches, key=lambda n: validation_summary(searches[n])['accuracy'])

    balanced = {}
    for name in ['Régression logistique', 'Arbre de décision', 'Random Forest']:
        pipe = clone(searches[name].best_estimator_).set_params(clf__class_weight='balanced')
        params = {k: [v] for k, v in searches[name].best_params_.items()}
        balanced[name] = search(pipe, params, cv, X_train, y_train)

    print('Evaluating on the test set...')
    models = []
    for group, is_balanced in [(searches, False), (balanced, True)]:
        for name, g in group.items():
            pred = g.predict(X_test)
            models.append({
                'name': LABELS[name] + (' (balanced)' if is_balanced else ''),
                'balanced': is_balanced,
                'selected': name == chosen and not is_balanced,
                'params': {k.replace('clf__', ''): v for k, v in g.best_params_.items()},
                'validation': validation_summary(g),
                'test': test_scores(y_test, pred),
                # rows = real result, columns = predicted result, order H, D, A
                'confusion': confusion_matrix(y_test, pred, labels=CLASSES).tolist()})

    references = [
        {'name': 'Reference: always home win',
         'test': test_scores(y_test, np.repeat('H', len(y_test)))},
        {'name': 'Reference: best-ranked team wins',
         'test': test_scores(y_test, np.where(test.H_rang <= test.A_rang, 'H', 'A'))}]

    final = searches[chosen].best_estimator_      # fitted on the training set only
    report = classification_report(y_test, final.predict(X_test), labels=CLASSES,
                                   zero_division=0, output_dict=True)
    importance = permutation_importance(final, X_test, y_test, n_repeats=20,
                                        random_state=42, scoring='accuracy')
    top = pd.Series(importance.importances_mean, index=features).nlargest(10)

    # Production model, as in the last cell of the notebook
    production = clone(final).fit(data[features], data.FTR)
    digest = file_hash(DATASET)
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump({'model': production, 'features': features, 'name': LABELS[chosen],
                 'sklearn_version': sklearn.__version__, 'dataset_sha256': digest,
                 'rows': len(data)}, MODEL_PATH)

    missing = raw.isna().sum()
    metrics = {
        'dataset': {
            'matches': len(raw), 'columns': raw.shape[1],
            'seasons': int(raw.Season.nunique()),
            'first_season': raw.Season.min(), 'last_season': raw.Season.max(),
            'first_date': df.DateTime.min().strftime('%d %B %Y'),
            'last_date': df.DateTime.max().strftime('%d %B %Y'),
            'teams': int(raw.HomeTeam.nunique()),
            'duplicates': int(raw.duplicated(['Season', 'HomeTeam', 'AwayTeam']).sum()),
            'inconsistent_matches': int(inconsistent_shots(raw).sum()),
            'missing_stats': int(missing['HS']),
            'missing_stats_pct': float(missing['HS'] / len(raw) * 100),
            'model_start': MODEL_START, 'model_matches': len(data)},
        'split': {
            'train': len(train), 'test': len(test),
            'train_seasons': f'{train.Season.min()} to {train.Season.max()}',
            'test_seasons': f'{test.Season.min()} to {test.Season.max()}',
            'train_distribution': {c: float((y_train == c).mean()) for c in CLASSES},
            'test_distribution': {c: float((y_test == c).mean()) for c in CLASSES},
            'test_counts': {c: int((y_test == c).sum()) for c in CLASSES}},
        'features': {'candidates': len(all_columns), 'kept': features,
                     'removed': [{'name': k, 'similar_to': v[0], 'correlation': v[1]}
                                 for k, v in removed.items()]},
        'models': models,
        'references': references,
        'selected': LABELS[chosen],
        'report': {c: report[c] for c in CLASSES},
        'importance': [{'feature': k, 'value': float(v)} for k, v in top.items()],
        'calibration': calibration(final, X_test, y_test.to_numpy(), y_train),
        'sklearn_version': sklearn.__version__,
        'dataset_sha256': digest}
    METRICS_PATH.write_text(json.dumps(metrics, indent=2, ensure_ascii=False),
                            encoding='utf-8')

    selected = next(m for m in models if m['selected'])
    print(f"\nSelected model     : {LABELS[chosen]} {selected['params']}")
    print(f"Validation accuracy: {selected['validation']['accuracy']:.4f}")
    print(f"Test accuracy      : {selected['test']['accuracy']:.4f}")
    print(f'Saved              : {MODEL_PATH.relative_to(ROOT)} and '
          f'{METRICS_PATH.relative_to(ROOT)}')


if __name__ == '__main__':
    main()
