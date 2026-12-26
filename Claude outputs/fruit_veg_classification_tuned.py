"""Compare more features, more models and tuned settings.

All choices are made with 5-fold cross-validation on the TRAINING data.
The test data is used only once, at the end.
"""
from pathlib import Path
import pickle

import pandas as pd
from sklearn.ensemble import (ExtraTreesClassifier, GradientBoostingClassifier,
                              RandomForestClassifier)
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

TARGET = 'freshness_not fresh'      # 1 = not fresh, 0 = fresh

# 1. Load and encode (same as before)
BASE = Path(__file__).resolve().parent
df = pd.read_csv(BASE / 'final_data.csv')
df = pd.get_dummies(df, drop_first=True, dtype=int)
indep_X = df.drop(columns=TARGET)
dep_Y = df[TARGET]

# 2. Same split as before, so the results can be compared
X_train, X_test, y_train, y_test = train_test_split(
    indep_X, dep_Y, test_size=0.25, random_state=0, stratify=dep_Y)

# 3. Models and the settings to try for each one
K = [6, 10, 15, 20, 'all']          # how many features to keep
searches = {
    'Logistic': (LogisticRegression(max_iter=2000, random_state=0),
                 {'select__k': K, 'model__C': [0.1, 1, 10]}),
    'SVM linear': (SVC(kernel='linear', random_state=0),
                   {'select__k': K, 'model__C': [0.1, 1]}),
    'SVM rbf': (SVC(kernel='rbf', random_state=0),
                {'select__k': K, 'model__C': [0.5, 1, 5], 'model__gamma': ['scale', 0.01]}),
    'Random forest': (RandomForestClassifier(n_estimators=200, random_state=0),
                      {'select__k': K, 'model__min_samples_leaf': [1, 3, 8]}),
    'Extra trees': (ExtraTreesClassifier(n_estimators=200, random_state=0),
                    {'select__k': K, 'model__min_samples_leaf': [1, 3, 8]}),
    'Gradient boosting': (GradientBoostingClassifier(subsample=0.8, random_state=0),
                          {'select__k': K, 'model__learning_rate': [0.05, 0.1], 'model__max_depth': [2, 3]}),
    'XGBoost': (XGBClassifier(n_estimators=200, subsample=0.8, random_state=0, n_jobs=1),
                {'select__k': K, 'model__learning_rate': [0.03, 0.1], 'model__max_depth': [2, 4]}),
}
folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)


def make_pipe(model):
    return Pipeline([('minmax', MinMaxScaler()), ('select', SelectKBest(chi2)),
                     ('scale', StandardScaler()), ('model', model)])


if __name__ == '__main__':
    # 4. Tune every model on the training data only
    rows, best_pipes, by_k = [], {}, {}
    for name, (model, grid) in searches.items():
        search = GridSearchCV(make_pipe(model), grid, cv=folds, scoring='accuracy', n_jobs=-1)
        search.fit(X_train, y_train)
        i = search.best_index_
        rows.append({'Model': name, 'CV accuracy': search.best_score_,
                     '+/-': search.cv_results_['std_test_score'][i],
                     'Features': search.best_params_['select__k'],
                     'Settings': {k[7:]: v for k, v in search.best_params_.items() if k != 'select__k'}})
        best_pipes[name] = search.best_estimator_
        cv = pd.DataFrame({'k': [str(p['select__k']) for p in search.cv_results_['params']],
                           'score': search.cv_results_['mean_test_score']})
        by_k[name] = cv.groupby('k', sort=False)['score'].max()
        print('done:', name, flush=True)

    table = pd.DataFrame(rows).sort_values('CV accuracy', ascending=False).set_index('Model')
    print('\nCross-validation on the training data')
    print(table.round(4).to_string())
    print('\nBest CV accuracy for each number of features')
    print(pd.DataFrame(by_k).T.round(4).to_string())

    # 5. Pick the best model from cross-validation, then check the test data once
    best = table.index[0]
    y_pred = best_pipes[best].predict(X_test)
    print(f'\nBest model: {best}')
    print('Features used:', indep_X.columns[best_pipes[best]['select'].get_support()].tolist())
    print(f'Test accuracy: {accuracy_score(y_test, y_pred):.4f}   F1 (not fresh): {f1_score(y_test, y_pred):.4f}')
    print(confusion_matrix(y_test, y_pred))
    print(classification_report(y_test, y_pred, target_names=['fresh', 'not fresh']))

    # 6. Save under a NEW name, so the model used by the Flask app is not replaced
    with open(BASE / 'freshness_model_tuned.sav', 'wb') as f:
        pickle.dump({'model': best_pipes[best], 'name': best, 'columns': indep_X.columns.tolist()}, f)
    print('Saved: freshness_model_tuned.sav')
