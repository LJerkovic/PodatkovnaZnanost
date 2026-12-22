"""Zajedničke funkcije za evaluaciju unakrsnom validacijom (koriste se od faze 3 nadalje)."""
import pandas as pd
from joblib import Parallel, cpu_count, delayed
from sklearn.base import clone
from sklearn.metrics import (average_precision_score, f1_score, mean_absolute_error,
                             precision_score, r2_score, recall_score, roc_auc_score,
                             root_mean_squared_error)
from sklearn.model_selection import KFold, StratifiedKFold

from .data import RANDOM_STATE
from .preprocessing import EXTREME_SCORE_THRESHOLD

# Isti foldovi za sve eksperimente: razlike između varijanti tada su uparene po foldovima.
REG_CV = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
CLF_CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)


def cv_regression(pipe, X, y, cv=REG_CV):
    """Metrike po foldovima. Pipeline se u svakom foldu trenira samo na trening dijelu."""
    rows = []
    for tr, va in cv.split(X, y):
        model = clone(pipe).fit(X.iloc[tr], y.iloc[tr])
        y_va, pred = y.iloc[va], model.predict(X.iloc[va]).ravel()
        normal = (y_va <= EXTREME_SCORE_THRESHOLD).to_numpy()
        rows.append({"MAE": mean_absolute_error(y_va, pred),
                     "RMSE": root_mean_squared_error(y_va, pred),
                     "R2": r2_score(y_va, pred),
                     "MAE (bez ekstremnih)": mean_absolute_error(y_va[normal], pred[normal])})
    return pd.DataFrame(rows)


def cv_many(pipes, X, y, cv=REG_CV):
    """Evaluira više Pipelineova paralelno: {naziv: pipeline} -> {naziv: metrike po foldovima}.

    Koristi polovicu procesorskih jezgri. Rezultat je isti kao kod uzastopnog izvođenja.
    """
    n_jobs = max(1, cpu_count() // 2)
    results = Parallel(n_jobs=n_jobs, max_nbytes=None)(
        delayed(cv_regression)(p, X, y, cv) for p in pipes.values())
    return dict(zip(pipes, results))


def cv_classification(pipe, X, y, cv=CLF_CV, threshold=0.5):
    """Klasifikacijske metrike po foldovima (y je binarna oznaka)."""
    rows = []
    for tr, va in cv.split(X, y):
        model = clone(pipe).fit(X.iloc[tr], y.iloc[tr])
        proba, y_va = model.predict_proba(X.iloc[va])[:, 1], y.iloc[va]
        pred = (proba >= threshold).astype(int)
        rows.append({"preciznost": precision_score(y_va, pred, zero_division=0),
                     "odziv": recall_score(y_va, pred),
                     "F1": f1_score(y_va, pred),
                     "ROC-AUC": roc_auc_score(y_va, proba),
                     "PR-AUC": average_precision_score(y_va, proba)})
    return pd.DataFrame(rows)


def paired_difference(result, reference, metric="MAE"):
    """Prosjek i std. devijacija razlike (varijanta - referenca) po istim foldovima.

    Uparena razlika uklanja varijabilnost samih foldova, pa pouzdanije od usporedbe
    dvaju prosjeka pokazuje je li jedna varijanta dosljedno bolja od druge.
    """
    d = result[metric] - reference[metric]
    return d.mean(), d.std()
