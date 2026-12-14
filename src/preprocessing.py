"""Gradivni blokovi za predobradu podataka.

Sve transformacije koje uče nešto iz podataka (imputacija, kodiranje, skaliranje) nalaze se
u sklearn Pipelineu / ColumnTransformeru. Tako se uče samo na trening podacima (odnosno na
trening dijelu svakog folda unakrsne validacije) i nema curenja podataka.
"""
import numpy as np
from imblearn import FunctionSampler
from sklearn.compose import ColumnTransformer
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (MinMaxScaler, OneHotEncoder, OrdinalEncoder,
                                   RobustScaler, StandardScaler)

from .data import BINARNE, NUMERICKE, ORDINALNE, S_NEDOSTAJUCIMA

EXTREME_SCORE_THRESHOLD = 78  # iznad ovoga su "neobjašnjivo visoki" rezultati (faza 1)

SCALERS = {
    "standard": StandardScaler,
    "minmax": MinMaxScaler,
    "robust": RobustScaler,
    None: None,
}


def _scaler(name):
    cls = SCALERS[name]
    return "passthrough" if cls is None else cls()


def build_preprocessor(imputation="mode", encoding="ordinal", scaler="standard"):
    """Gradi ColumnTransformer za predobradu.

    imputation:
        "mode"      – nedostajuće vrijednosti zamjenjuju se najčešćom kategorijom
        "indicator" – kao "mode", ali se dodaje i binarni stupac "vrijednost je nedostajala"
        "unknown"   – nedostajuće vrijednosti postaju zasebna kategorija "Nepoznato"
                      (ti stupci se tada kodiraju one-hot jer "Nepoznato" nema mjesto u poretku)
    encoding:
        "ordinal" – ordinalne varijable kodiraju se brojevima 0, 1, 2 prema poretku
        "onehot"  – ordinalne varijable kodiraju se one-hot (po jedan stupac za svaku kategoriju)
        Binarne varijable (Da/Ne, Javna/Privatna, ...) uvijek su jedan stupac 0/1.
    scaler: "standard", "minmax", "robust" ili None.
            Primjenjuje se na numeričke značajke i na ordinalne kodove (one-hot stupci ostaju 0/1).
    """
    fill = "most_frequent" if imputation in ("mode", "indicator") else "constant"
    imputer = lambda: SimpleImputer(strategy=fill, fill_value="Nepoznato")  # noqa: E731

    ordinal_cols = list(ORDINALNE)
    onehot_cols = []
    if encoding == "onehot":
        onehot_cols, ordinal_cols = ordinal_cols, []
    elif imputation == "unknown":
        # "Nepoznato" se ne može smjestiti u poredak Nisko < Srednje < Visoko
        ordinal_cols = [c for c in ordinal_cols if c not in S_NEDOSTAJUCIMA]
        onehot_cols = [c for c in S_NEDOSTAJUCIMA if c in ORDINALNE]

    transformers = [("num", _scaler(scaler), NUMERICKE)]
    if ordinal_cols:
        transformers.append(("ord", Pipeline([
            ("imputer", imputer()),
            ("encoder", OrdinalEncoder(categories=[ORDINALNE[c] for c in ordinal_cols])),
            ("scaler", _scaler(scaler)),
        ]), ordinal_cols))
    if onehot_cols:
        transformers.append(("ohe", Pipeline([
            ("imputer", imputer()),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), onehot_cols))
    transformers.append(("bin", OneHotEncoder(categories=list(BINARNE.values()), drop="first",
                                              sparse_output=False), list(BINARNE)))
    if imputation == "indicator":
        transformers.append(("missing", MissingIndicator(features="all"), S_NEDOSTAJUCIMA))

    return ColumnTransformer(transformers, verbose_feature_names_out=False)


def remove_extreme_scores(X, y, threshold=EXTREME_SCORE_THRESHOLD):
    """Uklanja učenike s neobjašnjivo visokim rezultatom (> threshold)."""
    mask = np.asarray(y) <= threshold
    return X[mask], y[mask]


def drop_incomplete_rows(X, y):
    """Uklanja retke s barem jednom nedostajućom vrijednošću."""
    mask = ~X.isna().any(axis=1).to_numpy()
    return X[mask], np.asarray(y)[mask]


def extreme_score_remover(threshold=EXTREME_SCORE_THRESHOLD):
    """imblearn sampler: uklanja ekstremne rezultate SAMO pri treniranju (fit).

    Pri predviđanju (validacijski/testni skup) sampler ne radi ništa, pa se model
    i dalje evaluira na svim učenicima, uključujući one s ekstremnim rezultatima.
    """
    return FunctionSampler(func=remove_extreme_scores, kw_args={"threshold": threshold},
                           validate=False)


def incomplete_row_dropper():
    """imblearn sampler: uklanja nepotpune retke SAMO iz trening podataka."""
    return FunctionSampler(func=drop_incomplete_rows, validate=False)
