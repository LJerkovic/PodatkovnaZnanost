"""Inženjerstvo značajki: stvaranje novih značajki i odabir stupaca.

Klase su sklearn transformeri, pa se koriste unutar Pipelinea i uče samo na trening podacima.
"""
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .data import KATEGORIJSKE, NUMERICKE, ORDINALNE
from .preprocessing import build_preprocessor

# Nove značajke po skupinama; svaka skupina odgovara jednoj hipotezi (vidi bilježnicu 03)
NOVE_ZNACAJKE = {
    "interakcije": ["Učenje × prisutnost", "Učenje × motivacija", "Učenje × resursi"],
    "kvadrati": ["Sati učenja²", "Prisutnost²", "Prethodni rezultati²"],
    "omjeri": ["Učenje / san", "Učenje / tjelesna aktivnost"],
    "indeksi": ["Indeks obitelji", "Indeks okoline", "Indeks truda"],
}

# Značajke bez doprinosa ijednom modelu (odabrano u fazi 3 na trening skupu)
NEVAZNE_ZNACAJKE = ("Sati sna", "Tip škole_Privatna", "Spol_Žensko")


class FeatureBuilder(TransformerMixin, BaseEstimator):
    """Iz izvornih stupaca računa nove značajke odabranih skupina.

    Računa se redak po redak. Jedino što se uči iz trening podataka su mod ordinalnih
    varijabli (za nedostajuće vrijednosti) te prosjeci i std. devijacije (za centriranje).
    """

    def __init__(self, groups=()):
        self.groups = groups

    def _ordinal_codes(self, X):
        return pd.DataFrame({c: X[c].fillna(self.modes_[c]).map({v: i for i, v in enumerate(lv)})
                             for c, lv in ORDINALNE.items()}, index=X.index).astype(float)

    def fit(self, X, y=None):
        self.modes_ = {c: X[c].mode()[0] for c in ORDINALNE}
        raw = pd.concat([X[NUMERICKE], self._ordinal_codes(X)], axis=1)
        self.mean_, self.std_ = raw.mean(), raw.std()
        self.names_ = [n for g in self.groups for n in NOVE_ZNACAJKE[g]]
        return self

    def transform(self, X):
        raw = pd.concat([X[NUMERICKE], self._ordinal_codes(X)], axis=1)
        z = (raw - self.mean_) / self.std_
        out = pd.DataFrame(index=X.index)
        # Interakcije i kvadrati računaju se iz centriranih vrijednosti kako ne bi bili
        # gotovo savršeno korelirani s izvornim značajkama.
        out["Učenje × prisutnost"] = z["Sati učenja"] * z["Prisutnost"]
        out["Učenje × motivacija"] = z["Sati učenja"] * z["Motivacija"]
        out["Učenje × resursi"] = z["Sati učenja"] * z["Pristup resursima"]
        for c in ["Sati učenja", "Prisutnost", "Prethodni rezultati"]:
            out[f"{c}²"] = z[c] ** 2
        out["Učenje / san"] = raw["Sati učenja"] / raw["Sati sna"]
        out["Učenje / tjelesna aktivnost"] = raw["Sati učenja"] / (raw["Tjelesna aktivnost"] + 1)
        out["Indeks obitelji"] = z[["Uključenost roditelja", "Pristup resursima",
                                    "Prihod obitelji", "Obrazovanje roditelja"]].mean(axis=1)
        out["Indeks okoline"] = (z["Kvaliteta nastavnika"] + z["Utjecaj vršnjaka"]
                                 - z["Udaljenost od kuće"]) / 3
        out["Indeks truda"] = z[["Sati učenja", "Prisutnost", "Instrukcije"]].mean(axis=1)
        return out[self.names_]

    def get_feature_names_out(self, input_features=None):
        return self.names_


class FeatureSet(TransformerMixin, BaseEstimator):
    """Predobrada iz faze 2 + nove značajke + (opcionalno) ručni odabir stupaca.

    groups: skupine novih značajki iz NOVE_ZNACAJKE
    keep:   zadrži samo navedene stupce (None = svi)
    drop:   izbaci navedene stupce
    Vraća DataFrame s čitljivim nazivima stupaca.
    """

    def __init__(self, groups=(), keep=None, drop=()):
        self.groups = groups
        self.keep = keep
        self.drop = drop

    def fit(self, X, y=None):
        columns = NUMERICKE + KATEGORIJSKE
        blocks = [("izvorne", build_preprocessor(), columns)]
        if self.groups:
            blocks.append(("nove", Pipeline([("izgradnja", FeatureBuilder(self.groups)),
                                             ("scaler", StandardScaler())]), columns))
        self.transformer_ = ColumnTransformer(blocks, verbose_feature_names_out=False)
        self.transformer_.set_output(transform="pandas").fit(X)
        available = list(self.transformer_.get_feature_names_out())
        unknown = set(self.keep or ()) | set(self.drop)
        unknown -= set(available)
        if unknown:
            raise ValueError(f"Nepoznati stupci: {sorted(unknown)}")
        kept = available if self.keep is None else list(self.keep)
        self.names_ = [c for c in kept if c not in self.drop]
        return self

    def transform(self, X):
        return self.transformer_.transform(X)[self.names_]

    def get_feature_names_out(self, input_features=None):
        return self.names_


def build_features(groups=(), keep=None, drop=()):
    """Kratica za FeatureSet, prvi korak (nakon uklanjanja ekstremnih) u Pipelineu modela."""
    return FeatureSet(groups=groups, keep=keep, drop=drop)
