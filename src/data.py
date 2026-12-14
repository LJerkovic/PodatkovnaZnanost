"""Učitavanje skupa podataka, prijevod na hrvatski i podjela na trening i test skup.

Svi notebooki (od faze 2 nadalje) koriste ove funkcije kako bi radili s istim
nazivima stupaca i, što je najvažnije, s ISTOM podjelom na trening i test skup.
"""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42
TEST_SIZE = 0.2
DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "StudentPerformanceFactors.csv"

TARGET = "Rezultat ispita"
HIGH_SCORE_THRESHOLD = 70  # prag za klasifikacijsku varijantu ("visok rezultat")

NAZIVI = {
    "Hours_Studied": "Sati učenja",
    "Attendance": "Prisutnost",
    "Parental_Involvement": "Uključenost roditelja",
    "Access_to_Resources": "Pristup resursima",
    "Extracurricular_Activities": "Izvannastavne aktivnosti",
    "Sleep_Hours": "Sati sna",
    "Previous_Scores": "Prethodni rezultati",
    "Motivation_Level": "Motivacija",
    "Internet_Access": "Pristup internetu",
    "Tutoring_Sessions": "Instrukcije",
    "Family_Income": "Prihod obitelji",
    "Teacher_Quality": "Kvaliteta nastavnika",
    "School_Type": "Tip škole",
    "Peer_Influence": "Utjecaj vršnjaka",
    "Physical_Activity": "Tjelesna aktivnost",
    "Learning_Disabilities": "Teškoće u učenju",
    "Parental_Education_Level": "Obrazovanje roditelja",
    "Distance_from_Home": "Udaljenost od kuće",
    "Gender": "Spol",
    "Exam_Score": "Rezultat ispita",
}
_RAZINA = {"Low": "Nisko", "Medium": "Srednje", "High": "Visoko"}
_DA_NE = {"Yes": "Da", "No": "Ne"}
VRIJEDNOSTI = {
    "Uključenost roditelja": _RAZINA,
    "Pristup resursima": _RAZINA,
    "Motivacija": _RAZINA,
    "Prihod obitelji": _RAZINA,
    "Kvaliteta nastavnika": _RAZINA,
    "Izvannastavne aktivnosti": _DA_NE,
    "Pristup internetu": _DA_NE,
    "Teškoće u učenju": _DA_NE,
    "Tip škole": {"Public": "Javna", "Private": "Privatna"},
    "Utjecaj vršnjaka": {"Negative": "Negativan", "Neutral": "Neutralan", "Positive": "Pozitivan"},
    "Obrazovanje roditelja": {"High School": "Srednja škola", "College": "Fakultet",
                              "Postgraduate": "Poslijediplomski studij"},
    "Udaljenost od kuće": {"Near": "Blizu", "Moderate": "Srednje", "Far": "Daleko"},
    "Spol": {"Male": "Muško", "Female": "Žensko"},
}

# Podjela značajki prema vrsti (određeno u fazi 1 – EDA)
NUMERICKE = ["Sati učenja", "Prisutnost", "Sati sna", "Prethodni rezultati",
             "Instrukcije", "Tjelesna aktivnost"]
_RAZINE = ["Nisko", "Srednje", "Visoko"]
# Ordinalne varijable: redoslijed kategorija od "najlošije" prema "najboljoj"
ORDINALNE = {
    "Uključenost roditelja": _RAZINE,
    "Pristup resursima": _RAZINE,
    "Motivacija": _RAZINE,
    "Prihod obitelji": _RAZINE,
    "Kvaliteta nastavnika": _RAZINE,
    "Utjecaj vršnjaka": ["Negativan", "Neutralan", "Pozitivan"],
    "Obrazovanje roditelja": ["Srednja škola", "Fakultet", "Poslijediplomski studij"],
    "Udaljenost od kuće": ["Blizu", "Srednje", "Daleko"],
}
# Nominalne (binarne) varijable – nemaju prirodan poredak. Prva kategorija je referentna
# (kodira se kao 0), a druga kao 1, npr. "Pristup internetu_Da" = 1 ako učenik ima internet.
BINARNE = {
    "Izvannastavne aktivnosti": ["Ne", "Da"],
    "Pristup internetu": ["Ne", "Da"],
    "Teškoće u učenju": ["Ne", "Da"],
    "Tip škole": ["Javna", "Privatna"],
    "Spol": ["Muško", "Žensko"],
}
NOMINALNE = list(BINARNE)
KATEGORIJSKE = list(ORDINALNE) + NOMINALNE
# Stupci s nedostajućim vrijednostima (faza 1)
S_NEDOSTAJUCIMA = ["Obrazovanje roditelja", "Kvaliteta nastavnika", "Udaljenost od kuće"]


def load_data(path=DATA_PATH, clip_target=True):
    """Učitava CSV, prevodi nazive stupaca i kategorija na hrvatski.

    clip_target=True ograničava rezultat ispita na najviše 100 bodova (jedan zapis ima 101).
    To je ispravak očite pogreške koji se radi zasebno za svaki redak i ne uči ništa iz
    ostatka podataka, pa ga je sigurno napraviti prije podjele na trening i test skup.
    """
    df_izvorni = pd.read_csv(path)
    df = df_izvorni.rename(columns=NAZIVI)
    for col, prijevod in VRIJEDNOSTI.items():
        df[col] = df[col].map(prijevod, na_action="ignore")
    assert df.isna().sum().sum() == df_izvorni.isna().sum().sum(), "prijevod je stvorio NaN"
    if clip_target:
        df[TARGET] = df[TARGET].clip(upper=100)
    return df


def high_score_label(y, threshold=HIGH_SCORE_THRESHOLD):
    """Binarna ciljna varijabla za klasifikacijsku varijantu: 1 = visok rezultat."""
    return (y >= threshold).astype(int)


def split_data(df, test_size=TEST_SIZE, random_state=RANDOM_STATE):
    """Dijeli podatke na trening i test skup (80/20).

    Podjela je stratificirana prema binarnoj oznaci visokog rezultata, tako da je omjer
    klasa jednak u oba skupa. Ista podjela koristi se i za regresiju i za klasifikaciju.
    Vraća X_train, X_test, y_train, y_test (y je numerički rezultat ispita).
    """
    X = df.drop(columns=TARGET)
    y = df[TARGET]
    return train_test_split(X, y, test_size=test_size, random_state=random_state,
                            stratify=high_score_label(y))
