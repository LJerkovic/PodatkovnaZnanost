# PodatkovnaZnanost

Ovaj repozitorij sadrži projekt izrađen u sklopu kolegija Podatkovna znanost, čiji je cilj analizirati uspješnost studenata na ispitu s obzirom na različite čimbenike koji mogu utjecati na njihove akademske rezultate.

## Skup podataka

- **Naziv:** Student Performance Factors
- **Izvor:** [Kaggle – lainguyn123/student-performance-factors](https://www.kaggle.com/datasets/lainguyn123/student-performance-factors)
- **Datoteka:** [`data/StudentPerformanceFactors.csv`](data/StudentPerformanceFactors.csv)
- **Veličina:** 6607 zapisa, 20 stupaca (19 značajki + ciljna varijabla `Exam_Score`)
- **Nazivi u bilježnicama:** stupci i kategorije prevedeni su na hrvatski odmah nakon učitavanja (npr. `Hours_Studied` → `Sati učenja`, `Exam_Score` → `Rezultat ispita`, `Low/Medium/High` → `Nisko/Srednje/Visoko`)

## Cilj i istraživačka pitanja

- **Regresija:** predviđanje rezultata ispita (`Rezultat ispita`).
- **Klasifikacija (dodatno):** predviđanje visokog rezultata (`Rezultat ispita >= 70`).

1. Koji čimbenici najviše utječu na rezultat ispita?
2. Jesu li čimbenici na koje učenik sam utječe važniji od socioekonomskih i obiteljskih?
3. Postižu li nelinearni i ansambl modeli bolje rezultate od linearnih?
4. Koliko je točno moguće predvidjeti rezultat i za koje učenike model najviše griješi?

## Struktura repozitorija

```
data/        skup podataka
notebooks/   Jupyter bilježnice po fazama projekta
src/         pomoćni Python moduli
  data.py            učitavanje, prijevod naziva, podjela na trening/test
  preprocessing.py   Pipeline predobrade (imputacija, kodiranje, skaliranje, uklanjanje ekstremnih rezultata)
  features.py        stvaranje novih značajki i odabir stupaca
  evaluation.py      unakrsna validacija i uparena usporedba modela
results/     slike i tablice s rezultatima
```

| Faza | Bilježnica | Status |
|---|---|---|
| 1. Definicija problema i EDA | [`notebooks/01_EDA.ipynb`](notebooks/01_EDA.ipynb) | ✅ |
| 2. Predobrada podataka | [`notebooks/02_Preprocessing.ipynb`](notebooks/02_Preprocessing.ipynb) | ✅ |
| 3. Inženjerstvo značajki | [`notebooks/03_Feature_Engineering.ipynb`](notebooks/03_Feature_Engineering.ipynb) | ✅ |
| 4. Modeliranje | `notebooks/04_Modeling.ipynb` | ⏳ |
| 5. Evaluacija | `notebooks/05_Evaluation.ipynb` | ⏳ |
| 6. Interpretacija i zaključak | `notebooks/06_Interpretation.ipynb` | ⏳ |

## Pokretanje

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook
```

Bilježnice se pokreću redom iz mape `notebooks/`. Sve slučajnosti kontrolirane su s `RANDOM_STATE = 42` radi reproducibilnosti. Podjela na trening (80 %) i test (20 %) radi se funkcijom `src.data.split_data()`, pa je ista u svim bilježnicama. Testni skup se ne koristi prije faze 5.

## Ključni nalazi EDA

- Najjači prediktori su **prisutnost na nastavi** (r = 0,58) i **sati učenja** (r = 0,45).
- Nedostajuće vrijednosti postoje u 3 kategorijske varijable (ukupno 3,5 % redaka), a duplikata nema.
- Jedan rezultat je 101 (izvan raspona), a 51 visok rezultat (79–101) nije objašnjiv značajkama.
- Značajke su međusobno nezavisne, a odnosi s ciljnom varijablom linearni i aditivni. Podaci su vrlo vjerojatno sintetički.
- Uz prag 70 klase su umjereno neuravnotežene (24,6 % pozitivnih).

## Ključni nalazi predobrade

- Ograničen jedan rezultat 101 → 100; imputacija modom; ordinalno kodiranje; standardizacija. Sve je u Pipelineu, pa nema curenja podataka.
- 41 neobjašnjivo visok rezultat u treningu uzrokuje ~95 % kvadratne pogreške. Njihovo uklanjanje **samo iz trening podataka** smanjuje MAE s 0,49 na 0,45.
- Strategije imputacije, kodiranja i skaliranja imaju zanemariv utjecaj na linearni model. Kod KNN-a skaliranje bez odabira značajki pogoršava rezultat.
- Balansiranje klasa (SMOTE, SMOTENC, over/undersampling, težine klasa) ne mijenja ROC-AUC, nego samo pomiče omjer preciznosti i odziva.
- SMOTE primijenjen prije unakrsne validacije lažno povećava F1 s 0,92 na 0,97 (demonstracija curenja podataka).

## Ključni nalazi inženjerstva značajki

- Zadržano je **16 od 19 značajki**. `Sati sna`, `Spol` i `Tip škole` ne doprinose nijednom modelu.
- Ridge je blizu granice zaokruživanja rezultata (MAE 0,28 naspram teorijskih 0,25, bez ekstremnih rezultata), pa mu interakcije, kvadrati, omjeri i indeksi ne pomažu.
- Složeni indeksi pomažu Random Forestu (MAE 1,06 → 0,88) i KNN-u, ali oba ostaju lošija od Ridgea (0,45).
- PCA ne pomaže jer su značajke nekorelirane (za 90 % varijance treba 14 od 19 komponenti).
- Ablacija: najviše doprinose prisutnost i sati učenja; čimbenici vezani uz učenika važniji su od obiteljskih.
