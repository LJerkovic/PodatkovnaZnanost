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
results/     slike i tablice s rezultatima
```

| Faza | Bilježnica | Status |
|---|---|---|
| 1. Definicija problema i EDA | [`notebooks/01_EDA.ipynb`](notebooks/01_EDA.ipynb) | ✅ |
| 2. Predobrada podataka | `notebooks/02_Preprocessing.ipynb` | ⏳ |
| 3. Inženjerstvo značajki | `notebooks/03_Feature_Engineering.ipynb` | ⏳ |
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

Bilježnice se pokreću redom iz mape `notebooks/`. Sve slučajnosti kontrolirane su s `RANDOM_STATE = 42` radi reproducibilnosti.

## Ključni nalazi EDA

- Najjači prediktori su **prisutnost na nastavi** (r = 0,58) i **sati učenja** (r = 0,45).
- Nedostajuće vrijednosti postoje u 3 kategorijske varijable (ukupno 3,5 % redaka), a duplikata nema.
- Jedan rezultat je 101 (izvan raspona), a 51 visok rezultat (79–101) nije objašnjiv značajkama.
- Značajke su međusobno nezavisne, a odnosi s ciljnom varijablom linearni i aditivni. Podaci su vrlo vjerojatno sintetički.
- Uz prag 70 klase su umjereno neuravnotežene (24,6 % pozitivnih).
