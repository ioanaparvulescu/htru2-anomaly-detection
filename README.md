# Detectarea nesupervizată a anomaliilor în HTRU2

## Prezentare

Proiectul compară PCA și Isolation Forest pentru detectarea candidaților pulsar anormali în setul HTRU2. Antrenarea modelelor este nesupervizată: eticheta este exclusă din intrări și este folosită doar la evaluarea pe validare/test și, pentru prag, la identificarea observațiilor normale din validare.

## Structura proiectului

- `data/HTRU_2.csv` — datele CSV fără antet; ultima coloană este eticheta binară.
- `data/Readme.txt` — descrierea setului de date și a celor opt caracteristici.
- `data/cerinte.md` — cerințele temei.
- `src/preprocess.py` — EDA, partiționare și transformări ajustate pe train.
- `src/models.py` — analiza sensibilității PCA și Isolation Forest.
- `src/evaluate.py` — alegerea pe validare, evaluarea finală și grafice.
- `results/` — tabele, matrice transformate și exemple de erori.
- `results/figures/` — graficele PNG.
- `raport.md` — raportul tehnic.

## Date

HTRU2 este disponibil în [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/372/htru2) (Rob Lyon, 2016). Descărcați arhiva oficială și plasați fișierul CSV cu 17.898 rânduri și 9 coloane la `data/HTRU_2.csv`. Fișierul trebuie să nu aibă antet: primele opt coloane sunt caracteristici continue, iar ultima este clasa (0 = RFI/zgomot, 1 = pulsar real).

## Instalare și reproducere

Din directorul proiectului, cu Python Launcher for Windows:

```powershell
py -m pip install -r requirements.txt
py src/preprocess.py
py src/models.py
py src/evaluate.py
```

Rulați pașii în această ordine. Scripturile folosesc semințele 42–46 pentru experimentele de modele și scriu rezultatele în `results/`. `evaluate.py` selectează configurațiile exclusiv după F1 pe validare, apoi raportează performanța testului.
