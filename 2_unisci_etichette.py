# 2_unisci_etichette.py
# Scopo: unire le etichette delle tre annotatrici, risolvere i casi dubbi,
# pulire il rumore e dividere i dati in training (80%) e test (20%).

import sys                                             # serve per fermare il programma
import pandas as pd                                    # tabelle di dati
from sklearn.model_selection import train_test_split   # divisione training/test

NOMI = ["giuliab", "giuliam", "martinaz"]

# --- 1. Caricare i tre file etichettati ---
fogli = {}
for nome in NOMI:
    df = pd.read_csv(f"data/etichettato_{nome}.csv", dtype=str)  # leggiamo tutto come testo
    df = df[["id", "headline", "etichetta"]]                     # teniamo solo le colonne utili
    df["etichetta"] = df["etichetta"].fillna("0").str.strip()    # cella vuota = 0
    df.loc[df["etichetta"] == "", "etichetta"] = "0"
    df["id"] = df["id"].astype(int)
    fogli[nome] = df

# --- 2. Titoli comuni (id 1-50): accordo ed etichetta a maggioranza ---
comuni = fogli["giuliab"].query("id <= 50")[["id", "headline"]]
for nome in NOMI:
    etichette = fogli[nome].query("id <= 50")[["id", "etichetta"]].rename(columns={"etichetta": nome})
    comuni = comuni.merge(etichette, on="id")

uguali = (comuni["giuliab"] == comuni["giuliam"]) & (comuni["giuliam"] == comuni["martinaz"])
print(f"Titoli comuni con etichetta identica: {uguali.sum()} su {len(comuni)}")

def maggioranza(riga):
    voti = [riga[n] for n in NOMI if riga[n] in ("0", "1")]   # ignoriamo i "?"
    if voti.count("1") > voti.count("0"):
        return "1"
    if voti.count("0") > voti.count("1"):
        return "0"
    return "?"                                                # pareggio o solo "?": decidiamo insieme

comuni["etichetta"] = comuni.apply(maggioranza, axis=1)
comuni = comuni[["id", "headline", "etichetta"]]

# --- 3. Unire i titoli comuni con le parti individuali ---
parti = [fogli[n].query("id > 50") for n in NOMI]
dati = pd.concat([comuni] + parti, ignore_index=True)
print("Titoli totali:", len(dati))

# --- 4. Applicare le decisioni prese insieme sui casi dubbi ---
decisioni = pd.read_csv("data/decisioni_dubbi.csv", dtype=str)
mappa = dict(zip(decisioni["id"].astype(int), decisioni["etichetta"].str.strip()))
dati["etichetta"] = dati.apply(lambda r: mappa.get(r["id"], r["etichetta"]), axis=1)

rimasti = dati[dati["etichetta"] == "?"]
if len(rimasti) > 0:
    print(f"\nATTENZIONE: {len(rimasti)} titoli hanno ancora '?'.")
    print("Decideteli insieme e aggiungeteli a data/decisioni_dubbi.csv:")
    for _, r in rimasti.iterrows():
        print(f"   id {r['id']}: {r['headline']}")
    sys.exit()   # ci fermiamo: il modello accetta solo 0 e 1

dati["etichetta"] = dati["etichetta"].astype(int)

# --- 5. Pulizia del rumore: togliere i titoli con meno di 3 parole ---
n_parole = dati["headline"].str.split().str.len()
corti = dati[n_parole < 3]
print(f"\nTitoli rimossi perché troppo corti (meno di 3 parole): {len(corti)}")
for _, r in corti.iterrows():
    print(f"   id {r['id']}: {r['headline']}")
dati = dati[n_parole >= 3]

# --- 6. Controllo di coerenza: titoli "a rischio" etichettati 0 ---
# Non cambia niente: segnala solo i casi da ricontrollare a mano.
parole_rischio = r"\b(trump|obama|clinton|republican|democrat|election|president|" \
                 r"immigration|dies|dead|death|killed|shooting|arrested)\b"
sospetti = dati[(dati["etichetta"] == 0) &
                dati["headline"].str.lower().str.contains(parole_rischio, regex=True)]
print(f"\nPossibili errori da ricontrollare (parole a rischio ma etichetta 0): {len(sospetti)}")
for _, r in sospetti.iterrows():
    print(f"   id {r['id']}: {r['headline']}")

# --- 7. Divisione in training (80%) e test (20%) ---
# stratify mantiene la stessa percentuale di "non adatti" in entrambi i gruppi.
train, test = train_test_split(dati, test_size=0.2, random_state=42, stratify=dati["etichetta"])
dati.to_csv("data/dataset_finale.csv", index=False)
train.to_csv("data/train.csv", index=False)
test.to_csv("data/test.csv", index=False)

print(f"\nDataset finale: {len(dati)} titoli, di cui non adatti (1): "
      f"{dati['etichetta'].sum()} ({dati['etichetta'].mean():.0%})")
print(f"Training: {len(train)} titoli | Test: {len(test)} titoli")