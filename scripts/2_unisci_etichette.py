# 2_unisci_etichette.py
# Scopo: unire le etichette delle tre annotatrici, risolvere i casi dubbi,
# pulire il rumore e dividere i dati in training (80%) e test (20%).

import sys                                             # serve per fermare il programma
import pandas as pd                                    # tabelle di dati
from sklearn.model_selection import train_test_split   # divisione training/test

NOMI = ["giuliab", "giuliam", "martinaz"]  # elenca le tre annotatrici

# --- 1. Caricare i tre file etichettati ---
fogli = {}  # raccoglie i dati di ciascuna annotatrice
for nome in NOMI:  # carica a turno i dati di ogni annotatrice
    df = pd.read_csv(f"data/etichettato_{nome}.csv", dtype=str)  # leggiamo tutto come testo
    df = df[["id", "headline", "etichetta"]]                     # teniamo solo le colonne utili
    df["etichetta"] = df["etichetta"].fillna("0").str.strip()    # cella vuota = 0
    df.loc[df["etichetta"] == "", "etichetta"] = "0"  # sostituisce le etichette vuote con 0
    df["id"] = df["id"].astype(int)  # converte gli identificativi in numeri interi
    fogli[nome] = df  # salva i dati dell'annotatrice nel dizionario

# --- 2. Titoli comuni (id 1-50): accordo ed etichetta a maggioranza ---
comuni = fogli["giuliab"].query("id <= 50")[["id", "headline"]]  # prende i titoli condivisi e i loro identificativi
for nome in NOMI:  # aggiunge le etichette dei titoli comuni
    etichette = fogli[nome].query("id <= 50")[["id", "etichetta"]].rename(columns={"etichetta": nome})  # seleziona e nomina le etichette
    comuni = comuni.merge(etichette, on="id")  # unisce al titolo le etichette dell'annotatrice

uguali = (comuni["giuliab"] == comuni["giuliam"]) & (comuni["giuliam"] == comuni["martinaz"])  # verifica se tutte concordano
print(f"Titoli comuni con etichetta identica: {uguali.sum()} su {len(comuni)}")  # mostra quanti titoli hanno etichette concordi

def maggioranza(riga):  # calcola l'etichetta a maggioranza per un titolo
    voti = [riga[n] for n in NOMI if riga[n] in ("0", "1")]   # ignoriamo i "?"
    if voti.count("1") > voti.count("0"):  # controlla se prevale l'etichetta 1
        return "1"  # assegna 1 se prevale il voto 1
    if voti.count("0") > voti.count("1"):  # controlla se prevale l'etichetta 0
        return "0"  # assegna 0 se prevale il voto 0
    return "?"                                                # pareggio o solo "?": decidiamo insieme

comuni["etichetta"] = comuni.apply(maggioranza, axis=1)  # calcola la maggioranza per ogni titolo condiviso
comuni = comuni[["id", "headline", "etichetta"]]  # conserva solo le colonne necessarie

# --- 3. Unire i titoli comuni con le parti individuali ---
parti = [fogli[n].query("id > 50") for n in NOMI]  # raccoglie le assegnazioni individuali
dati = pd.concat([comuni] + parti, ignore_index=True)  # unisce i titoli comuni e quelli individuali
print("Titoli totali:", len(dati))  # mostra il numero complessivo di titoli

# --- 4. Applicare le decisioni prese insieme sui casi dubbi ---
decisioni = pd.read_csv("data/decisioni_dubbi.csv", dtype=str)  # carica le etichette concordate per i casi dubbi
mappa = dict(zip(decisioni["id"].astype(int), decisioni["etichetta"].str.strip()))  # associa ogni identificativo alla sua decisione
dati["etichetta"] = dati.apply(lambda r: mappa.get(r["id"], r["etichetta"]), axis=1)  # applica le decisioni disponibili

rimasti = dati[dati["etichetta"] == "?"]  # individua i titoli ancora senza decisione
if len(rimasti) > 0:  # interrompe il processo se restano casi dubbi
    print(f"\nATTENZIONE: {len(rimasti)} titoli hanno ancora '?'.")  # segnala quanti dubbi restano
    print("Decideteli insieme e aggiungeteli a data/decisioni_dubbi.csv:")  # indica dove registrare le decisioni
    for _, r in rimasti.iterrows():  # scorre i titoli ancora da decidere
        print(f"   id {r['id']}: {r['headline']}")  # mostra identificativo e titolo da decidere
    sys.exit()   # ci fermiamo: il modello accetta solo 0 e 1

dati["etichetta"] = dati["etichetta"].astype(int)  # converte le etichette in numeri interi

# --- 5. Pulizia del rumore: togliere i titoli con meno di 3 parole ---
n_parole = dati["headline"].str.split().str.len()  # conta le parole in ogni titolo
corti = dati[n_parole < 3]  # seleziona i titoli con meno di tre parole
print(f"\nTitoli rimossi perché troppo corti (meno di 3 parole): {len(corti)}")  # mostra quanti titoli verranno esclusi
for _, r in corti.iterrows():  # scorre i titoli troppo corti
    print(f"   id {r['id']}: {r['headline']}")  # mostra identificativo e titolo escluso
dati = dati[n_parole >= 3]  # conserva i titoli con almeno tre parole

# --- 6. Controllo di coerenza: titoli "a rischio" etichettati 0 ---
# Non cambia niente: segnala solo i casi da ricontrollare a mano.
parole_rischio = r"\b(trump|obama|clinton|republican|democrat|election|president|" \
                 r"immigration|dies|dead|death|killed|shooting|arrested)\b"  # completa l'espressione regolare con parole da controllare
sospetti = dati[(dati["etichetta"] == 0) &  # limita la ricerca ai titoli etichettati come adatti
                dati["headline"].str.lower().str.contains(parole_rischio, regex=True)]  # cerca titoli a rischio etichettati 0
print(f"\nPossibili errori da ricontrollare (parole a rischio ma etichetta 0): {len(sospetti)}")  # mostra quanti casi verificare
for _, r in sospetti.iterrows():  # scorre i titoli sospetti
    print(f"   id {r['id']}: {r['headline']}")  # mostra identificativo e titolo sospetto

# --- 7. Divisione in training (80%) e test (20%) ---
# stratify mantiene la stessa percentuale di "non adatti" in entrambi i gruppi.
train, test = train_test_split(dati, test_size=0.2, random_state=42, stratify=dati["etichetta"])  # divide i dati mantenendo le proporzioni delle etichette
dati.to_csv("data/dataset_finale.csv", index=False)  # salva il dataset completo pulito
train.to_csv("data/train.csv", index=False)  # salva il gruppo di addestramento
test.to_csv("data/test.csv", index=False)  # salva il gruppo di test

print(f"\nDataset finale: {len(dati)} titoli, di cui non adatti (1): "  # avvia il riepilogo delle dimensioni e delle etichette
      f"{dati['etichetta'].sum()} ({dati['etichetta'].mean():.0%})")  # riassume dimensione e percentuale di titoli non adatti
print(f"Training: {len(train)} titoli | Test: {len(test)} titoli")  # mostra la dimensione dei due gruppi