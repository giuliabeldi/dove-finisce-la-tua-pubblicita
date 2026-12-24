# 3_baseline_regole.py
# Scopo: tradurre le regole di etichettatura in codice (if/else su parole chiave)
# e usarle come primo classificatore ("baseline") da confrontare poi con il modello.

import os                          # per creare cartelle
import pandas as pd                # tabelle di dati
import matplotlib.pyplot as plt    # grafici
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay  # importa le metriche e la visualizzazione della matrice

os.makedirs("grafici", exist_ok=True)  # crea la cartella dei grafici se necessario
os.makedirs("risultati", exist_ok=True)  # crea la cartella dei risultati se necessario

# --- 1. Distribuzione delle classi (quanti esempi per classe) ---
dati = pd.read_csv("data/dataset_finale.csv")  # carica il dataset completo
train = pd.read_csv("data/train.csv")  # carica il gruppo di addestramento
test = pd.read_csv("data/test.csv")  # carica il gruppo di test

conteggi = pd.DataFrame({  # crea la tabella dei conteggi per ciascuna partizione
    "Dataset finale": dati["etichetta"].value_counts(),  # conta le etichette nel dataset completo
    "Training": train["etichetta"].value_counts(),  # conta le etichette nel training
    "Test": test["etichetta"].value_counts(),  # conta le etichette nel test
}).rename(index={0: "Adatto (0)", 1: "Non adatto (1)"})  # assegna nomi leggibili alle classi
print("Numero di titoli per classe:")  # annuncia il riepilogo delle classi
print(conteggi)  # mostra i conteggi calcolati

conteggi.T.plot(kind="bar", color=["#4c9f70", "#d1495b"])  # disegna un grafico a barre dei conteggi
plt.title("Distribuzione delle classi")  # imposta il titolo del grafico
plt.ylabel("Numero di titoli")  # etichetta l'asse verticale
plt.xticks(rotation=0)  # mantiene orizzontali le etichette
plt.tight_layout()  # sistema gli spazi del grafico
plt.savefig("grafici/distribuzione_classi.png")  # salva il grafico su disco
plt.close()  # chiude la figura

# --- 2. Le regole tradotte in parole chiave ---
# Le parole chiave e la funzione classifica() sono nel file regole_baseline.py,
# cosi' le puo' usare anche demo.py senza ricopiarle.
from regole_baseline import REGOLE, ECCEZIONI, classifica  # importa le regole e la funzione di classificazione


# --- 3. Applicare le regole ai titoli di test ---
risultati = test["headline"].apply(classifica)  # classifica ciascun titolo del test
test["previsione"] = [r[0] for r in risultati]  # estrae le etichette previste
test["motivo"] = [r[1] for r in risultati]  # estrae i motivi delle previsioni
test.to_csv("risultati/baseline_regole.csv", index=False)  # salva le previsioni della baseline

# --- 4. Valutazione ---
print("\nRisultati della baseline a regole sul test set:")  # introduce le metriche di valutazione
print(classification_report(test["etichetta"], test["previsione"],  # confronta etichette vere e previsioni
                            target_names=["Adatto (0)", "Non adatto (1)"]))  # mostra il rapporto di classificazione

ConfusionMatrixDisplay(confusion_matrix(test["etichetta"], test["previsione"]),  # calcola la matrice di confusione
                       display_labels=["Adatto", "Non adatto"]).plot(cmap="Blues")  # disegna la matrice di confusione
plt.title("Matrice di confusione: baseline a regole")  # imposta il titolo della matrice
plt.savefig("grafici/matrice_baseline_regole.png")  # salva la matrice come immagine
plt.close()  # chiude la figura

# --- 5. Analisi degli errori ---
mancati = test[(test["etichetta"] == 1) & (test["previsione"] == 0)]  # seleziona i falsi negativi
falsi = test[(test["etichetta"] == 0) & (test["previsione"] == 1)]  # seleziona i falsi positivi
print(f"Non adatti NON riconosciuti (falsi negativi): {len(mancati)}")  # mostra il numero di falsi negativi
for titolo in mancati["headline"].head(10):  # scorre al massimo dieci falsi negativi
    print("   -", titolo)  # mostra il titolo non riconosciuto
print(f"\nAdatti scambiati per non adatti (falsi positivi): {len(falsi)}")  # mostra il numero di falsi positivi
for _, r in falsi.head(10).iterrows():  # scorre al massimo dieci falsi positivi
    print(f"   - {r['headline']}  →  {r['motivo']}")  # mostra il titolo e il motivo assegnato

# --- 6. Quanti titoli "non adatti" per tipo di rischio (secondo le regole) ---
# Serve a capire se avremmo abbastanza esempi per una classificazione
# per tipo di rischio invece che adatto/non adatto.
non_adatti = dati[dati["etichetta"] == 1].copy()  # seleziona i titoli etichettati come non adatti
non_adatti["tipo"] = non_adatti["headline"].apply(  # applica le regole ai titoli non adatti
    lambda t: classifica(t)[1].split(" (")[0] or "nessuna regola")  # assegna a ogni titolo il tipo di rischio rilevato
print("\nTitoli non adatti per tipo di rischio:")  # introduce il conteggio per tipo
print(non_adatti["tipo"].value_counts())  # mostra quanti titoli ci sono per ciascun tipo