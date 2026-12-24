# 6_confronto.py
# Fase 6: confronto finale tra i modelli, tutti valutati sullo STESSO test set (190 titoli veri)
#   1. Baseline a regole (Fase 3)
#   2. Rete neurale con training normale (sbilanciato)
#   3. Rete neurale con training normale + class_weight
#   4. Rete neurale con training bilanciato (titoli sintetici, Fase 4)

import os  # gestisce la creazione delle cartelle
import pandas as pd  # legge e manipola tabelle
import matplotlib.pyplot as plt  # crea grafici e matrici
import tensorflow as tf  # costruisce e addestra reti neurali
from sklearn.metrics import (precision_score, recall_score, f1_score,  # importa le metriche principali
                             accuracy_score, confusion_matrix, ConfusionMatrixDisplay)  # importa accuratezza e matrice di confusione

layers = tf.keras.layers  # abbrevia il modulo degli strati Keras
os.makedirs("risultati", exist_ok=True)  # crea la cartella dei risultati se necessario
os.makedirs("grafici", exist_ok=True)  # crea la cartella dei grafici se necessario

# Stesse impostazioni della Fase 5
MAX_FEATURES = 5000  # imposta il numero massimo di parole nel vocabolario
SEQUENCE_LENGTH = 30  # imposta la lunghezza massima dei titoli in parole
EMBEDDING_DIM = 16  # imposta la dimensione dei vettori delle parole

# ---------- 1. Test set e predizioni della baseline ----------
test = pd.read_csv("data/test.csv")  # carica il gruppo di test
test["etichetta"] = test["etichetta"].astype(int)  # converte le etichette in numeri interi
x_test = tf.constant(test["headline"].astype(str).tolist())  # prepara i titoli di test per TensorFlow
y_test = test["etichetta"].values  # recupera le etichette vere del test

baseline = pd.read_csv("risultati/baseline_regole.csv")  # carica le previsioni della baseline a regole
print("Colonne del file della baseline:", list(baseline.columns))  # mostra le colonne disponibili
# Cerchiamo la colonna con le predizioni della baseline
candidate = [c for c in baseline.columns  # esamina le colonne disponibili
             if c not in ("id", "headline", "etichetta", "tipo")  # esclude le colonne descrittive
             and set(baseline[c].dropna().unique()) <= {0, 1}]  # tiene le colonne con sole etichette binarie
if not candidate:  # verifica che sia stata trovata una colonna di previsioni
    raise SystemExit("Non trovo la colonna con le predizioni della baseline: manda a Claude le colonne stampate sopra")  # interrompe se manca la colonna
col_pred = candidate[0]  # seleziona la prima colonna di previsioni valida
print("Uso la colonna:", col_pred)  # comunica quale colonna verra' usata
chiave = "id" if "id" in baseline.columns else "headline"  # sceglie la chiave comune per unire i dati
test = test.merge(baseline[[chiave, col_pred]], on=chiave, how="left")  # aggiunge le previsioni al test
if test[col_pred].isna().any():  # controlla che ogni titolo abbia una previsione
    raise SystemExit("Alcuni titoli del test non hanno la predizione della baseline: avvisa Claude")  # interrompe se ci sono previsioni mancanti
predizioni = {"Baseline a regole": test[col_pred].astype(int).values}  # memorizza le previsioni della baseline

# ---------- 2. Iperparametri migliori trovati nella Fase 5 ----------
migliori = pd.read_csv("risultati/modelli_migliori.csv").set_index("dati")  # carica le configurazioni migliori
print("\nIperparametri presi dalla Fase 5:")  # introduce gli iperparametri scelti
print(migliori[["epoche", "batch"]])  # mostra epoche e dimensione del batch


def prepara_dati(percorso):  # prepara i dati per l'addestramento e la validazione
    """Stessa divisione della Fase 5: mescolo con seed 42, 80% training e 20% validazione."""  # documenta la suddivisione usata
    df = pd.read_csv(percorso)  # legge il dataset indicato
    df["etichetta"] = df["etichetta"].astype(int)  # converte le etichette in interi
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)  # mescola i dati in modo riproducibile
    taglio = int(len(df) * 0.8)  # calcola il confine dell'80 per cento
    tr, val = df.iloc[:taglio], df.iloc[taglio:]  # separa training e validazione
    return (tf.constant(tr["headline"].astype(str).tolist()), tr["etichetta"].values,  # prepara titoli ed etichette di training
            tf.constant(val["headline"].astype(str).tolist()), val["etichetta"].values)  # restituisce titoli ed etichette delle due partizioni


def costruisci_modello(x_train):  # crea e compila la rete neurale
    """Il modello della Lecture_04b (identico alla Fase 5)."""  # documenta l'architettura condivisa
    vettorizzatore = layers.TextVectorization(  # crea il livello di conversione del testo
        max_tokens=MAX_FEATURES, output_mode="int", output_sequence_length=SEQUENCE_LENGTH)  # limita vocabolario e lunghezza delle sequenze
    vettorizzatore.adapt(x_train, batch_size=len(x_train))  # apprende il vocabolario dai dati di training
    modello = tf.keras.Sequential([  # assembla i livelli della rete
        tf.keras.Input(shape=(1,), dtype=tf.string),  # riceve titoli come testo
        vettorizzatore,  # converte il testo in sequenze numeriche
        layers.Embedding(MAX_FEATURES, EMBEDDING_DIM),  # apprende le rappresentazioni delle parole
        layers.Dropout(0.2),  # riduce l'overfitting
        layers.GlobalAveragePooling1D(),  # riduce ogni sequenza a un vettore
        layers.Dropout(0.2),  # applica un secondo dropout
        layers.Dense(1, activation="sigmoid"),  # calcola la probabilita' della classe 1
    ])  # completa la rete sequenziale
    modello.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])  # configura ottimizzatore e funzione di perdita
    return modello  # restituisce il modello compilato


def addestra_e_predici(percorso, epoche, batch, pesi=None):  # addestra una rete e prevede le etichette del test
    x_tr, y_tr, x_val, y_val = prepara_dati(percorso)  # prepara training e validazione
    tf.keras.utils.set_random_seed(42)  # rende riproducibili i risultati
    modello = costruisci_modello(x_tr)  # crea il modello sui dati di training
    modello.fit(x_tr, y_tr, validation_data=(x_val, y_val),  # fornisce i dati di addestramento e validazione
                epochs=epoche, batch_size=batch, class_weight=pesi, verbose=0)  # addestra la rete con gli iperparametri scelti
    return (modello.predict(x_test, verbose=0).ravel() > 0.5).astype(int)  # restituisce le previsioni binarie sul test


# ---------- 3. Le tre reti neurali ----------
print("\nAddestro le reti (ci vuole circa un minuto)...")  # annuncia l'inizio degli addestramenti

e, b = int(migliori.loc["normale", "epoche"]), int(migliori.loc["normale", "batch"])  # recupera gli iperparametri del training normale
predizioni["Rete - train normale"] = addestra_e_predici("data/train.csv", e, b)  # addestra la rete sul training normale

# class_weight: sbagliare un titolo "non adatto" costa di piu', in proporzione a quanto e' raro
# (600 adatti / 156 non adatti -> peso circa 3.85 per la classe 1)
train_normale = pd.read_csv("data/train.csv")  # ricarica il training normale
n0 = (train_normale["etichetta"].astype(int) == 0).sum()  # conta gli esempi adatti
n1 = (train_normale["etichetta"].astype(int) == 1).sum()  # conta gli esempi non adatti
pesi = {0: 1.0, 1: n0 / n1}  # assegna un peso maggiore alla classe meno frequente
print(f"Pesi delle classi per class_weight: {pesi[0]} e {pesi[1]:.2f}")  # mostra i pesi calcolati
# Per un confronto alla pari usiamo gli stessi iperparametri della rete bilanciata
e_b, b_b = int(migliori.loc["bilanciato", "epoche"]), int(migliori.loc["bilanciato", "batch"])  # recupera gli iperparametri della rete bilanciata
predizioni["Rete - normale + class_weight"] = addestra_e_predici("data/train.csv", e_b, b_b, pesi)  # addestra la rete normale con pesi di classe

predizioni["Rete - train bilanciato"] = addestra_e_predici("data/train_bilanciato.csv", e_b, b_b)  # addestra la rete sul training bilanciato

# ---------- 4. Tabella delle metriche ----------
righe = []  # raccoglie le metriche di ogni modello
for nome, pred in predizioni.items():  # valuta a turno ogni modello
    righe.append({  # aggiunge una riga di metriche al riepilogo
        "modello": nome,  # registra il nome del modello
        "precision": round(precision_score(y_test, pred, zero_division=0), 3),  # calcola la precisione
        "recall": round(recall_score(y_test, pred, zero_division=0), 3),  # calcola il richiamo
        "f1": round(f1_score(y_test, pred, zero_division=0), 3),  # calcola il punteggio F1
        "accuracy": round(accuracy_score(y_test, pred), 3),  # calcola l'accuratezza
        "non_adatti_trovati": f"{int(((pred == 1) & (y_test == 1)).sum())} su {int(y_test.sum())}",  # conta i non adatti riconosciuti
        "falsi_allarmi": int(((pred == 1) & (y_test == 0)).sum()),  # conta gli adatti previsti come non adatti
    })  # completa l'aggiunta delle metriche del modello
confronto = pd.DataFrame(righe)  # crea la tabella comparativa
confronto.to_csv("risultati/confronto_modelli.csv", index=False)  # salva il confronto su file
print("\nCONFRONTO SUL TEST SET (metriche della classe 1 = non adatto)")  # introduce il riepilogo dei modelli
print(confronto.to_string(index=False))  # mostra tutte le metriche

# ---------- 5. Matrici di confusione ----------
fig, assi = plt.subplots(1, 4, figsize=(18, 4.5))  # crea quattro pannelli per le matrici
for asse, (nome, pred) in zip(assi, predizioni.items()):  # prepara la matrice di ogni modello
    cm = confusion_matrix(y_test, pred, labels=[0, 1])  # calcola i conteggi di classificazione
    ConfusionMatrixDisplay(cm, display_labels=["Adatto", "Non adatto"]).plot(  # prepara la visualizzazione della matrice
        ax=asse, cmap="Blues", colorbar=False)  # disegna la matrice nel pannello corrente
    asse.set_title(nome, fontsize=10)  # assegna il nome del modello al pannello
plt.suptitle("Matrici di confusione sul test set (190 titoli veri)")  # imposta il titolo generale
plt.tight_layout()  # sistema gli spazi delle matrici
plt.savefig("grafici/matrici_confronto.png")  # salva il confronto delle matrici

# ---------- 6. Grafico a barre ----------
grafico = confronto.set_index("modello")[["precision", "recall", "f1"]]  # seleziona le metriche da visualizzare
grafico.plot(kind="bar", figsize=(10, 5), rot=0, ylim=(0, 1))  # disegna le metriche per ciascun modello
plt.title("Confronto dei modelli sul test set (classe non adatto)")  # imposta il titolo del grafico
plt.ylabel("Valore")  # etichetta l'asse verticale
plt.xticks(fontsize=8)  # riduce la dimensione delle etichette
plt.tight_layout()  # sistema gli spazi del grafico
plt.savefig("grafici/confronto_modelli.png")  # salva il grafico comparativo

# ---------- 7. Analisi degli errori ----------
test["pred_baseline"] = predizioni["Baseline a regole"]  # aggiunge le previsioni della baseline
test["pred_bilanciato"] = predizioni["Rete - train bilanciato"]  # aggiunge le previsioni della rete bilanciata
non_adatti = test[test["etichetta"] == 1]  # seleziona i titoli effettivamente non adatti

solo_baseline = non_adatti[(non_adatti["pred_baseline"] == 1) & (non_adatti["pred_bilanciato"] == 0)]  # trova i casi riconosciuti solo dalla baseline
solo_rete = non_adatti[(non_adatti["pred_baseline"] == 0) & (non_adatti["pred_bilanciato"] == 1)]  # trova i casi riconosciuti solo dalla rete
nessuno = non_adatti[(non_adatti["pred_baseline"] == 0) & (non_adatti["pred_bilanciato"] == 0)]  # trova i casi non riconosciuti da entrambi

print(f"\nNon adatti trovati SOLO dalla baseline: {len(solo_baseline)}")  # mostra i casi esclusivi della baseline
for t in solo_baseline["headline"]:  # scorre i titoli riconosciuti solo dalla baseline
    print("   -", t)  # mostra il titolo
print(f"\nNon adatti trovati SOLO dalla rete bilanciata: {len(solo_rete)}")  # mostra i casi esclusivi della rete
for t in solo_rete["headline"]:  # scorre i titoli riconosciuti solo dalla rete
    print("   -", t)  # mostra il titolo
print(f"\nNon adatti che NESSUNO dei due riconosce: {len(nessuno)}")  # mostra i casi non riconosciuti
for t in nessuno["headline"]:  # scorre i titoli non riconosciuti
    print("   -", t)  # mostra il titolo

errori = pd.concat([  # unisce i diversi gruppi di errori
    solo_baseline.assign(caso="solo baseline"),  # aggiunge l'etichetta del tipo di errore
    solo_rete.assign(caso="solo rete bilanciata"),  # aggiunge l'etichetta del tipo di errore
    nessuno.assign(caso="nessuno dei due"),  # aggiunge l'etichetta del tipo di errore
])[["caso", "headline"]]  # conserva il tipo di caso e il titolo
errori.to_csv("risultati/errori_confronto.csv", index=False)  # salva l'elenco degli errori
print("\nSalvati: risultati/confronto_modelli.csv, risultati/errori_confronto.csv,")  # annuncia i file tabellari salvati
print("         grafici/matrici_confronto.png, grafici/confronto_modelli.png")  # annuncia i grafici salvati
plt.show()  # visualizza i grafici

