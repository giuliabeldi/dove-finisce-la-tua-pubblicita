# 5_addestra.py
# Fase 5: addestrare la rete neurale (modello della Lecture_04b) e scegliere gli iperparametri
# Lo script prova il modello su DUE versioni del training:
#   - "normale":    data/train.csv            (600 adatti, 156 non adatti)
#   - "bilanciato": data/train_bilanciato.csv (600 adatti, 600 non adatti, con i sintetici)

import os  # gestisce la creazione delle cartelle
import pandas as pd  # legge e manipola tabelle
import matplotlib.pyplot as plt  # crea i grafici delle curve
import tensorflow as tf  # costruisce e addestra la rete neurale
layers = tf.keras.layers  # abbrevia il modulo degli strati Keras
from sklearn.metrics import precision_score, recall_score, f1_score  # importa le metriche di classificazione

os.makedirs("risultati", exist_ok=True)  # crea la cartella dei risultati se necessario
os.makedirs("grafici", exist_ok=True)  # crea la cartella dei grafici se necessario

# ---------- 1. Impostazioni ----------
FILE_TRAINING = {  # associa ciascuna variante di training al relativo file
    "normale": "data/train.csv",  # percorso del training originale
    "bilanciato": "data/train_bilanciato.csv",  # percorso del training con sintetici
}  # completa la mappa dei dataset da provare
MAX_FEATURES = 5000     # quante parole diverse il modello conosce (lezione: 10000, noi abbiamo meno dati)
SEQUENCE_LENGTH = 30    # lunghezza massima di un titolo in parole (lezione: 250, ma i titoli sono corti)
EMBEDDING_DIM = 16      # dimensione del vettore che rappresenta ogni parola (come in lezione)

# Le prove da fare: (numero di epoche, batch size)
PROVE = [(5, 32), (10, 32), (20, 32), (30, 32), (10, 16), (10, 64)]  # combinazioni di epoche e dimensione del batch da provare

# Il test set e' sempre lo stesso, fatto solo di titoli veri
test = pd.read_csv("data/test.csv")  # carica il test set reale
x_test = tf.constant(test["headline"].astype(str).tolist())  # prepara i titoli di test per TensorFlow
y_test = test["etichetta"].astype(int).values  # prepara le etichette di test


def prepara_dati(percorso):  # prepara training e validazione a partire da un file
    """Legge il training, lo mescola e lo divide in training (80%) e validazione (20%)."""  # documenta la preparazione dei dati
    df = pd.read_csv(percorso)  # carica il training dal percorso indicato
    df["etichetta"] = df["etichetta"].astype(int)  # converte le etichette in numeri interi
    # Mescoliamo: nel train bilanciato i sintetici sono tutti in fondo
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)  # mescola i dati in modo riproducibile
    taglio = int(len(df) * 0.8)  # calcola il confine dell'80 per cento per il training
    tr, val = df.iloc[:taglio], df.iloc[taglio:]  # separa le righe di training e validazione
    # tf.constant trasforma la lista di titoli in un formato che TensorFlow sa leggere
    return (tf.constant(tr["headline"].astype(str).tolist()), tr["etichetta"].values,  # restituisce titoli ed etichette di training
            tf.constant(val["headline"].astype(str).tolist()), val["etichetta"].values)  # restituisce titoli ed etichette di validazione


def costruisci_modello(x_train):  # crea e compila il modello neurale
    """Il modello della Lecture_04b."""  # documenta l'architettura usata
    vettorizzatore = layers.TextVectorization(  # crea il livello che converte testo in sequenze numeriche
        max_tokens=MAX_FEATURES,  # limita la dimensione del vocabolario
        output_mode="int",  # rappresenta le parole con numeri interi
        output_sequence_length=SEQUENCE_LENGTH,  # uniforma la lunghezza delle sequenze
    )  # completa la configurazione del vettorizzatore
    vettorizzatore.adapt(x_train, batch_size=len(x_train))  # impara il vocabolario SOLO dal training

    modello = tf.keras.Sequential([  # assembla i livelli della rete
        tf.keras.Input(shape=(1,), dtype=tf.string),  # riceve titoli come testo
        vettorizzatore,  # converte i titoli in sequenze numeriche
        layers.Embedding(MAX_FEATURES, EMBEDDING_DIM),  # apprende le rappresentazioni delle parole
        layers.Dropout(0.2),  # riduce l'overfitting
        layers.GlobalAveragePooling1D(),  # riduce ogni sequenza a un vettore
        layers.Dropout(0.2),  # applica un secondo dropout
        layers.Dense(1, activation="sigmoid"),  # produce la probabilita' della classe 1
    ])  # termina la definizione della rete sequenziale
    modello.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])  # configura ottimizzatore, perdita e metrica
    return modello  # restituisce il modello pronto all'addestramento


def esperimento(dati, epoche, batch):  # esegue un addestramento e ne valuta i risultati
    """Addestra il modello con certi iperparametri e restituisce le metriche."""  # documenta lo scopo dell'esperimento
    x_tr, y_tr, x_val, y_val = dati  # recupera training e validazione
    tf.keras.utils.set_random_seed(42)  # cosi' i risultati sono ripetibili
    modello = costruisci_modello(x_tr)  # crea il modello usando i dati di training
    storia = modello.fit(  # avvia l'addestramento del modello
        x_tr, y_tr,  # fornisce al modello i dati di addestramento
        validation_data=(x_val, y_val),  # specifica i dati di validazione
        epochs=epoche, batch_size=batch, verbose=0,  # imposta epoche, batch e silenzia il log
    )  # addestra il modello e conserva la cronologia
    # Probabilita' > 0.5 -> classe 1 (non adatto)
    pred_val = (modello.predict(x_val, verbose=0).ravel() > 0.5).astype(int)  # calcola le previsioni sul validation set
    pred_test = (modello.predict(x_test, verbose=0).ravel() > 0.5).astype(int)  # calcola le previsioni sul test set
    risultato = {  # raccoglie gli iperparametri e le metriche calcolate
        "epoche": epoche,  # registra il numero di epoche usato
        "batch": batch,  # registra la dimensione del batch
        "acc_train": round(storia.history["accuracy"][-1], 3),  # salva l'accuratezza finale sul training
        "acc_val": round(storia.history["val_accuracy"][-1], 3),  # salva l'accuratezza finale sulla validazione
        "f1_val": round(f1_score(y_val, pred_val, zero_division=0), 3),  # calcola F1 sulla validazione
        "precision_test": round(precision_score(y_test, pred_test, zero_division=0), 3),  # calcola precisione sul test
        "recall_test": round(recall_score(y_test, pred_test, zero_division=0), 3),  # calcola recall sul test
        "f1_test": round(f1_score(y_test, pred_test, zero_division=0), 3),  # calcola F1 sul test
    }  # raccoglie le metriche dell'esperimento
    risultato["diff_train_val"] = round(risultato["acc_train"] - risultato["acc_val"], 3)  # misura la differenza di accuratezza
    return risultato, storia  # restituisce metriche e cronologia di addestramento


# ---------- 2. Tutte le prove, per i due training ----------
tutti = []  # raccoglie i risultati di tutte le prove
storie_30 = {}  # conserva le cronologie delle prove da 30 epoche
for nome, percorso in FILE_TRAINING.items():  # ripete le prove per ciascun training
    print(f"\n===== Training {nome.upper()} ({percorso}) =====")  # annuncia il dataset usato
    dati = prepara_dati(percorso)  # prepara training e validazione
    print(f"Training: {len(dati[0])} titoli, validazione: {len(dati[2])} titoli")  # mostra le dimensioni delle partizioni
    for epoche, batch in PROVE:  # prova ciascuna combinazione di iperparametri
        ris, storia = esperimento(dati, epoche, batch)  # addestra e valuta il modello
        ris["dati"] = nome  # registra quale training e' stato usato
        tutti.append(ris)  # aggiunge il risultato alla raccolta
        if epoche == 30:  # conserva i risultati delle prove piu' lunghe
            storie_30[nome] = storia  # salva la cronologia per il grafico
        print(f"  epoche {epoche:>2}, batch {batch:>2} -> "  # avvia il riepilogo della configurazione provata
              f"acc train {ris['acc_train']:.2f}, acc val {ris['acc_val']:.2f}, "  # mostra le accuratezze di training e validazione
              f"recall test {ris['recall_test']:.2f}, F1 test {ris['f1_test']:.2f}")  # mostra le metriche della prova

tabella = pd.DataFrame(tutti)[["dati", "epoche", "batch", "acc_train", "acc_val",  # seleziona le colonne iniziali del riepilogo
                               "diff_train_val", "f1_val", "precision_test",  # include le metriche di validazione e precisione
                               "recall_test", "f1_test"]]  # completa la selezione delle metriche
tabella.to_csv("risultati/iperparametri.csv", index=False)  # salva le metriche di tutte le prove
print("\nTabella completa salvata in risultati/iperparametri.csv")  # conferma il salvataggio
print(tabella.to_string(index=False))  # mostra la tabella completa

# ---------- 3. La combinazione migliore ----------
# Scegliamo guardando la VALIDAZIONE (F1 della classe 1), non il test:
# il test serve solo per il voto finale, altrimenti "bariamo"
migliori = tabella.loc[tabella.groupby("dati")["f1_val"].idxmax()]  # seleziona la configurazione con F1 di validazione piu' alta
migliori.to_csv("risultati/modelli_migliori.csv", index=False)  # salva le configurazioni migliori
print("\nCombinazione migliore per ciascun training (scelta sulla validazione):")  # introduce il riepilogo delle configurazioni
print(migliori.to_string(index=False))  # mostra le configurazioni migliori

# ---------- 4. Curve della loss a 30 epoche: si vede l'overfitting? ----------
fig, assi = plt.subplots(1, 2, figsize=(11, 4), sharey=True)  # crea due pannelli con scala verticale condivisa
for asse, (nome, storia) in zip(assi, storie_30.items()):  # disegna una coppia di curve per ciascun training
    asse.plot(storia.history["loss"], label="loss training")  # disegna la perdita sul training
    asse.plot(storia.history["val_loss"], label="loss validazione")  # disegna la perdita sulla validazione
    asse.set_title(f"Training {nome}")  # identifica il training nel pannello
    asse.set_xlabel("Epoca")  # etichetta l'asse orizzontale
    asse.legend()  # mostra la legenda delle curve
assi[0].set_ylabel("Loss (binary crossentropy)")  # etichetta l'asse verticale condiviso
plt.suptitle("Curve della loss a 30 epoche")  # imposta il titolo generale
plt.tight_layout()  # sistema gli spazi della figura
plt.savefig("grafici/curve_overfitting.png")  # salva il grafico delle curve
plt.show()  # visualizza il grafico

