# 5_addestra.py
# Fase 5: addestrare la rete neurale (modello della Lecture_04b) e scegliere gli iperparametri
# Lo script prova il modello su DUE versioni del training:
#   - "normale":    data/train.csv            (600 adatti, 156 non adatti)
#   - "bilanciato": data/train_bilanciato.csv (600 adatti, 600 non adatti, con i sintetici)

import os
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
layers = tf.keras.layers
from sklearn.metrics import precision_score, recall_score, f1_score

os.makedirs("risultati", exist_ok=True)
os.makedirs("grafici", exist_ok=True)

# ---------- 1. Impostazioni ----------
FILE_TRAINING = {
    "normale": "data/train.csv",
    "bilanciato": "data/train_bilanciato.csv",
}
MAX_FEATURES = 5000     # quante parole diverse il modello conosce (lezione: 10000, noi abbiamo meno dati)
SEQUENCE_LENGTH = 30    # lunghezza massima di un titolo in parole (lezione: 250, ma i titoli sono corti)
EMBEDDING_DIM = 16      # dimensione del vettore che rappresenta ogni parola (come in lezione)

# Le prove da fare: (numero di epoche, batch size)
PROVE = [(5, 32), (10, 32), (20, 32), (30, 32), (10, 16), (10, 64)]

# Il test set e' sempre lo stesso, fatto solo di titoli veri
test = pd.read_csv("data/test.csv")
x_test = tf.constant(test["headline"].astype(str).tolist())
y_test = test["etichetta"].astype(int).values


def prepara_dati(percorso):
    """Legge il training, lo mescola e lo divide in training (80%) e validazione (20%)."""
    df = pd.read_csv(percorso)
    df["etichetta"] = df["etichetta"].astype(int)
    # Mescoliamo: nel train bilanciato i sintetici sono tutti in fondo
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    taglio = int(len(df) * 0.8)
    tr, val = df.iloc[:taglio], df.iloc[taglio:]
    # tf.constant trasforma la lista di titoli in un formato che TensorFlow sa leggere
    return (tf.constant(tr["headline"].astype(str).tolist()), tr["etichetta"].values,
            tf.constant(val["headline"].astype(str).tolist()), val["etichetta"].values)


def costruisci_modello(x_train):
    """Il modello della Lecture_04b."""
    vettorizzatore = layers.TextVectorization(
        max_tokens=MAX_FEATURES,
        output_mode="int",
        output_sequence_length=SEQUENCE_LENGTH,
    )
    vettorizzatore.adapt(x_train, batch_size=len(x_train))  # impara il vocabolario SOLO dal training

    modello = tf.keras.Sequential([
        tf.keras.Input(shape=(1,), dtype=tf.string),
        vettorizzatore,
        layers.Embedding(MAX_FEATURES, EMBEDDING_DIM),
        layers.Dropout(0.2),
        layers.GlobalAveragePooling1D(),
        layers.Dropout(0.2),
        layers.Dense(1, activation="sigmoid"),
    ])
    modello.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return modello


def esperimento(dati, epoche, batch):
    """Addestra il modello con certi iperparametri e restituisce le metriche."""
    x_tr, y_tr, x_val, y_val = dati
    tf.keras.utils.set_random_seed(42)  # cosi' i risultati sono ripetibili
    modello = costruisci_modello(x_tr)
    storia = modello.fit(
        x_tr, y_tr,
        validation_data=(x_val, y_val),
        epochs=epoche, batch_size=batch, verbose=0,
    )
    # Probabilita' > 0.5 -> classe 1 (non adatto)
    pred_val = (modello.predict(x_val, verbose=0).ravel() > 0.5).astype(int)
    pred_test = (modello.predict(x_test, verbose=0).ravel() > 0.5).astype(int)
    risultato = {
        "epoche": epoche,
        "batch": batch,
        "acc_train": round(storia.history["accuracy"][-1], 3),
        "acc_val": round(storia.history["val_accuracy"][-1], 3),
        "f1_val": round(f1_score(y_val, pred_val, zero_division=0), 3),
        "precision_test": round(precision_score(y_test, pred_test, zero_division=0), 3),
        "recall_test": round(recall_score(y_test, pred_test, zero_division=0), 3),
        "f1_test": round(f1_score(y_test, pred_test, zero_division=0), 3),
    }
    risultato["diff_train_val"] = round(risultato["acc_train"] - risultato["acc_val"], 3)
    return risultato, storia


# ---------- 2. Tutte le prove, per i due training ----------
tutti = []
storie_30 = {}
for nome, percorso in FILE_TRAINING.items():
    print(f"\n===== Training {nome.upper()} ({percorso}) =====")
    dati = prepara_dati(percorso)
    print(f"Training: {len(dati[0])} titoli, validazione: {len(dati[2])} titoli")
    for epoche, batch in PROVE:
        ris, storia = esperimento(dati, epoche, batch)
        ris["dati"] = nome
        tutti.append(ris)
        if epoche == 30:
            storie_30[nome] = storia
        print(f"  epoche {epoche:>2}, batch {batch:>2} -> "
              f"acc train {ris['acc_train']:.2f}, acc val {ris['acc_val']:.2f}, "
              f"recall test {ris['recall_test']:.2f}, F1 test {ris['f1_test']:.2f}")

tabella = pd.DataFrame(tutti)[["dati", "epoche", "batch", "acc_train", "acc_val",
                               "diff_train_val", "f1_val", "precision_test",
                               "recall_test", "f1_test"]]
tabella.to_csv("risultati/iperparametri.csv", index=False)
print("\nTabella completa salvata in risultati/iperparametri.csv")
print(tabella.to_string(index=False))

# ---------- 3. La combinazione migliore ----------
# Scegliamo guardando la VALIDAZIONE (F1 della classe 1), non il test:
# il test serve solo per il voto finale, altrimenti "bariamo"
migliori = tabella.loc[tabella.groupby("dati")["f1_val"].idxmax()]
migliori.to_csv("risultati/modelli_migliori.csv", index=False)
print("\nCombinazione migliore per ciascun training (scelta sulla validazione):")
print(migliori.to_string(index=False))

# ---------- 4. Curve della loss a 30 epoche: si vede l'overfitting? ----------
fig, assi = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for asse, (nome, storia) in zip(assi, storie_30.items()):
    asse.plot(storia.history["loss"], label="loss training")
    asse.plot(storia.history["val_loss"], label="loss validazione")
    asse.set_title(f"Training {nome}")
    asse.set_xlabel("Epoca")
    asse.legend()
assi[0].set_ylabel("Loss (binary crossentropy)")
plt.suptitle("Curve della loss a 30 epoche")
plt.tight_layout()
plt.savefig("grafici/curve_overfitting.png")
plt.show()

