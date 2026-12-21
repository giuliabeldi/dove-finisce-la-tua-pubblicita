# 7_salva_modello.py
# Fase 7: addestrare UNA VOLTA le reti neurali finali e salvarle su disco,
# cosi' la demo (demo.py) puo' usarle subito, senza riaddestrarle ogni volta.
# Le reti sono identiche a quelle valutate in 6_confronto.py:
# stessi dati, stessa divisione, stesso seed, stessi iperparametri.

import os
import pandas as pd
import tensorflow as tf
from sklearn.metrics import precision_score, recall_score, f1_score

layers = tf.keras.layers
os.makedirs("modelli", exist_ok=True)

# Stesse impostazioni della Fase 5
MAX_FEATURES = 5000
SEQUENCE_LENGTH = 30
EMBEDDING_DIM = 16

# Iperparametri migliori trovati nella Fase 5 (30 epoche, batch 32)
migliori = pd.read_csv("risultati/modelli_migliori.csv").set_index("dati")
EPOCHE = int(migliori.loc["bilanciato", "epoche"])
BATCH = int(migliori.loc["bilanciato", "batch"])

# Il test set serve solo per controllare che le reti salvate siano quelle giuste
test = pd.read_csv("data/test.csv")
x_test = tf.constant(test["headline"].astype(str).tolist())
y_test = test["etichetta"].astype(int).values


def prepara_dati(percorso):
    """Stessa divisione della Fase 5: mescolo con seed 42, 80% training e 20% validazione."""
    df = pd.read_csv(percorso)
    df["etichetta"] = df["etichetta"].astype(int)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    taglio = int(len(df) * 0.8)
    tr, val = df.iloc[:taglio], df.iloc[taglio:]
    return (tf.constant(tr["headline"].astype(str).tolist()), tr["etichetta"].values,
            tf.constant(val["headline"].astype(str).tolist()), val["etichetta"].values)


def costruisci_modello(x_train):
    """Il modello della Lecture_04b (identico alla Fase 5).
    Il TextVectorization e' DENTRO il modello: salvando il modello
    salviamo anche il vocabolario e il preprocessing."""
    vettorizzatore = layers.TextVectorization(
        max_tokens=MAX_FEATURES, output_mode="int", output_sequence_length=SEQUENCE_LENGTH)
    vettorizzatore.adapt(x_train, batch_size=len(x_train))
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


def addestra_e_salva(percorso, file_modello, pesi=None):
    x_tr, y_tr, x_val, y_val = prepara_dati(percorso)
    tf.keras.utils.set_random_seed(42)
    modello = costruisci_modello(x_tr)
    modello.fit(x_tr, y_tr, validation_data=(x_val, y_val),
                epochs=EPOCHE, batch_size=BATCH, class_weight=pesi, verbose=0)
    modello.save(file_modello)  # salva struttura, pesi e vocabolario in un unico file

    # Controllo: le metriche sul test devono coincidere con quelle di 6_confronto.py
    pred = (modello.predict(x_test, verbose=0).ravel() > 0.5).astype(int)
    print(f"Salvato {file_modello}  ->  precision {precision_score(y_test, pred):.3f}, "
          f"recall {recall_score(y_test, pred):.3f}, F1 {f1_score(y_test, pred):.3f}")


print(f"Addestro le reti finali ({EPOCHE} epoche, batch {BATCH})...")

# 1. Rete addestrata sul training bilanciato con i titoli sintetici (Fase 4)
addestra_e_salva("data/train_bilanciato.csv", "modelli/rete_bilanciata.keras")

# 2. Rete addestrata sul training normale con class_weight (Fase 6)
train = pd.read_csv("data/train.csv")
n0 = (train["etichetta"].astype(int) == 0).sum()
n1 = (train["etichetta"].astype(int) == 1).sum()
addestra_e_salva("data/train.csv", "modelli/rete_class_weight.keras", pesi={0: 1.0, 1: n0 / n1})

print("Fatto! Ora si puo' lanciare demo.py")
