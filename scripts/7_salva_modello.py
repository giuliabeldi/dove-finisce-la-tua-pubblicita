# 7_salva_modello.py
# Fase 7: addestrare UNA VOLTA le reti neurali finali e salvarle su disco,
# cosi' la demo (demo.py) puo' usarle subito, senza riaddestrarle ogni volta.
# Le reti sono identiche a quelle valutate in 6_confronto.py:
# stessi dati, stessa divisione, stesso seed, stessi iperparametri.

import os  # gestisce la creazione della cartella dei modelli
import pandas as pd  # legge i dati e gli iperparametri
import tensorflow as tf  # costruisce e addestra le reti neurali
from sklearn.metrics import precision_score, recall_score, f1_score  # importa le metriche di valutazione

layers = tf.keras.layers  # abbrevia il modulo degli strati Keras
os.makedirs("modelli", exist_ok=True)  # crea la cartella dei modelli se necessario

# Stesse impostazioni della Fase 5
MAX_FEATURES = 5000  # imposta il numero massimo di parole nel vocabolario
SEQUENCE_LENGTH = 30  # imposta la lunghezza massima dei titoli
EMBEDDING_DIM = 16  # imposta la dimensione dei vettori delle parole

# Iperparametri migliori trovati nella Fase 5 (30 epoche, batch 32)
migliori = pd.read_csv("risultati/modelli_migliori.csv").set_index("dati")  # carica gli iperparametri scelti
EPOCHE = int(migliori.loc["bilanciato", "epoche"])  # recupera il numero di epoche migliore
BATCH = int(migliori.loc["bilanciato", "batch"])  # recupera la dimensione del batch migliore

# Il test set serve solo per controllare che le reti salvate siano quelle giuste
test = pd.read_csv("data/test.csv")  # carica i dati di test
x_test = tf.constant(test["headline"].astype(str).tolist())  # prepara i titoli di test per TensorFlow
y_test = test["etichetta"].astype(int).values  # recupera le etichette vere


def prepara_dati(percorso):  # prepara le partizioni di training e validazione
    """Stessa divisione della Fase 5: mescolo con seed 42, 80% training e 20% validazione."""  # documenta la suddivisione usata
    df = pd.read_csv(percorso)  # carica i dati dal file indicato
    df["etichetta"] = df["etichetta"].astype(int)  # converte le etichette in numeri interi
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)  # mescola i dati in modo riproducibile
    taglio = int(len(df) * 0.8)  # calcola la soglia per l'80 per cento dei dati
    tr, val = df.iloc[:taglio], df.iloc[taglio:]  # separa training e validazione
    return (tf.constant(tr["headline"].astype(str).tolist()), tr["etichetta"].values,  # prepara titoli ed etichette di training
            tf.constant(val["headline"].astype(str).tolist()), val["etichetta"].values)  # restituisce titoli ed etichette delle due partizioni


def costruisci_modello(x_train):  # crea e compila la rete neurale
    """Il modello della Lecture_04b (identico alla Fase 5).
    Il TextVectorization e' DENTRO il modello: salvando il modello
    salviamo anche il vocabolario e il preprocessing."""  # spiega che il modello include la preparazione del testo
    vettorizzatore = layers.TextVectorization(  # crea il livello che converte il testo in sequenze
        max_tokens=MAX_FEATURES, output_mode="int", output_sequence_length=SEQUENCE_LENGTH)  # imposta vocabolario e lunghezza
    vettorizzatore.adapt(x_train, batch_size=len(x_train))  # apprende il vocabolario dai dati di training
    modello = tf.keras.Sequential([  # assembla i livelli del modello
        tf.keras.Input(shape=(1,), dtype=tf.string),  # riceve titoli come testo
        vettorizzatore,  # converte il testo in sequenze numeriche
        layers.Embedding(MAX_FEATURES, EMBEDDING_DIM),  # apprende le rappresentazioni delle parole
        layers.Dropout(0.2),  # riduce l'overfitting
        layers.GlobalAveragePooling1D(),  # riduce ogni sequenza a un vettore
        layers.Dropout(0.2),  # applica un secondo dropout
        layers.Dense(1, activation="sigmoid"),  # calcola la probabilita' della classe 1
    ])  # completa la rete sequenziale
    modello.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])  # configura ottimizzatore e perdita
    return modello  # restituisce la rete pronta all'addestramento


def addestra_e_salva(percorso, file_modello, pesi=None):  # addestra una rete e la salva su disco
    x_tr, y_tr, x_val, y_val = prepara_dati(percorso)  # prepara training e validazione
    tf.keras.utils.set_random_seed(42)  # rende riproducibili i risultati
    modello = costruisci_modello(x_tr)  # costruisce il modello con i dati di training
    modello.fit(x_tr, y_tr, validation_data=(x_val, y_val),  # fornisce i dati di addestramento e validazione
                epochs=EPOCHE, batch_size=BATCH, class_weight=pesi, verbose=0)  # addestra il modello con gli iperparametri scelti
    modello.save(file_modello)  # salva struttura, pesi e vocabolario in un unico file

    # Controllo: le metriche sul test devono coincidere con quelle di 6_confronto.py
    pred = (modello.predict(x_test, verbose=0).ravel() > 0.5).astype(int)  # calcola le previsioni binarie sul test
    print(f"Salvato {file_modello}  ->  precision {precision_score(y_test, pred):.3f}, "  # avvia il riepilogo delle metriche del modello
          f"recall {recall_score(y_test, pred):.3f}, F1 {f1_score(y_test, pred):.3f}")  # mostra le metriche del modello salvato


print(f"Addestro le reti finali ({EPOCHE} epoche, batch {BATCH})...")  # annuncia l'avvio degli addestramenti

# 1. Rete addestrata sul training bilanciato con i titoli sintetici (Fase 4)
addestra_e_salva("data/train_bilanciato.csv", "modelli/rete_bilanciata.keras")  # addestra e salva la rete bilanciata

# 2. Rete addestrata sul training normale con class_weight (Fase 6)
train = pd.read_csv("data/train.csv")  # carica il training normale
n0 = (train["etichetta"].astype(int) == 0).sum()  # conta gli esempi adatti
n1 = (train["etichetta"].astype(int) == 1).sum()  # conta gli esempi non adatti
addestra_e_salva("data/train.csv", "modelli/rete_class_weight.keras", pesi={0: 1.0, 1: n0 / n1})  # addestra e salva la rete con pesi di classe

print("Fatto! Ora si puo' lanciare demo.py")  # conferma che i modelli sono pronti
