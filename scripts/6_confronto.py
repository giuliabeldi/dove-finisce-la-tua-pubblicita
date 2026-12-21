# 6_confronto.py
# Fase 6: confronto finale tra i modelli, tutti valutati sullo STESSO test set (190 titoli veri)
#   1. Baseline a regole (Fase 3)
#   2. Rete neurale con training normale (sbilanciato)
#   3. Rete neurale con training normale + class_weight
#   4. Rete neurale con training bilanciato (titoli sintetici, Fase 4)

import os
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.metrics import (precision_score, recall_score, f1_score,
                             accuracy_score, confusion_matrix, ConfusionMatrixDisplay)

layers = tf.keras.layers
os.makedirs("risultati", exist_ok=True)
os.makedirs("grafici", exist_ok=True)

# Stesse impostazioni della Fase 5
MAX_FEATURES = 5000
SEQUENCE_LENGTH = 30
EMBEDDING_DIM = 16

# ---------- 1. Test set e predizioni della baseline ----------
test = pd.read_csv("data/test.csv")
test["etichetta"] = test["etichetta"].astype(int)
x_test = tf.constant(test["headline"].astype(str).tolist())
y_test = test["etichetta"].values

baseline = pd.read_csv("risultati/baseline_regole.csv")
print("Colonne del file della baseline:", list(baseline.columns))
# Cerchiamo la colonna con le predizioni della baseline
candidate = [c for c in baseline.columns
             if c not in ("id", "headline", "etichetta", "tipo")
             and set(baseline[c].dropna().unique()) <= {0, 1}]
if not candidate:
    raise SystemExit("Non trovo la colonna con le predizioni della baseline: manda a Claude le colonne stampate sopra")
col_pred = candidate[0]
print("Uso la colonna:", col_pred)
chiave = "id" if "id" in baseline.columns else "headline"
test = test.merge(baseline[[chiave, col_pred]], on=chiave, how="left")
if test[col_pred].isna().any():
    raise SystemExit("Alcuni titoli del test non hanno la predizione della baseline: avvisa Claude")
predizioni = {"Baseline a regole": test[col_pred].astype(int).values}

# ---------- 2. Iperparametri migliori trovati nella Fase 5 ----------
migliori = pd.read_csv("risultati/modelli_migliori.csv").set_index("dati")
print("\nIperparametri presi dalla Fase 5:")
print(migliori[["epoche", "batch"]])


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
    """Il modello della Lecture_04b (identico alla Fase 5)."""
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


def addestra_e_predici(percorso, epoche, batch, pesi=None):
    x_tr, y_tr, x_val, y_val = prepara_dati(percorso)
    tf.keras.utils.set_random_seed(42)
    modello = costruisci_modello(x_tr)
    modello.fit(x_tr, y_tr, validation_data=(x_val, y_val),
                epochs=epoche, batch_size=batch, class_weight=pesi, verbose=0)
    return (modello.predict(x_test, verbose=0).ravel() > 0.5).astype(int)


# ---------- 3. Le tre reti neurali ----------
print("\nAddestro le reti (ci vuole circa un minuto)...")

e, b = int(migliori.loc["normale", "epoche"]), int(migliori.loc["normale", "batch"])
predizioni["Rete - train normale"] = addestra_e_predici("data/train.csv", e, b)

# class_weight: sbagliare un titolo "non adatto" costa di piu', in proporzione a quanto e' raro
# (600 adatti / 156 non adatti -> peso circa 3.85 per la classe 1)
train_normale = pd.read_csv("data/train.csv")
n0 = (train_normale["etichetta"].astype(int) == 0).sum()
n1 = (train_normale["etichetta"].astype(int) == 1).sum()
pesi = {0: 1.0, 1: n0 / n1}
print(f"Pesi delle classi per class_weight: {pesi[0]} e {pesi[1]:.2f}")
# Per un confronto alla pari usiamo gli stessi iperparametri della rete bilanciata
e_b, b_b = int(migliori.loc["bilanciato", "epoche"]), int(migliori.loc["bilanciato", "batch"])
predizioni["Rete - normale + class_weight"] = addestra_e_predici("data/train.csv", e_b, b_b, pesi)

predizioni["Rete - train bilanciato"] = addestra_e_predici("data/train_bilanciato.csv", e_b, b_b)

# ---------- 4. Tabella delle metriche ----------
righe = []
for nome, pred in predizioni.items():
    righe.append({
        "modello": nome,
        "precision": round(precision_score(y_test, pred, zero_division=0), 3),
        "recall": round(recall_score(y_test, pred, zero_division=0), 3),
        "f1": round(f1_score(y_test, pred, zero_division=0), 3),
        "accuracy": round(accuracy_score(y_test, pred), 3),
        "non_adatti_trovati": f"{int(((pred == 1) & (y_test == 1)).sum())} su {int(y_test.sum())}",
        "falsi_allarmi": int(((pred == 1) & (y_test == 0)).sum()),
    })
confronto = pd.DataFrame(righe)
confronto.to_csv("risultati/confronto_modelli.csv", index=False)
print("\nCONFRONTO SUL TEST SET (metriche della classe 1 = non adatto)")
print(confronto.to_string(index=False))

# ---------- 5. Matrici di confusione ----------
fig, assi = plt.subplots(1, 4, figsize=(18, 4.5))
for asse, (nome, pred) in zip(assi, predizioni.items()):
    cm = confusion_matrix(y_test, pred, labels=[0, 1])
    ConfusionMatrixDisplay(cm, display_labels=["Adatto", "Non adatto"]).plot(
        ax=asse, cmap="Blues", colorbar=False)
    asse.set_title(nome, fontsize=10)
plt.suptitle("Matrici di confusione sul test set (190 titoli veri)")
plt.tight_layout()
plt.savefig("grafici/matrici_confronto.png")

# ---------- 6. Grafico a barre ----------
grafico = confronto.set_index("modello")[["precision", "recall", "f1"]]
grafico.plot(kind="bar", figsize=(10, 5), rot=0, ylim=(0, 1))
plt.title("Confronto dei modelli sul test set (classe non adatto)")
plt.ylabel("Valore")
plt.xticks(fontsize=8)
plt.tight_layout()
plt.savefig("grafici/confronto_modelli.png")

# ---------- 7. Analisi degli errori ----------
test["pred_baseline"] = predizioni["Baseline a regole"]
test["pred_bilanciato"] = predizioni["Rete - train bilanciato"]
non_adatti = test[test["etichetta"] == 1]

solo_baseline = non_adatti[(non_adatti["pred_baseline"] == 1) & (non_adatti["pred_bilanciato"] == 0)]
solo_rete = non_adatti[(non_adatti["pred_baseline"] == 0) & (non_adatti["pred_bilanciato"] == 1)]
nessuno = non_adatti[(non_adatti["pred_baseline"] == 0) & (non_adatti["pred_bilanciato"] == 0)]

print(f"\nNon adatti trovati SOLO dalla baseline: {len(solo_baseline)}")
for t in solo_baseline["headline"]:
    print("   -", t)
print(f"\nNon adatti trovati SOLO dalla rete bilanciata: {len(solo_rete)}")
for t in solo_rete["headline"]:
    print("   -", t)
print(f"\nNon adatti che NESSUNO dei due riconosce: {len(nessuno)}")
for t in nessuno["headline"]:
    print("   -", t)

errori = pd.concat([
    solo_baseline.assign(caso="solo baseline"),
    solo_rete.assign(caso="solo rete bilanciata"),
    nessuno.assign(caso="nessuno dei due"),
])[["caso", "headline"]]
errori.to_csv("risultati/errori_confronto.csv", index=False)
print("\nSalvati: risultati/confronto_modelli.csv, risultati/errori_confronto.csv,")
print("         grafici/matrici_confronto.png, grafici/confronto_modelli.png")
plt.show()

