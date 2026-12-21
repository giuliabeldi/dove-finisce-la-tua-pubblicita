# 4_augmentation.py
# Fase 4: data augmentation con titoli sintetici generati da un LLM
# Obiettivo: bilanciare il train aggiungendo titoli "non adatti" (etichetta 1)

import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

os.makedirs("grafici", exist_ok=True)

# ---------- 1. Leggere i dati ----------
train = pd.read_csv("data/train.csv")
train["etichetta"] = train["etichetta"].astype(int)
sintetici = pd.read_csv("data/sintetici_grezzi.csv")

print("Train reale:", len(train), "titoli")
print(train["etichetta"].value_counts().sort_index())
print("Sintetici generati:", len(sintetici))
print("Sintetici per tipo:")
print(sintetici["tipo"].value_counts().sort_index())

# ---------- 2. Pulizia dei sintetici ----------
sintetici["headline"] = sintetici["headline"].astype(str).str.strip()
sintetici = sintetici.drop_duplicates(subset="headline")
sintetici = sintetici[sintetici["headline"].str.split().str.len() >= 3]
print("\nSintetici dopo la pulizia:", len(sintetici))

# ---------- 3. Quanto sono simili ai titoli veri? ----------
# TF-IDF trasforma ogni titolo in un vettore di numeri;
# la similarita' del coseno misura quanto due vettori "puntano nella stessa direzione"
# (0 = nessuna parola in comune, 1 = stesse parole)
tfidf = TfidfVectorizer(lowercase=True, stop_words="english")
tfidf.fit(pd.concat([train["headline"], sintetici["headline"]]))

vett_reali = tfidf.transform(train["headline"])
vett_sint = tfidf.transform(sintetici["headline"])

simil = cosine_similarity(vett_sint, vett_reali)
sintetici["similarita_max"] = simil.max(axis=1)  # titolo reale piu' vicino

SOGLIA = 0.6
troppo_simili = sintetici[sintetici["similarita_max"] > SOGLIA]
print(f"\nSintetici troppo simili a un titolo vero (> {SOGLIA}):", len(troppo_simili))
for _, r in troppo_simili.iterrows():
    print(f"  {r['similarita_max']:.2f}  {r['headline']}")

validi = sintetici[sintetici["similarita_max"] <= SOGLIA].copy()
print("Sintetici validi:", len(validi))
print("Similarita' media con il titolo vero piu' vicino:", round(validi["similarita_max"].mean(), 2))

# ---------- 4. Varieta' lessicale ----------
# Quante parole dei sintetici non compaiono mai nei titoli veri?
parole_reali = set(" ".join(train["headline"]).lower().split())
parole_sint = set(" ".join(validi["headline"]).lower().split())
nuove = parole_sint - parole_reali
print(f"Parole diverse nei sintetici: {len(parole_sint)}, di cui nuove: {len(nuove)} "
      f"({len(nuove) / len(parole_sint) * 100:.0f}%)")

# ---------- 5. Grafico della similarita' ----------
plt.figure(figsize=(7, 4))
plt.hist(sintetici["similarita_max"], bins=20, color="steelblue", edgecolor="white")
plt.axvline(SOGLIA, color="red", linestyle="--", label=f"soglia {SOGLIA}")
plt.xlabel("Similarita' con il titolo vero piu' vicino")
plt.ylabel("Numero di titoli sintetici")
plt.title("Quanto i titoli sintetici assomigliano a quelli veri")
plt.legend()
plt.tight_layout()
plt.savefig("grafici/similarita_sintetici.png")
plt.show()

# ---------- 6. Bilanciare il train ----------
n_adatti = (train["etichetta"] == 0).sum()
n_non_adatti = (train["etichetta"] == 1).sum()
servono = n_adatti - n_non_adatti
print(f"\nPer pareggiare le classi servono {servono} titoli non adatti in piu'")

scelti = validi.sample(frac=1, random_state=42).head(servono).copy()
if len(scelti) < servono:
    print(f"Attenzione: ci sono solo {len(scelti)} sintetici validi, le classi non saranno pari")

scelti["id"] = ["S" + str(i) for i in range(1, len(scelti) + 1)]
scelti["etichetta"] = 1
scelti["sintetico"] = 1
print("Sintetici scelti per tipo:")
print(scelti["tipo"].value_counts().sort_index())

train["sintetico"] = 0
train_bilanciato = pd.concat(
    [train[["id", "headline", "etichetta", "sintetico"]],
     scelti[["id", "headline", "etichetta", "sintetico"]]],
    ignore_index=True,
)

# ---------- 7. Salvare ----------
train_bilanciato.to_csv("data/train_bilanciato.csv", index=False)
scelti.to_csv("data/sintetici_selezionati.csv", index=False)

print("\nTrain bilanciato:", len(train_bilanciato), "titoli")
print(train_bilanciato["etichetta"].value_counts().sort_index())
print("Salvati: data/train_bilanciato.csv e data/sintetici_selezionati.csv")