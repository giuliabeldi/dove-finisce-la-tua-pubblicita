# 8_prova_topk.py
# Prova aggiuntiva: il top-k "simulato" con il prompt rende i titoli piu' vari?
# In Google AI Studio il top-k non si puo' impostare, quindi (come suggerito dal
# professore) lo simuliamo aggiungendo un'istruzione al prompt.
# Confrontiamo tre gruppi di titoli della categoria 4 (scandali, arresti e accuse):
#   - originale: i 55 titoli generati a dicembre (data/sintetici_grezzi.csv)
#   - controllo: 55 titoli generati oggi con lo STESSO prompt di dicembre
#   - simulato:  55 titoli generati oggi con il prompt + la frase sul top-k = 100
# Il gruppo "controllo" serve per un confronto giusto: ogni generazione e' casuale,
# quindi confrontiamo il prompt con top-k e quello senza, generati nello stesso giorno.
# Questi titoli NON entrano nel training: il resto del progetto non cambia.

import os
import itertools
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

os.makedirs("risultati", exist_ok=True)
CATEGORIA = 4

# ---------- 1. Leggere i tre gruppi ----------
originale = pd.read_csv("data/sintetici_grezzi.csv")
originale = originale[originale["tipo"] == CATEGORIA]
# i file di oggi sono nel formato "headline",4 senza riga di intestazione
controllo = pd.read_csv("data/topk_controllo.csv", header=None, names=["headline", "tipo"])
simulato = pd.read_csv("data/topk_simulato.csv", header=None, names=["headline", "tipo"])

gruppi = {"originale": originale, "controllo": controllo, "simulato (top-k 100)": simulato}

# stessa pulizia della Fase 4
for nome, df in gruppi.items():
    df["headline"] = df["headline"].astype(str).str.strip()
    gruppi[nome] = df.drop_duplicates(subset="headline")

train = pd.read_csv("data/train.csv")
parole_reali = set(" ".join(train["headline"]).lower().split())

# TF-IDF addestrato su tutti i titoli, cosi' i tre gruppi sono misurati con lo stesso "metro"
tfidf = TfidfVectorizer(lowercase=True, stop_words="english")
tfidf.fit(pd.concat([train["headline"]] + [df["headline"] for df in gruppi.values()]))
vett_reali = tfidf.transform(train["headline"])

# ---------- 2. Misure di varieta' per ogni gruppo ----------
righe = []
for nome, df in gruppi.items():
    titoli = df["headline"].tolist()
    parole = " ".join(titoli).lower().split()
    vett = tfidf.transform(titoli)

    # a) similarita' media tra i titoli dello stesso gruppo (piu' bassa = piu' vari tra loro)
    sim_interna = cosine_similarity(vett)
    coppie = list(itertools.combinations(range(len(titoli)), 2))
    sim_media_interna = sum(sim_interna[i, j] for i, j in coppie) / len(coppie)

    # b) somiglianza con il titolo vero piu' vicino (come nella Fase 4)
    sim_reali = cosine_similarity(vett, vett_reali).max(axis=1).mean()

    righe.append({
        "gruppo": nome,
        "titoli": len(titoli),
        "parole diverse / parole totali": round(len(set(parole)) / len(parole), 3),
        "similarita media tra loro": round(sim_media_interna, 3),
        "similarita con i titoli veri": round(sim_reali, 3),
        "% parole nuove (mai nei titoli veri)": round(len(set(parole) - parole_reali) / len(set(parole)) * 100, 1),
    })

tabella = pd.DataFrame(righe).set_index("gruppo")
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", None)
print(tabella.T)
tabella.to_csv("risultati/prova_topk.csv")
print("\nSalvato risultati/prova_topk.csv")
print("Come leggerla: titoli piu' vari = piu' parole diverse, similarita' tra loro piu' bassa,")
print("piu' parole nuove. Confrontare soprattutto 'controllo' con 'simulato'.")

