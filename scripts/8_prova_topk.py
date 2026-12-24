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

import os  # gestisce la creazione della cartella dei risultati
import itertools  # genera coppie di titoli
import pandas as pd  # legge e manipola tabelle
from sklearn.feature_extraction.text import TfidfVectorizer  # converte i testi in vettori TF-IDF
from sklearn.metrics.pairwise import cosine_similarity  # calcola la similarita' tra vettori

os.makedirs("risultati", exist_ok=True)  # crea la cartella dei risultati se necessario
CATEGORIA = 4  # seleziona la categoria dei titoli da confrontare

# ---------- 1. Leggere i tre gruppi ----------
originale = pd.read_csv("data/sintetici_grezzi.csv")  # carica i titoli sintetici originali
originale = originale[originale["tipo"] == CATEGORIA]  # filtra la categoria scelta
# i file di oggi sono nel formato "headline",4 senza riga di intestazione
controllo = pd.read_csv("data/topk_controllo.csv", header=None, names=["headline", "tipo"])  # carica il gruppo di controllo
simulato = pd.read_csv("data/topk_simulato.csv", header=None, names=["headline", "tipo"])  # carica il gruppo con top-k simulato

gruppi = {"originale": originale, "controllo": controllo, "simulato (top-k 100)": simulato}  # associa un nome a ciascun gruppo

# stessa pulizia della Fase 4
for nome, df in gruppi.items():  # pulisce a turno ciascun gruppo
    df["headline"] = df["headline"].astype(str).str.strip()  # normalizza i titoli e rimuove spazi esterni
    gruppi[nome] = df.drop_duplicates(subset="headline")  # elimina i titoli duplicati

train = pd.read_csv("data/train.csv")  # carica i titoli reali di training
parole_reali = set(" ".join(train["headline"]).lower().split())  # raccoglie le parole presenti nei titoli reali

# TF-IDF addestrato su tutti i titoli, cosi' i tre gruppi sono misurati con lo stesso "metro"
tfidf = TfidfVectorizer(lowercase=True, stop_words="english")  # configura la vettorizzazione dei testi in inglese
tfidf.fit(pd.concat([train["headline"]] + [df["headline"] for df in gruppi.values()]))  # apprende il vocabolario comune ai gruppi
vett_reali = tfidf.transform(train["headline"])  # trasforma i titoli reali in vettori

# ---------- 2. Misure di varieta' per ogni gruppo ----------
righe = []  # raccoglie le misure di ogni gruppo
for nome, df in gruppi.items():  # analizza ciascun gruppo di titoli
    titoli = df["headline"].tolist()  # estrae i titoli come lista
    parole = " ".join(titoli).lower().split()  # suddivide i titoli in parole minuscole
    vett = tfidf.transform(titoli)  # converte i titoli del gruppo in vettori

    # a) similarita' media tra i titoli dello stesso gruppo (piu' bassa = piu' vari tra loro)
    sim_interna = cosine_similarity(vett)  # calcola la similarita' tra tutte le coppie del gruppo
    coppie = list(itertools.combinations(range(len(titoli)), 2))  # elenca le coppie distinte di titoli
    sim_media_interna = sum(sim_interna[i, j] for i, j in coppie) / len(coppie)  # calcola la similarita' media interna

    # b) somiglianza con il titolo vero piu' vicino (come nella Fase 4)
    sim_reali = cosine_similarity(vett, vett_reali).max(axis=1).mean()  # misura la similarita' media col titolo reale piu' vicino

    righe.append({  # aggiunge le misure raccolte per il gruppo
        "gruppo": nome,  # registra il nome del gruppo
        "titoli": len(titoli),  # registra il numero di titoli
        "parole diverse / parole totali": round(len(set(parole)) / len(parole), 3),  # calcola la varieta' lessicale
        "similarita media tra loro": round(sim_media_interna, 3),  # registra la similarita' interna media
        "similarita con i titoli veri": round(sim_reali, 3),  # registra la similarita' ai titoli reali
        "% parole nuove (mai nei titoli veri)": round(len(set(parole) - parole_reali) / len(set(parole)) * 100, 1),  # calcola la percentuale di parole nuove
    })  # completa l'aggiunta delle metriche del gruppo

tabella = pd.DataFrame(righe).set_index("gruppo")  # crea la tabella delle misure indicizzate per gruppo
pd.set_option("display.width", 200)  # allarga la visualizzazione della tabella
pd.set_option("display.max_columns", None)  # mostra tutte le colonne della tabella
print(tabella.T)  # stampa le metriche con i gruppi in colonna
tabella.to_csv("risultati/prova_topk.csv")  # salva il confronto su file
print("\nSalvato risultati/prova_topk.csv")  # conferma il salvataggio
print("Come leggerla: titoli piu' vari = piu' parole diverse, similarita' tra loro piu' bassa,")  # introduce le indicazioni per interpretare i risultati
print("piu' parole nuove. Confrontare soprattutto 'controllo' con 'simulato'.")  # spiega come interpretare il confronto

