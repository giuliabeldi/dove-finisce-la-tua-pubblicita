# 4_augmentation.py
# Fase 4: data augmentation con titoli sintetici generati da un LLM
# Obiettivo: bilanciare il train aggiungendo titoli "non adatti" (etichetta 1)

import os  # gestisce la creazione delle cartelle
import pandas as pd  # legge e manipola tabelle
import matplotlib.pyplot as plt  # crea il grafico delle similarita'
from sklearn.feature_extraction.text import TfidfVectorizer  # converte i testi in vettori TF-IDF
from sklearn.metrics.pairwise import cosine_similarity  # calcola la similarita' tra vettori

os.makedirs("grafici", exist_ok=True)  # crea la cartella dei grafici se necessario

# ---------- 1. Leggere i dati ----------
train = pd.read_csv("data/train.csv")  # carica i dati reali di addestramento
train["etichetta"] = train["etichetta"].astype(int)  # converte le etichette in numeri interi
sintetici = pd.read_csv("data/sintetici_grezzi.csv")  # carica i titoli sintetici generati

print("Train reale:", len(train), "titoli")  # mostra quanti titoli reali ci sono
print(train["etichetta"].value_counts().sort_index())  # mostra i conteggi delle etichette reali
print("Sintetici generati:", len(sintetici))  # mostra quanti titoli sintetici sono stati caricati
print("Sintetici per tipo:")  # introduce i conteggi dei tipi sintetici
print(sintetici["tipo"].value_counts().sort_index())  # mostra quanti sintetici ci sono per tipo

# ---------- 2. Pulizia dei sintetici ----------
sintetici["headline"] = sintetici["headline"].astype(str).str.strip()  # converte i titoli in testo e rimuove spazi esterni
sintetici = sintetici.drop_duplicates(subset="headline")  # elimina i titoli duplicati
sintetici = sintetici[sintetici["headline"].str.split().str.len() >= 3]  # scarta i titoli con meno di tre parole
print("\nSintetici dopo la pulizia:", len(sintetici))  # mostra quanti titoli restano

# ---------- 3. Quanto sono simili ai titoli veri? ----------
# TF-IDF trasforma ogni titolo in un vettore di numeri;
# la similarita' del coseno misura quanto due vettori "puntano nella stessa direzione"
# (0 = nessuna parola in comune, 1 = stesse parole)
tfidf = TfidfVectorizer(lowercase=True, stop_words="english")  # configura la vettorizzazione dei titoli in inglese
tfidf.fit(pd.concat([train["headline"], sintetici["headline"]]))  # apprende il vocabolario dei titoli reali e sintetici

vett_reali = tfidf.transform(train["headline"])  # trasforma i titoli reali in vettori
vett_sint = tfidf.transform(sintetici["headline"])  # trasforma i titoli sintetici in vettori

simil = cosine_similarity(vett_sint, vett_reali)  # calcola la similarita' tra sintetici e titoli reali
sintetici["similarita_max"] = simil.max(axis=1)  # titolo reale piu' vicino

SOGLIA = 0.6  # stabilisce il limite massimo di similarita' accettabile
troppo_simili = sintetici[sintetici["similarita_max"] > SOGLIA]  # seleziona i titoli oltre la soglia
print(f"\nSintetici troppo simili a un titolo vero (> {SOGLIA}):", len(troppo_simili))  # mostra quanti titoli sono troppo simili
for _, r in troppo_simili.iterrows():  # scorre i titoli sintetici troppo simili
    print(f"  {r['similarita_max']:.2f}  {r['headline']}")  # mostra punteggio e titolo

validi = sintetici[sintetici["similarita_max"] <= SOGLIA].copy()  # conserva i sintetici entro la soglia
print("Sintetici validi:", len(validi))  # mostra quanti sintetici sono stati accettati
print("Similarita' media con il titolo vero piu' vicino:", round(validi["similarita_max"].mean(), 2))  # mostra la similarita' media

# ---------- 4. Varieta' lessicale ----------
# Quante parole dei sintetici non compaiono mai nei titoli veri?
parole_reali = set(" ".join(train["headline"]).lower().split())  # crea l'insieme delle parole dei titoli reali
parole_sint = set(" ".join(validi["headline"]).lower().split())  # crea l'insieme delle parole dei sintetici validi
nuove = parole_sint - parole_reali  # individua le parole presenti solo nei sintetici
print(f"Parole diverse nei sintetici: {len(parole_sint)}, di cui nuove: {len(nuove)} "  # avvia il riepilogo della varieta' lessicale
      f"({len(nuove) / len(parole_sint) * 100:.0f}%)")  # mostra quante parole sono nuove e la loro percentuale

# ---------- 5. Grafico della similarita' ----------
plt.figure(figsize=(7, 4))  # crea una figura per il grafico
plt.hist(sintetici["similarita_max"], bins=20, color="steelblue", edgecolor="white")  # disegna la distribuzione delle similarita'
plt.axvline(SOGLIA, color="red", linestyle="--", label=f"soglia {SOGLIA}")  # segna la soglia di accettazione
plt.xlabel("Similarita' con il titolo vero piu' vicino")  # etichetta l'asse orizzontale
plt.ylabel("Numero di titoli sintetici")  # etichetta l'asse verticale
plt.title("Quanto i titoli sintetici assomigliano a quelli veri")  # imposta il titolo del grafico
plt.legend()  # mostra la legenda della soglia
plt.tight_layout()  # sistema gli spazi della figura
plt.savefig("grafici/similarita_sintetici.png")  # salva il grafico
plt.show()  # visualizza il grafico

# ---------- 6. Bilanciare il train ----------
n_adatti = (train["etichetta"] == 0).sum()  # conta i titoli adatti nel training
n_non_adatti = (train["etichetta"] == 1).sum()  # conta i titoli non adatti nel training
servono = n_adatti - n_non_adatti  # calcola quanti titoli non adatti aggiungere
print(f"\nPer pareggiare le classi servono {servono} titoli non adatti in piu'")  # comunica il numero richiesto

scelti = validi.sample(frac=1, random_state=42).head(servono).copy()  # mescola i sintetici validi e ne seleziona quelli necessari
if len(scelti) < servono:  # verifica se i sintetici validi sono insufficienti
    print(f"Attenzione: ci sono solo {len(scelti)} sintetici validi, le classi non saranno pari")  # avvisa che le classi resteranno sbilanciate

scelti["id"] = ["S" + str(i) for i in range(1, len(scelti) + 1)]  # assegna un identificativo a ogni sintetico scelto
scelti["etichetta"] = 1  # etichetta i sintetici come non adatti
scelti["sintetico"] = 1  # contrassegna i record sintetici
print("Sintetici scelti per tipo:")  # introduce il riepilogo dei sintetici selezionati
print(scelti["tipo"].value_counts().sort_index())  # mostra quanti sintetici sono stati scelti per tipo

train["sintetico"] = 0  # contrassegna i record reali come non sintetici
train_bilanciato = pd.concat(  # combina i dati reali e quelli sintetici
    [train[["id", "headline", "etichetta", "sintetico"]],  # seleziona le colonne dei titoli reali
     scelti[["id", "headline", "etichetta", "sintetico"]]],  # seleziona le stesse colonne dei sintetici
    ignore_index=True,  # ricrea l'indice consecutivo nel dataset unito
)  # unisce titoli reali e sintetici in un training bilanciato

# ---------- 7. Salvare ----------
train_bilanciato.to_csv("data/train_bilanciato.csv", index=False)  # salva il training bilanciato
scelti.to_csv("data/sintetici_selezionati.csv", index=False)  # salva i sintetici scelti separatamente

print("\nTrain bilanciato:", len(train_bilanciato), "titoli")  # mostra la dimensione del training bilanciato
print(train_bilanciato["etichetta"].value_counts().sort_index())  # mostra i conteggi delle etichette
print("Salvati: data/train_bilanciato.csv e data/sintetici_selezionati.csv")  # conferma i file creati