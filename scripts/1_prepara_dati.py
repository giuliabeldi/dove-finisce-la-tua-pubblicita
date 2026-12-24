# 1_prepara_dati.py
# Scopo: dal dataset originale di HuffPost estrarre i titoli della categoria
# ENTERTAINMENT e preparare i file da etichettare a mano.

import os            # serve per creare cartelle sul computer
import pandas as pd  # serve per leggere e lavorare con tabelle di dati

# --- 1. Caricare il dataset originale ---
# Il file è in formato "JSON Lines": ogni riga del file è una notizia.
df = pd.read_json("News_Category_Dataset_v3.json", lines=True)  # legge il dataset in formato JSON Lines
print("Notizie totali:", len(df))  # mostra il numero totale di notizie

# --- 2. Tenere solo la categoria ENTERTAINMENT ---
df = df[df["category"] == "ENTERTAINMENT"]  # seleziona le notizie di intrattenimento
print("Notizie ENTERTAINMENT:", len(df))  # mostra quante notizie appartengono alla categoria

# --- 3. Pulizia: teniamo solo il titolo, togliamo titoli vuoti e duplicati ---
df = df[["headline"]]  # mantiene solo la colonna dei titoli
df = df.dropna(subset=["headline"])                # toglie i titoli mancanti
df = df[df["headline"].str.strip() != ""]          # toglie i titoli fatti solo di spazi
df = df.drop_duplicates(subset=["headline"])       # toglie i titoli ripetuti
print("Titoli dopo la pulizia:", len(df))  # mostra quanti titoli restano

# --- 4. Estrarre 950 titoli a caso ---
# random_state=42 rende l'estrazione riproducibile:
# chiunque esegua lo script ottiene esattamente gli stessi 950 titoli.
campione = df.sample(n=950, random_state=42).reset_index(drop=True)  # estrae 950 titoli in modo riproducibile
campione.insert(0, "id", range(1, 951))   # numero identificativo per ogni titolo
campione["etichetta"] = ""                # da compilare a mano: 0 = adatto, 1 = non adatto

# --- 5. Dividere il campione tra le tre etichettatrici ---
comuni   = campione.iloc[0:50]     # id 1-50: li etichettiamo tutte e tre
parte_gb = campione.iloc[50:350]   # id 51-350: GiuliaB
parte_gm = campione.iloc[350:650]  # id 351-650: GiuliaM
parte_mz = campione.iloc[650:950]  # id 651-950: MartinaZ

# --- 6. Salvare i file nella cartella "data" ---
os.makedirs("data", exist_ok=True)   # crea la cartella se non esiste già
pd.concat([comuni, parte_gb]).to_csv("data/da_etichettare_giuliab.csv", index=False)  # salva i titoli assegnati a GiuliaB
pd.concat([comuni, parte_gm]).to_csv("data/da_etichettare_giuliam.csv", index=False)  # salva i titoli assegnati a GiuliaM
pd.concat([comuni, parte_mz]).to_csv("data/da_etichettare_martinaz.csv", index=False)  # salva i titoli assegnati a MartinaZ

print("Fatto! Creati 3 file nella cartella data/, ciascuno con 350 titoli.")  # conferma il completamento