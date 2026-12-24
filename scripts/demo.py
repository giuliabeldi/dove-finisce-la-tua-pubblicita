# demo.py
# Fase di INFERENZA: si scrive un titolo di notizia nel terminale
# e i modelli gia' addestrati dicono se e' ADATTO o NON ADATTO
# alla pubblicita' di una biglietteria di eventi.
# Prima di usarla bisogna aver eseguito UNA VOLTA 7_salva_modello.py.

import os  # controlla percorsi e file dei modelli
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"   # nasconde i messaggi tecnici di TensorFlow
import tensorflow as tf  # carica le reti neurali salvate

# ---------- 1. La baseline a regole ----------
# Stesse parole chiave e stessa funzione della Fase 3 (file regole_baseline.py)
from regole_baseline import classifica as classifica_regole  # importa la classificazione basata su regole

# ---------- 2. Caricare le reti gia' addestrate ----------
print("Carico i modelli...")  # annuncia il caricamento delle reti
MODELLI = {  # associa un nome descrittivo al percorso di ciascuna rete
    "Rete bilanciata (sintetici)": "modelli/rete_bilanciata.keras",  # percorso del modello bilanciato
    "Rete con class_weight": "modelli/rete_class_weight.keras",  # percorso del modello con pesi di classe
}  # completa la mappa dei modelli da caricare
reti = {}  # raccoglie i modelli caricati
for nome, file in MODELLI.items():  # carica ogni rete registrata
    if not os.path.exists(file):  # verifica che il file del modello esista
        raise SystemExit(f"Manca {file}: eseguire prima 7_salva_modello.py")  # interrompe se il modello non e' stato creato
    reti[nome] = tf.keras.models.load_model(file)   # niente riaddestramento


def esito(etichetta):  # converte un'etichetta in una descrizione leggibile
    return "1 - NON ADATTO" if etichetta == 1 else "0 - ADATTO"  # restituisce la descrizione corrispondente


def analizza(titolo):  # valuta e mostra le previsioni per un titolo
    """Stampa la decisione dei tre modelli per un titolo."""  # documenta la funzione di analisi
    print()  # lascia una riga vuota prima dei risultati
    etichetta, motivo = classifica_regole(titolo)  # ottiene la previsione e il motivo della baseline
    motivo = motivo if motivo else "nessuna parola chiave"  # usa un testo alternativo se non ci sono corrispondenze
    print(f"  Baseline a regole            -> {esito(etichetta):15} motivo: {motivo}")  # mostra il risultato della baseline
    for nome, rete in reti.items():  # valuta il titolo con ciascuna rete
        # La rete contiene il suo TextVectorization: riceve il testo grezzo
        # e applica da sola lo stesso preprocessing del training
        p_non_adatto = float(rete.predict(tf.constant([titolo]), verbose=0)[0][0])  # calcola la probabilita' della classe non adatta
        etichetta = 1 if p_non_adatto > 0.5 else 0  # assegna l'etichetta usando la soglia 0.5
        print(f"  {nome:28} -> {esito(etichetta):15} "  # avvia la riga con il nome del modello
              f"P(adatto) = {1 - p_non_adatto:.2f}   P(non adatto) = {p_non_adatto:.2f}")  # mostra le probabilita' delle due classi
    print()  # lascia una riga vuota dopo i risultati


# ---------- 3. Il ciclo della demo ----------
print("=" * 70)  # stampa il separatore iniziale
print(" DOVE FINISCE LA TUA PUBBLICITA'? - Demo di brand safety")  # mostra il titolo della demo
print(" Scrivi un titolo di notizia IN INGLESE e premi Invio.")  # indica come inserire un titolo
print(" Per uscire scrivi 'esci' (oppure premi Ctrl + C).")  # indica come terminare la demo
print("=" * 70)  # stampa il separatore finale dell'intestazione

while True:  # continua a chiedere titoli finche' l'utente non esce
    try:  # gestisce l'inserimento interattivo
        titolo = input("Titolo > ").strip()  # legge il titolo e rimuove spazi esterni
    except (KeyboardInterrupt, EOFError):   # Ctrl + C o Ctrl + D
        print("\nDemo chiusa.")  # comunica la chiusura della demo
        break  # termina il ciclo interattivo

    if titolo == "":  # verifica se non e' stato inserito testo
        print("  Non hai scritto niente: inserisci un titolo.")  # chiede di inserire un titolo
        continue  # torna alla richiesta successiva
    if titolo.lower() in ("esci", "exit", "quit", "q"):  # controlla i comandi di uscita
        print("Demo chiusa.")  # comunica la chiusura della demo
        break  # termina il ciclo interattivo
    if len(titolo.split()) < 3:  # controlla se il titolo e' piu' corto dei dati di addestramento
        print("  Attenzione: titolo molto corto, i modelli sono stati addestrati su titoli di almeno 3 parole.")  # avvisa della lunghezza ridotta

    try:  # prova a eseguire la classificazione dei modelli
        analizza(titolo)  # mostra le valutazioni per il titolo inserito
    except Exception as errore:   # qualsiasi problema imprevisto non chiude la demo
        print(f"  Errore durante l'analisi: {errore}")  # mostra l'errore verificatosi

