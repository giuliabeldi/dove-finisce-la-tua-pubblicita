# demo.py
# Fase di INFERENZA: si scrive un titolo di notizia nel terminale
# e i modelli gia' addestrati dicono se e' ADATTO o NON ADATTO
# alla pubblicita' di una biglietteria di eventi.
# Prima di usarla bisogna aver eseguito UNA VOLTA 7_salva_modello.py.

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"   # nasconde i messaggi tecnici di TensorFlow
import tensorflow as tf

# ---------- 1. La baseline a regole ----------
# Stesse parole chiave e stessa funzione della Fase 3 (file regole_baseline.py)
from regole_baseline import classifica as classifica_regole

# ---------- 2. Caricare le reti gia' addestrate ----------
print("Carico i modelli...")
MODELLI = {
    "Rete bilanciata (sintetici)": "modelli/rete_bilanciata.keras",
    "Rete con class_weight": "modelli/rete_class_weight.keras",
}
reti = {}
for nome, file in MODELLI.items():
    if not os.path.exists(file):
        raise SystemExit(f"Manca {file}: eseguire prima 7_salva_modello.py")
    reti[nome] = tf.keras.models.load_model(file)   # niente riaddestramento


def esito(etichetta):
    return "1 - NON ADATTO" if etichetta == 1 else "0 - ADATTO"


def analizza(titolo):
    """Stampa la decisione dei tre modelli per un titolo."""
    print()
    etichetta, motivo = classifica_regole(titolo)
    motivo = motivo if motivo else "nessuna parola chiave"
    print(f"  Baseline a regole            -> {esito(etichetta):15} motivo: {motivo}")
    for nome, rete in reti.items():
        # La rete contiene il suo TextVectorization: riceve il testo grezzo
        # e applica da sola lo stesso preprocessing del training
        p_non_adatto = float(rete.predict(tf.constant([titolo]), verbose=0)[0][0])
        etichetta = 1 if p_non_adatto > 0.5 else 0
        print(f"  {nome:28} -> {esito(etichetta):15} "
              f"P(adatto) = {1 - p_non_adatto:.2f}   P(non adatto) = {p_non_adatto:.2f}")
    print()


# ---------- 3. Il ciclo della demo ----------
print("=" * 70)
print(" DOVE FINISCE LA TUA PUBBLICITA'? - Demo di brand safety")
print(" Scrivi un titolo di notizia IN INGLESE e premi Invio.")
print(" Per uscire scrivi 'esci' (oppure premi Ctrl + C).")
print("=" * 70)

while True:
    try:
        titolo = input("Titolo > ").strip()
    except (KeyboardInterrupt, EOFError):   # Ctrl + C o Ctrl + D
        print("\nDemo chiusa.")
        break

    if titolo == "":
        print("  Non hai scritto niente: inserisci un titolo.")
        continue
    if titolo.lower() in ("esci", "exit", "quit", "q"):
        print("Demo chiusa.")
        break
    if len(titolo.split()) < 3:
        print("  Attenzione: titolo molto corto, i modelli sono stati addestrati su titoli di almeno 3 parole.")

    try:
        analizza(titolo)
    except Exception as errore:   # qualsiasi problema imprevisto non chiude la demo
        print(f"  Errore durante l'analisi: {errore}")

