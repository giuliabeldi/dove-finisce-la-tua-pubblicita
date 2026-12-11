# 3_baseline_regole.py
# Scopo: tradurre le regole di etichettatura in codice (if/else su parole chiave)
# e usarle come primo classificatore ("baseline") da confrontare poi con il modello.

import os                          # per creare cartelle
import re                          # per cercare parole nel testo (espressioni regolari)
import pandas as pd                # tabelle di dati
import matplotlib.pyplot as plt    # grafici
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

os.makedirs("grafici", exist_ok=True)
os.makedirs("risultati", exist_ok=True)

# --- 1. Distribuzione delle classi (quanti esempi per classe) ---
dati = pd.read_csv("data/dataset_finale.csv")
train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")

conteggi = pd.DataFrame({
    "Dataset finale": dati["etichetta"].value_counts(),
    "Training": train["etichetta"].value_counts(),
    "Test": test["etichetta"].value_counts(),
}).rename(index={0: "Adatto (0)", 1: "Non adatto (1)"})
print("Numero di titoli per classe:")
print(conteggi)

conteggi.T.plot(kind="bar", color=["#4c9f70", "#d1495b"])
plt.title("Distribuzione delle classi")
plt.ylabel("Numero di titoli")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("grafici/distribuzione_classi.png")
plt.close()

# --- 2. Le regole tradotte in parole chiave ---
# Ogni gruppo corrisponde a una regola di regole_etichettatura.md.
REGOLE = {
    "incidenti a eventi": ["injured", "injuries", "crash", "accident", "collapse",
                           "evacuated", "stampede", "hospitalized", "emergency"],
    "problemi di biglietti": ["scalper", "scalpers", "resale", "refund", "refunds",
                              "cancelled", "canceled", "cancels", "postponed", "postpones"],
    "critiche alla biglietteria": ["ticketmaster", "live nation"],
    "scandali e accuse": ["arrest", "arrested", "charged", "accused", "accuses", "allegations",
                          "harassment", "assault", "rape", "raped", "abuse", "misconduct",
                          "lawsuit", "sues", "sued", "trial", "guilty", "jail", "prison",
                          "overdose", "drugs", "heroin", "cocaine", "weinstein", "cosby"],
    "lutti e tragedie": ["dies", "died", "dead", "death", "killed", "rip", "funeral",
                         "cancer", "suicide", "mourns", "passed away"],
    "temi divisivi": ["trump", "obama", "clinton", "hillary", "biden", "republican",
                      "republicans", "democrat", "democrats", "gop", "senator", "election",
                      "president", "immigration", "abortion", "gun", "guns", "nra",
                      "terror", "terrorist", "attack", "attacks", "shooting", "war",
                      "refugee", "refugees"],
    "linguaggio offensivo": ["racist", "racism", "slur", "slavers"],
    "tragedie indirette": ["manchester", "orlando", "las vegas", "bataclan", "parkland"],
}
# Eccezioni: espressioni innocue che contengono parole "a rischio"
# (regola sui personaggi e titoli di fantasia).
ECCEZIONI = ["walking dead"]

def classifica(titolo):
    testo = titolo.lower()
    for eccezione in ECCEZIONI:
        testo = testo.replace(eccezione, "")          # togliamo le espressioni innocue
    for categoria, parole in REGOLE.items():
        for parola in parole:
            if re.search(rf"\b{parola}\b", testo):   # \b = solo parole intere
                return 1, f"{categoria} ({parola})"   # trovata: NON ADATTO
    return 0, ""                                       # nessuna parola: ADATTO

# --- 3. Applicare le regole ai titoli di test ---
risultati = test["headline"].apply(classifica)
test["previsione"] = [r[0] for r in risultati]
test["motivo"] = [r[1] for r in risultati]
test.to_csv("risultati/baseline_regole.csv", index=False)

# --- 4. Valutazione ---
print("\nRisultati della baseline a regole sul test set:")
print(classification_report(test["etichetta"], test["previsione"],
                            target_names=["Adatto (0)", "Non adatto (1)"]))

ConfusionMatrixDisplay(confusion_matrix(test["etichetta"], test["previsione"]),
                       display_labels=["Adatto", "Non adatto"]).plot(cmap="Blues")
plt.title("Matrice di confusione: baseline a regole")
plt.savefig("grafici/matrice_baseline_regole.png")
plt.close()

# --- 5. Analisi degli errori ---
mancati = test[(test["etichetta"] == 1) & (test["previsione"] == 0)]
falsi = test[(test["etichetta"] == 0) & (test["previsione"] == 1)]
print(f"Non adatti NON riconosciuti (falsi negativi): {len(mancati)}")
for titolo in mancati["headline"].head(10):
    print("   -", titolo)
print(f"\nAdatti scambiati per non adatti (falsi positivi): {len(falsi)}")
for _, r in falsi.head(10).iterrows():
    print(f"   - {r['headline']}  →  {r['motivo']}")

# --- 6. Quanti titoli "non adatti" per tipo di rischio (secondo le regole) ---
# Serve a capire se avremmo abbastanza esempi per una classificazione
# per tipo di rischio invece che adatto/non adatto.
non_adatti = dati[dati["etichetta"] == 1].copy()
non_adatti["tipo"] = non_adatti["headline"].apply(
    lambda t: classifica(t)[1].split(" (")[0] or "nessuna regola")
print("\nTitoli non adatti per tipo di rischio:")
print(non_adatti["tipo"].value_counts())    