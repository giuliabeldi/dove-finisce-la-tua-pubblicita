# regole_baseline.py
# Le regole di etichettatura tradotte in parole chiave e la funzione classifica().
# Sono in un file a parte perche' le usano sia 3_baseline_regole.py sia demo.py:
# cosi' le regole esistono in un solo posto e sono sempre identiche.

import re    # per cercare parole nel testo (espressioni regolari)

# Ogni gruppo corrisponde a una regola di regole_etichettatura.md.
REGOLE = {  # associa ogni categoria alle parole chiave da cercare
    "incidenti a eventi": ["injured", "injuries", "crash", "accident", "collapse",  # apre l'elenco dei termini sugli incidenti
                           "evacuated", "stampede", "hospitalized", "emergency"],  # elenca i termini legati agli incidenti
    "problemi di biglietti": ["scalper", "scalpers", "resale", "refund", "refunds",  # apre l'elenco dei termini sui biglietti
                              "cancelled", "canceled", "cancels", "postponed", "postpones"],  # elenca i termini sui problemi dei biglietti
    "critiche alla biglietteria": ["ticketmaster", "live nation"],  # elenca i nomi delle biglietterie criticati
    "scandali e accuse": ["arrest", "arrested", "charged", "accused", "accuses", "allegations",  # apre l'elenco dei termini su scandali e accuse
                          "harassment", "assault", "rape", "raped", "abuse", "misconduct",  # aggiunge termini relativi a condotte illecite
                          "lawsuit", "sues", "sued", "trial", "guilty", "jail", "prison",  # aggiunge termini relativi a cause e condanne
                          "overdose", "drugs", "heroin", "cocaine", "weinstein", "cosby"],  # elenca i termini legati a scandali e accuse
    "lutti e tragedie": ["dies", "died", "dead", "death", "killed", "rip", "funeral",  # apre l'elenco dei termini su lutti e tragedie
                         "cancer", "suicide", "mourns", "passed away"],  # elenca i termini legati a lutti e tragedie
    "temi divisivi": ["trump", "obama", "clinton", "hillary", "biden", "republican",  # apre l'elenco dei termini politici
                      "republicans", "democrat", "democrats", "gop", "senator", "election",  # aggiunge partiti e termini elettorali
                      "president", "immigration", "abortion", "gun", "guns", "nra",  # aggiunge temi divisivi
                      "terror", "terrorist", "attack", "attacks", "shooting", "war",  # include parole su politica e conflitti
                      "refugee", "refugees"],  # completa i termini sui temi divisivi
    "linguaggio offensivo": ["racist", "racism", "slur", "slavers"],  # elenca i termini offensivi
    "tragedie indirette": ["manchester", "orlando", "las vegas", "bataclan", "parkland"],  # elenca luoghi associati a tragedie
}  # completa la mappa delle regole
# Eccezioni: espressioni innocue che contengono parole "a rischio"
# (regola sui personaggi e titoli di fantasia).
ECCEZIONI = ["walking dead"]  # elenca le espressioni da ignorare

def classifica(titolo):  # assegna un'etichetta e un motivo in base alle parole chiave
    testo = titolo.lower()  # uniforma il testo in minuscolo
    for eccezione in ECCEZIONI:  # controlla le espressioni escluse
        testo = testo.replace(eccezione, "")          # togliamo le espressioni innocue
    for categoria, parole in REGOLE.items():  # controlla le categorie definite
        for parola in parole:  # cerca ciascuna parola della categoria
            if re.search(rf"\b{parola}\b", testo):   # \b = solo parole intere
                return 1, f"{categoria} ({parola})"   # trovata: NON ADATTO
    return 0, ""                                       # nessuna parola: ADATTO