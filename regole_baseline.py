# regole_baseline.py
# Le regole di etichettatura tradotte in parole chiave e la funzione classifica().
# Sono in un file a parte perche' le usano sia 3_baseline_regole.py sia demo.py:
# cosi' le regole esistono in un solo posto e sono sempre identiche.

import re    # per cercare parole nel testo (espressioni regolari)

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