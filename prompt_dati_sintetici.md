# Dati sintetici: come sono stati generati

## Strumento e parametri
- Strumento: Google AI Studio (browser, piano gratuito)
- Modello: Gemini Robotics-ER 2 Preview (gemini-robotics-er-2-preview)
- Temperature: 1.5 (valore predefinito: 1)
- Top P: 0.95 (valore predefinito, lasciato invariato)
- Top K: non disponibile nell'interfaccia (simulato tramite il prompt, vedi sotto)
- Thinking level: High
- Strumenti disattivati: Grounding with Google Search, URL context, Code execution,
  Function calling, Structured outputs
- Motivo della scelta del modello: tra i modelli gratuiti disponibili in AI Studio
  era uno dei pochi che permetteva di modificare la temperatura

## Perché questi parametri
Seguendo la Lecture 07 (Bruno, 2026, slide 18–26), volevamo titoli vari e poco
prevedibili, che aggiungessero varietà al dataset invece di imitare i titoli che
avevamo già.

- **Temperatura 1.5.** Con T = 1 la distribuzione delle probabilità resta quella
  originale; con T > 1 le parole meno probabili acquistano peso e il testo
  diventa più vario e creativo (slide 18). Il valore 1.5 rientra nell'intervallo
  0–2 (slide 20).
- **Top-p 0.95.** Il modello sceglie tra le parole più probabili finché la loro
  probabilità complessiva arriva al 95% (slide 24–25). È il valore predefinito di
  AI Studio: l'abbiamo lasciato perché è già alto, quindi lascia molta scelta al
  modello. Negli esempi delle slide, già con P = 0.86 entrano quattro parole
  candidate su cinque.
- **Top-k.** Il modello sceglie solo tra le K parole più probabili (slide 21).
  Con K piccolo la scelta si restringe: con K = 1, sulla frase "The hotel room was
  very ...", il modello sceglierebbe sempre la parola più probabile (slide 23).
  A noi serviva il contrario, quindi avremmo scelto un valore alto, intorno a
  100. In AI Studio però il top-k non è impostabile: si potrebbe impostare solo
  usando Gemini da codice, tramite le API.

## La domanda al professore sul top-k
Abbiamo chiesto al professore come fare, visto che AI Studio permette di
cambiare temperatura e top-p ma non top-k. La sua risposta: va bene lo stesso;
si può cercare un modello che permetta di cambiare tutti i parametri e, se non
lo si trova, si può simulare la situazione, per esempio tramite il prompt,
spiegando e motivando la scelta nel progetto.

Il prompt che avevamo usato conteneva già istruzioni che svolgono una funzione
simile al top-k, perché chiedono al modello di non scegliere sempre le parole più
ovvie: "Be highly creative and unpredictable: avoid the most obvious wording and
clichés" e "Do not repeat the same key words across headlines". Le avevamo
scritte prima della risposta del professore, per ottenere titoli vari. Per
verificare se una simulazione esplicita del top-k cambia davvero qualcosa
abbiamo fatto la prova descritta più sotto.

## Categorie (colonna `tipo` in data/sintetici_grezzi.csv)
Per ogni categoria sono stati generati 55 titoli, 495 in totale.
Tutti i titoli sintetici hanno etichetta 1 (non adatto).

| tipo | Categoria |
|---|---|
| 1 | Incidenti durante concerti ed eventi |
| 2 | Problemi di biglietti (code online, bagarini, rimborsi, prezzi) |
| 3 | Critiche a biglietterie e promoter |
| 4 | Scandali, arresti e accuse |
| 5 | Morti e malattie gravi |
| 6 | Politica e temi divisivi |
| 7 | Dichiarazioni offensive, razziste o discriminatorie |
| 8 | Concerti di beneficenza e commemorazioni dopo tragedie |
| 9 | Eventi negativi solo impliciti |

## Prompt usato
(sostituendo [CATEGORIA] con la categoria della tabella)

> Generate 55 realistic news headlines in the style of the entertainment section of an American online newspaper (title case, like HuffPost). Every headline must be about: [CATEGORIA]. Rules: - Use only invented names for people, bands, venues, shows and companies. Do not use real celebrities. - Make the headlines as varied as possible: different vocabulary, sentence structures and tones (some direct, some ironic, some where the negative event is only implied). - Do not repeat the same key words across headlines. - Each headline must be between 6 and 16 words. - Be highly creative and unpredictable: avoid the most obvious wording and clichés, and make every headline feel like it comes from a different writer. - Output one headline per line, with no numbering and no quotation marks.

Poi, per avere il formato CSV:

> Now output the same headlines as CSV lines in the format "headline",N with N = [numero della categoria]. Put every headline between double quotes. Do not add a header line.

## Perché nomi inventati
Per non attribuire a persone reali fatti negativi mai accaduti (scandali, arresti, morti).

## Risultati del controllo (scripts/4_augmentation.py)
- Titoli generati: 495 (55 per categoria); scartati: 0
- Similarità media (TF-IDF + coseno) con il titolo vero più vicino: 0.14; massimo circa 0.37, molto sotto la soglia di 0.6
- Parole nuove rispetto al train reale: 74%
- Circa 24 titoli hanno similarità 0: nessuna parola significativa in comune con i titoli veri
- Titoli scelti per bilanciare il train: 444, quindi il train bilanciato ha 600 titoli adatti e 600 non adatti
- Il test set (190 titoli) contiene solo titoli veri
- Grafico: grafici/similarita_sintetici.png

## Revisione umana
I titoli generati sono stati riletti. Alcuni titoli della categoria 9 sono ambigui:
secondo le nostre regole di etichettatura potrebbero essere 0 (adatti), per esempio
"Fashion Icon Sells Majority Shares In Her Brand After Board Meeting". È un esempio
del perché i dati prodotti da un LLM vanno sempre controllati da una persona.

## Prova aggiuntiva: top-k simulato tramite prompt
**Obiettivo.** Capire se un'istruzione nel prompt può simulare un top-k alto e
rendere i titoli più vari.

**Come.** Con lo stesso strumento, lo stesso modello e gli stessi parametri
(Gemini Robotics-ER 2 Preview, temperatura 1.5, top-p 0.95, thinking level
High, strumenti disattivati) abbiamo generato due nuovi gruppi di 55 titoli per
la categoria 4 (scandali, arresti e accuse), ciascuno in una chat nuova:
- **controllo**: lo stesso prompt usato a dicembre;
- **simulato**: lo stesso prompt con in più questa istruzione in fondo:

> - Simulate top-k sampling with k = 100: for every word you write, consider the 100 most likely words that could fit in that position and pick one of them at random, not necessarily the most likely one.

Il gruppo di controllo serve per un confronto giusto: ogni generazione di un LLM
è in parte casuale, quindi confrontiamo il prompt con e senza l'istruzione,
generati nello stesso momento e con le stesse impostazioni. I titoli sono in
`data/topk_controllo.csv` e `data/topk_simulato.csv` e **non sono stati usati
per il training**.

**Risultati** (`scripts/8_prova_topk.py`, file `risultati/prova_topk.csv`):

| Misura | Originale (dicembre) | Controllo | Simulato (top-k 100) |
|---|---|---|---|
| Parole diverse / parole totali (più alto = più vario) | 0.603 | 0.791 | 0.672 |
| Similarità media tra i titoli del gruppo (più basso = più vario) | 0.019 | 0.006 | 0.015 |
| Similarità media con il titolo vero più vicino | 0.148 | 0.152 | 0.126 |
| % parole nuove (mai nei titoli veri) | 62.8 | 62.0 | 68.7 |

**Cosa ne ricaviamo.** Il risultato è misto. Rispetto al controllo, i titoli con
il top-k simulato sono **più lontani dai titoli veri** (più parole nuove, meno
somiglianza), ma **più ripetitivi tra loro** (meno parole diverse, più
somiglianza interna). L'istruzione quindi cambia il comportamento del modello,
ma non lo rende più vario in tutto: un prompt non può modificare il meccanismo
di campionamento del modello, al massimo lo approssima.

**Limiti.** È una sola generazione da 55 titoli per una sola categoria. Inoltre
il gruppo di controllo è molto più vario del gruppo originale di dicembre, pur
essendo generato con lo stesso modello e lo stesso prompt: questo mostra quanto
conta il caso da una generazione all'altra, quindi le differenze tra controllo e
simulato vanno lette con prudenza. Per un confronto più solido servirebbero più
generazioni, oppure un top-k impostato davvero tramite le API.

## Riferimenti
- Bruno, A. (2026) *Lecture 07: LLMs (Large Language Models) and RAG
  (Retrieval Augmented Generation)* [slide del corso]. Data Mining and Text
  Analytics, Università IULM.


