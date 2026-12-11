# Dati sintetici: come sono stati generati

## Strumento e parametri
- Strumento: Google AI Studio (browser, piano gratuito)
- Modello: Gemini Robotics-ER 2 Preview (gemini-robotics-er-2-preview)
- Temperature: 1.5
- Top P: 0.95
- Top K: non disponibile nell'interfaccia
- Thinking level: High
- Strumenti disattivati: Grounding with Google Search, URL context, Code execution,
  Function calling, Structured outputs
- Motivo della scelta del modello: tra i modelli gratuiti disponibili in AI Studio
  era uno dei pochi che permetteva di modificare la temperatura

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

## Risultati del controllo (4_augmentation.py)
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