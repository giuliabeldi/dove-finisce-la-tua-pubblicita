# Acknowledgments

## Fonti e ringraziamenti
Ringraziamo la piattaforma Kaggle e Rishabh Misra, autore del News Category
Dataset, che abbiamo usato come fonte dei dati. Ringraziamo il prof.
Alessandro Bruno per il materiale del corso di Data Mining and Text
Analytics, in particolare la soluzione di classificazione del testo
(Lecture_04b) da cui siamo partite per il modello e le slide su LLM e
parametri di generazione (Lecture 07), e per i suggerimenti sulla baseline a
regole, sulla data augmentation con LLM, sulla simulazione del top-k tramite
prompt e sulla demo di inferenza.

Il progetto usa le librerie open source pandas, scikit-learn, TensorFlow e
matplotlib.

## Strumenti di intelligenza artificiale usati
- **Claude (Anthropic)**: assistente di AI generativa usato come supporto per
  scrivere il codice, organizzare le fasi del lavoro, spiegare i concetti e
  rivedere la documentazione.
- **Google AI Studio, modello Gemini Robotics-ER 2 Preview**: generazione dei
  titoli sintetici per la data augmentation e per la prova sul top-k.
- **Un LLM per la pre-etichettatura** di una parte dei titoli non comuni.

L'AI non ha mai sostituito le nostre decisioni: le regole di etichettatura, le
etichette finali, la scelta dei parametri e l'interpretazione dei risultati
sono nostre. Tutto il codice è stato eseguito, controllato e studiato da noi,
e ogni numero riportato nel README viene dall'output dei nostri script.
La classificazione (test e demo) è fatta solo dai nostri modelli, senza API
esterne.

## Il lavoro fase per fase

| Fase | Cosa abbiamo fatto | Chi | Ruolo dell'AI |
|---|---|---|---|
| 0. Impostazione | Idea, repository GitHub, ambiente Conda, licenza | G.B. (repository e ambiente), tutte (idea) | Claude: guida passo passo per Git, Conda e VS Code |
| 1. Regole | Regole di etichettatura (`regole_etichettatura.md`), aggiornate durante il lavoro | G.B., discusse da tutte | Claude: aiuto nella stesura; i criteri sono stati decisi da noi |
| 2. Dati | Filtro della categoria ENTERTAINMENT ed estrazione dei 950 titoli (`1_prepara_dati.py`) | G.M. | Claude: supporto nella scrittura del codice |
| 3. Etichettatura | 300 titoli a testa più 50 in comune; decisioni sui casi dubbi (`data/decisioni_dubbi.csv`) | tutte; G.M. ha registrato le decisioni | Un LLM ha pre-etichettato una parte dei titoli non comuni, poi corretti a mano; i 50 comuni senza AI |
| 4. Unione e pulizia | Unione delle etichette, controlli, divisione training/test (`2_unisci_etichette.py`) | M.Z. | Claude: supporto nella scrittura del codice |
| 5. Baseline a regole | Regole tradotte in codice (`3_baseline_regole.py`, poi `regole_baseline.py`) | G.B. | Claude: supporto nel codice; le parole chiave vengono dalle nostre regole |
| 6. Data augmentation | Generazione dei 495 titoli sintetici e controllo (`4_augmentation.py`, `prompt_dati_sintetici.md`) | G.B. | Gemini: generazione dei titoli; Claude: supporto nel codice e nel prompt |
| 7. Rete neurale | Addestramento e scelta degli iperparametri (`5_addestra.py`) | G.M. | Claude: adattamento del modello della Lecture_04b ai nostri dati |
| 8. Confronto finale | Confronto tra baseline e reti, analisi degli errori (`6_confronto.py`) | M.Z. | Claude: supporto nel codice |
| 9. Salvataggio delle reti | Reti finali salvate per l'inferenza (`7_salva_modello.py`) | G.M. | Claude: supporto nel codice |
| 10. Demo | Demo interattiva di inferenza (`demo.py`) | M.Z. | Claude: supporto nel codice |
| 11. Prova sul top-k | Generazione dei gruppi controllo e simulato e confronto (`8_prova_topk.py`) | M.Z. | Gemini: generazione dei titoli; Claude: supporto nel codice |
| 12. Riordino | Script spostati nella cartella `scripts/` | G.M. | Claude: indicazioni sui comandi Git |
| 13. Documentazione | README (G.B.), ACKNOWLEDGMENTS (G.M.), `prompt_dati_sintetici.md` (M.Z.) | tutte | Claude: supporto nella stesura e nella revisione |

## Contributi delle autrici
**G.B. (Giulia Beldì)** ha creato il repository e configurato l'ambiente di
lavoro, ha scritto le regole di etichettatura e le ha aggiornate durante il
lavoro, ha sviluppato la baseline a regole (`3_baseline_regole.py`) e ha
spostato le regole in `regole_baseline.py` per poterle usare nella demo, ha
generato i titoli sintetici e sviluppato lo script di data augmentation
(`4_augmentation.py`), documentando prompt e parametri in
`prompt_dati_sintetici.md`, e ha curato la versione finale del README.

**G.M. (Giulia Mazzone)** ha sviluppato lo script di preparazione dei dati
(`1_prepara_dati.py`), ha registrato le decisioni sui casi dubbi, ha sviluppato
lo script di addestramento della rete neurale e di scelta degli iperparametri
(`5_addestra.py`) e lo script che salva le reti finali per la demo
(`7_salva_modello.py`), ha riordinato il repository spostando gli script nella
cartella `scripts/` e ha scritto questo file.

**M.Z. (Martina Zadro)** ha sviluppato lo script di unione delle etichette e di
divisione in training e test (`2_unisci_etichette.py`), ha scritto nel README la
sezione sulla baseline a regole, ha sviluppato lo script di confronto finale tra
i modelli (`6_confronto.py`) con l'analisi degli errori, la demo interattiva
(`demo.py`) e la prova sul top-k simulato (`8_prova_topk.py`), e ha aggiornato
`prompt_dati_sintetici.md`.

Tutte e tre abbiamo etichettato i dati (300 titoli a testa più 50 in comune),
deciso insieme i casi dubbi e lavorato insieme alla documentazione.

**Nota sui commit.** I commit firmati "Giulia Mazzone" senza collegamento al
profilo sono di Giulia Mazzone: per un errore di battitura nell'email di Git non
risultano associati al suo account GitHub. I passaggi che ha svolto restano
comunque visibili nella cronologia dei commit, su GitHub e in Visual Studio
Code, con il suo nome e la data di ciascuna modifica.

