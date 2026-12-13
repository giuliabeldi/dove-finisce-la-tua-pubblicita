# Acknowledgments

Ringraziamo la piattaforma Kaggle e Rishabh Misra, autore del News Category
Dataset, che abbiamo usato come fonte dei dati. Ringraziamo il prof.
Alessandro Bruno per il materiale del corso di Data Mining and Text
Analytics, in particolare la soluzione di classificazione del testo
(Lecture_04b) da cui siamo partite per il modello, e per i suggerimenti
sulla baseline a regole e sulla data augmentation con LLM.

Il progetto usa le librerie open source pandas, scikit-learn, TensorFlow e
matplotlib. I titoli sintetici sono stati generati con Google AI Studio
(modello Gemini Robotics-ER 2 Preview).

## Contributi delle autrici
G.B. ha creato il repository e configurato l'ambiente di lavoro,
ha scritto le regole di etichettatura e le ha aggiornate durante il lavoro,
ha sviluppato la baseline a regole (3_baseline_regole.py), ha generato i
titoli sintetici e sviluppato lo script di data augmentation
(4_augmentation.py), documentando prompt e parametri in
prompt_dati_sintetici.md.
G.M. ha sviluppato lo script di preparazione dei dati (1_prepara_dati.py),
ha registrato le decisioni sui casi dubbi e ha sviluppato lo script di
addestramento della rete neurale e di scelta degli iperparametri
(5_addestra.py).
M.Z. ha sviluppato lo script di unione delle etichette e di divisione
in training e test (2_unisci_etichette.py), ha scritto nel README la
sezione sulla baseline a regole e ha sviluppato lo script di confronto
finale tra i modelli (6_confronto.py), con l'analisi degli errori.
Tutte e tre abbiamo etichettato i dati (300 titoli a testa più 50 in comune),
deciso insieme i casi dubbi e lavorato insieme alla documentazione.

