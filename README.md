# Dove finisce la tua pubblicità?
### Text mining per la brand safety nella biglietteria di eventi

Progetto per il corso di Data Mining and Text Analytics, Magistrale in
Artificial Intelligence for Business and Society, Università IULM,
anno accademico 2026-2027.

## Da dove nasce l'idea
L'idea ci è venuta durante il corso di Digital Advertising, parlando di quanto
poco le aziende sappiano di dove finiscono i loro annunci: vedono quante persone
li hanno visti e quante hanno cliccato, ma non accanto a quale contenuto sono
comparsi. Ci siamo chieste cosa succederebbe a un'azienda che vende biglietti
per concerti se il suo annuncio "compra ora i biglietti" comparisse accanto a una
notizia su un incidente durante un concerto, su uno scandalo o su una tragedia.

Nel settore questo tema si chiama **brand safety**. Abbiamo provato a costruire
un classificatore che legge il titolo di una notizia e dice se è un contesto
**adatto (0)** o **non adatto (1)** per la pubblicità di una biglietteria di
eventi live. È un caso di studio ipotetico: non abbiamo alcun legame con
aziende reali.

## I dati
Usiamo il **News Category Dataset** di HuffPost, disponibile su Kaggle:
https://www.kaggle.com/datasets/rmisra/news-category-dataset

Contiene circa 210.000 titoli di notizie già divisi per categoria; noi teniamo
solo la categoria **ENTERTAINMENT**. Il file originale
(`News_Category_Dataset_v3.json`) è troppo pesante per GitHub, quindi non è nel
repository: per far girare il progetto va scaricato da Kaggle e copiato nella
cartella principale.
