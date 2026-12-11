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

## Struttura del repository
```
├── 1_prepara_dati.py          # filtra il dataset ed estrae i titoli da etichettare
├── 2_unisci_etichette.py      # unisce le etichette, pulisce i dati, divide training e test
├── 3_baseline_regole.py       # le regole di etichettatura tradotte in codice
├── regole_etichettatura.md    # le regole che abbiamo usato per etichettare
├── environment.yml            # la "ricetta" dell'ambiente Conda
├── data/
│   ├── da_etichettare_*.csv   # titoli da etichettare (creati da 1_prepara_dati.py)
│   ├── etichettato_*.csv      # le etichette di ciascuna di noi
│   ├── decisioni_dubbi.csv    # le decisioni motivate sui casi dubbi
│   ├── dataset_finale.csv     # dataset pulito ed etichettato
│   ├── train.csv              # 80% dei dati, per l'addestramento
│   └── test.csv               # 20% dei dati, per la valutazione
├── LICENSE
├── ACKNOWLEDGMENTS.md
└── README.md
```

## Installazione
Servono [Anaconda](https://www.anaconda.com/) e Git.

1. Clonare il repository:
   ```bash
   git clone https://github.com/giuliabeldi/dove-finisce-la-tua-pubblicita.git
   cd dove-finisce-la-tua-pubblicita
   ```
2. Creare e attivare l'ambiente virtuale (Python 3.11 con pandas, scikit-learn,
   tensorflow e matplotlib):
   ```bash
   conda env create -f environment.yml
   conda activate ad_safe_lab
   ```
3. Scaricare il dataset da Kaggle e copiare `News_Category_Dataset_v3.json`
   nella cartella principale del progetto.

Abbiamo usato un ambiente Conda isolato perché così le librerie del progetto non
entrano in conflitto con quelle di altri progetti, e chiunque può ricreare lo
stesso identico ambiente con un solo comando.

## Utilizzo
Dalla cartella principale del progetto, eseguire gli script in ordine:
```bash
python 1_prepara_dati.py
python 2_unisci_etichette.py
```
*(Gli script delle fasi successive verranno aggiunti qui.)*

## Come abbiamo lavorato

### 1. Preparazione dei dati
Lo script `1_prepara_dati.py` parte dalle 209.527 notizie del dataset, tiene solo
la categoria ENTERTAINMENT (17.362 notizie) e toglie i titoli vuoti e quelli
duplicati (ne restano 17.321). Da questi estrae a caso 950 titoli. Abbiamo fissato
`random_state=42` perché l'estrazione sia riproducibile: chiunque esegua lo script
ottiene esattamente gli stessi titoli.

I 950 titoli sono divisi in tre file, uno per ciascuna di noi: 50 titoli in comune
e 300 diversi a testa.

### 2. Etichettatura
Abbiamo etichettato i titoli a mano seguendo le regole scritte in
[`regole_etichettatura.md`](regole_etichettatura.md). La domanda che ci siamo
fatte per ogni titolo è stata: *"il marketing manager sarebbe in imbarazzo se il
nostro annuncio comparisse accanto a questa notizia?"*. Sono non adatti, per
esempio, incidenti durante eventi, bagarinaggio, scandali, lutti e temi politici
o divisivi.

I **50 titoli comuni** li abbiamo etichettati tutte e tre in modo indipendente,
senza confrontarci, per capire quanto l'etichetta sia soggettiva. Eravamo
d'accordo su **43 titoli su 50 (86%)**. Per l'etichetta finale abbiamo usato la
maggioranza.

I titoli su cui eravamo indecise li abbiamo segnati con un "?" e poi li abbiamo
discussi insieme: le 20 decisioni, con la motivazione, sono in
[`data/decisioni_dubbi.csv`](data/decisioni_dubbi.csv). Discutendo questi casi
abbiamo aggiunto nuove regole fisse, per esempio sulle tragedie citate in modo
indiretto, sul linguaggio offensivo e sui personaggi di fantasia.

### 3. Pulizia e controlli
Lo script `2_unisci_etichette.py` unisce le etichette e fa due controlli.
Il primo toglie i titoli con meno di 3 parole, che non contengono informazione
utile (4 titoli, per esempio "MOSS--Ep.11"): abbiamo preferito una regola nel
codice invece di cancellarli a mano, così la pulizia è riproducibile. Il secondo
segnala i titoli che contengono parole "a rischio" (come *dead* o *Trump*) ma
sono etichettati 0, così da poterli ricontrollare. I 5 casi segnalati erano
tutti falsi allarmi, per esempio "The Walking Dead" è una serie TV.

### 4. Dataset finale
Il dataset finale ha **946 titoli**, di cui **195 non adatti (21%)**: è quindi
sbilanciato, e questo è il punto di partenza per l'esperimento di data
augmentation. I dati sono divisi in **756 titoli di training** e **190 di test**,
mantenendo la stessa percentuale di non adatti in entrambi i gruppi.

### 5. Baseline a regole
Il professore ci ha fatto notare che le nostre regole esistevano solo come documento.
Le abbiamo quindi tradotte in codice nello script `3_baseline_regole.py`: per ogni
regola c'è una lista di parole chiave, e un titolo viene classificato come non
adatto se contiene almeno una di queste parole (if/else). Questo è il nostro punto
di partenza, da confrontare poi con il modello di machine learning.

Sul test set la baseline ha una precision di 0,92 sulla classe "non adatto":
quando segnala un titolo, quasi sempre ha ragione. Però ha una recall di 0,62:
trova solo 24 dei 39 titoli non adatti. Per la brand safety la recall è la metrica
più importante, perché un titolo pericoloso che sfugge costa molto più di un falso
allarme. L'accuracy (0,91) da sola inganna: un classificatore che dicesse sempre
"adatto" arriverebbe già al 79%.

Gli errori mostrano i limiti delle parole chiave: non riconoscono i rischi impliciti
(politica senza nomi di politici, malattie, guai legali) e confondono parole con
significati diversi, come "Cosby Show" o "Suicide Squad". Non abbiamo modificato le
parole chiave dopo aver visto gli errori sul test, per non falsare il confronto.

**Perché due classi e non una per tipo di rischio.** Abbiamo contato i titoli non
adatti per tipo di rischio:

| Tipo di rischio | Titoli |
|---|---|
| nessuna parola chiave (rischio implicito) | 70 |
| temi divisivi | 57 |
| lutti e tragedie | 32 |
| scandali e accuse | 22 |
| incidenti a eventi | 5 |
| problemi di biglietti | 5 |
| tragedie indirette | 3 |
| linguaggio offensivo | 1 |

Alcune categorie hanno pochissimi esempi (una ne ha uno solo), quindi un modello non
potrebbe impararle. Per questo abbiamo scelto una classificazione binaria (adatto e
non adatto), che garantisce abbastanza esempi per classe. Inoltre più di un terzo
dei titoli non adatti (70 su 195) non contiene parole chiave: è un rischio che si
capisce solo dal contesto.

### 6. Data augmentation
*(in corso)*

### 7. Modello ed esperimenti
*(in corso)*

## Risultati
*(in corso)*

## Limiti
- Le nostre regole misurano la **brand safety**, cioè i contenuti dannosi per
  qualsiasi brand, e non la **brand suitability**, cioè quanto un contenuto è
  adatto a un pubblico specifico. Per esempio, per alcuni fandom K-pop anche il
  fidanzamento di un artista può essere un rischio: noi non lo consideriamo.
- L'accordo dell'86% mostra che una parte delle etichette è interpretativa.
- In alcuni casi (come le tragedie citate indirettamente) abbiamo usato la nostra
  conoscenza del mondo, ma il modello vede solo il testo del titolo.
- Il dataset è in inglese, viene da una testata americana e le notizie sono
  soprattutto tra il 2012 e il 2018.
- Lavoriamo solo sui titoli, non sul testo completo degli articoli.
- La regola "meno di 3 parole" è un'approssimazione: titoli lunghi ma vaghi
  restano nel dataset.

## Uso dell'intelligenza artificiale
Come richiesto dall'AI Act, dichiariamo come abbiamo usato l'AI:
- il codice è stato scritto con il supporto di strumenti di AI generativa
  (vibe coding) e poi studiato, commentato e verificato da noi;
- una parte dei titoli non comuni è stata pre-etichettata con un LLM e poi
  riletta e corretta a mano; i 50 titoli comuni li abbiamo etichettati senza
  alcun aiuto dell'AI;
- *(da completare con l'uso dell'AI per i dati sintetici)*.

## Licenza
Il progetto è rilasciato con licenza **MIT** (vedi [`LICENSE`](LICENSE)).
L'abbiamo scelta perché è semplice e permissiva: chiunque può riusare e
modificare il codice, a patto di citarci. Ci sembrava adatta a un progetto
universitario pensato per essere riprodotto da altri.

## Ringraziamenti
Fonti e contributi di ciascuna di noi sono descritti in
[`ACKNOWLEDGMENTS.md`](ACKNOWLEDGMENTS.md).

## Bibliografia
- Misra, R. (2022) *News Category Dataset*. arXiv:2209.11429.
- Wei, J. e Zou, K. (2019) 'EDA: Easy Data Augmentation Techniques for
  Boosting Performance on Text Classification Tasks', *Proceedings of
  EMNLP-IJCNLP 2019*.
