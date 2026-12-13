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
├── 4_augmentation.py          # controlla i titoli sintetici e bilancia il training
├── 5_addestra.py              # addestra la rete neurale e sceglie gli iperparametri
├── 6_confronto.py             # confronto finale tra baseline e reti neurali
├── regole_etichettatura.md    # le regole che abbiamo usato per etichettare
├── prompt_dati_sintetici.md   # strumento, parametri e prompt usati per i dati sintetici
├── environment.yml            # la "ricetta" dell'ambiente Conda
├── data/
│   ├── da_etichettare_*.csv   # titoli da etichettare (creati da 1_prepara_dati.py)
│   ├── etichettato_*.csv      # le etichette di ciascuna di noi
│   ├── decisioni_dubbi.csv    # le decisioni motivate sui casi dubbi
│   ├── dataset_finale.csv     # dataset pulito ed etichettato
│   ├── train.csv              # 80% dei dati, per l'addestramento
│   ├── test.csv               # 20% dei dati, per la valutazione (solo titoli veri)
│   ├── sintetici_grezzi.csv   # i 495 titoli generati con l'LLM
│   ├── sintetici_selezionati.csv  # i 444 titoli sintetici usati
│   └── train_bilanciato.csv   # training reale + titoli sintetici (600 / 600)
├── risultati/
│   ├── baseline_regole.csv    # predizioni della baseline sul test set
│   ├── iperparametri.csv      # tutte le prove di epoche e batch size
│   ├── modelli_migliori.csv   # la combinazione migliore per ciascun training
│   ├── confronto_modelli.csv  # metriche finali dei quattro modelli
│   └── errori_confronto.csv   # titoli non adatti trovati e mancati da baseline e rete
├── grafici/
│   ├── distribuzione_classi.png
│   ├── matrice_baseline_regole.png
│   ├── similarita_sintetici.png
│   ├── curve_overfitting.png
│   ├── matrici_confronto.png
│   └── confronto_modelli.png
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
python 3_baseline_regole.py
python 4_augmentation.py
python 5_addestra.py
python 6_confronto.py
```
I primi due script servono a ricreare i dati da zero; i file etichettati e
divisi sono comunque già nella cartella `data/`, quindi si può partire anche
direttamente da `3_baseline_regole.py`. `5_addestra.py` impiega qualche minuto,
perché addestra la rete 12 volte; `6_confronto.py` circa un minuto.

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
Il training era sbilanciato: 600 titoli adatti e solo 156 non adatti. Seguendo
il suggerimento del professore, abbiamo generato con un LLM nuovi titoli "non
adatti" invece di duplicare quelli che avevamo.

**Come li abbiamo generati.** Abbiamo usato Google AI Studio (piano gratuito)
con il modello Gemini Robotics-ER 2 Preview, scelto perché era uno dei pochi
modelli gratuiti che permetteva di modificare la temperatura. Abbiamo impostato
una **temperatura alta (1.5)** e **top-p 0.95** per ottenere titoli più vari e
meno prevedibili; top-k non era disponibile nell'interfaccia. La ricerca Google
era disattivata, così il modello inventava i titoli invece di copiarli da
notizie vere. Abbiamo chiesto 55 titoli per ciascuna delle 9 categorie di
rischio (495 in totale), usando solo **nomi inventati** per non attribuire a
persone reali fatti negativi mai accaduti. Prompt, parametri e categorie sono
in [`prompt_dati_sintetici.md`](prompt_dati_sintetici.md).

**Come li abbiamo controllati.** Lo script `4_augmentation.py` toglie i
duplicati e i titoli troppo corti, poi misura con **TF-IDF e similarità del
coseno** quanto ogni titolo sintetico assomiglia al titolo vero più vicino. La
similarità media è **0,14** e nessun titolo supera 0,4 (la soglia di scarto era
0,6): i sintetici non sono copie dei titoli di HuffPost. Il **74%** delle parole
dei sintetici non compare nei titoli veri, quindi portano molta varietà
lessicale. Abbiamo poi scelto 444 sintetici, distribuiti in modo uniforme tra
le categorie, per arrivare a un **training bilanciato di 1.200 titoli (600 e
600)**. Il test set non è stato toccato: contiene solo i 190 titoli veri.

**Revisione umana.** Rileggendo i titoli abbiamo trovato alcuni casi ambigui,
soprattutto nella categoria "eventi negativi solo impliciti": secondo le nostre
regole alcuni sarebbero adatti (per esempio un'artista che vende le quote del
suo marchio). È la conferma che i dati generati da un LLM vanno sempre
controllati da una persona.

### 7. Modello ed esperimenti
Il modello è quello visto a lezione (Lecture_04b): **TextVectorization**
trasforma il titolo in numeri, **Embedding** rappresenta ogni parola con un
vettore di 16 numeri, **GlobalAveragePooling1D** fa la media dei vettori del
titolo e un neurone con **sigmoide** restituisce la probabilità che il titolo
sia non adatto (soglia 0,5). Due livelli di **Dropout (0,2)** riducono
l'overfitting. Abbiamo adattato due parametri ai nostri dati: lunghezza massima
del titolo **30 parole** (a lezione 250, pensata per recensioni lunghe) e
vocabolario di **5.000 parole** (a lezione 10.000).

Lo script `5_addestra.py` addestra la rete su due versioni del training,
quella normale e quella bilanciata con i sintetici. Per ciascuna tiene da parte
il 20% come validazione, dopo aver mescolato i dati (nel training bilanciato i
sintetici erano tutti in fondo). Abbiamo provato **5, 10, 20 e 30 epoche** con
batch size 32 e **batch size 16 e 64** con 10 epoche. La combinazione migliore
è scelta sull'F1 della classe "non adatto" in **validazione**, non sul test,
per non influenzare la valutazione finale. Il seed è fissato a 42.

| Training | Combinazione migliore | Precision test | Recall test | F1 test |
|---|---|---|---|---|
| Normale (600 / 156) | qualsiasi: tutte uguali | 0 | 0 | 0 |
| Bilanciato (600 / 600) | 30 epoche, batch 32 | 0,41 | 0,36 | 0,38 |

**Training normale.** In tutte le prove la rete classifica ogni titolo come
adatto (accuracy 0,79, recall 0): siccome circa l'80% dei titoli è adatto, è la
scorciatoia più comoda. È la prova che lo sbilanciamento era un problema reale.

**Training bilanciato.** La rete inizia a riconoscere i titoli non adatti
(circa uno su tre). In validazione però l'F1 è 0,89, sul test solo 0,38: la
validazione contiene anche titoli sintetici, il test solo titoli veri. La rete
riconosce bene i titoli "in stile LLM" ma molto meno quelli veri: ha imparato in
parte lo stile dei sintetici invece del rischio.

**Overfitting.** Aumentando le epoche cresce la differenza tra accuracy di
training e di validazione (da -0,02 con 5 epoche a 0,08 con 30). Nelle curve
della loss (`grafici/curve_overfitting.png`) le due linee si allontanano piano
piano, ma la loss di validazione continua a scendere: l'overfitting c'è, ma è
lieve.

### 8. Confronto finale
Lo script `6_confronto.py` mette a confronto quattro modelli sullo **stesso test
set** (190 titoli veri, 39 non adatti). Le reti vengono riaddestrate con gli
iperparametri migliori della Fase 5, lo stesso seed e la stessa divisione dei
dati.

Oltre ai modelli già visti abbiamo aggiunto la rete con **class_weight**: stessa
rete e stesso training normale, ma sbagliare un titolo non adatto "costa" 3,85
volte di più, perché i non adatti sono 3,85 volte più rari (600 / 156). È un
modo diverso dai dati sintetici per affrontare lo sbilanciamento: invece di
aggiungere esempi, cambia il peso degli errori. Per un confronto alla pari usa
gli stessi iperparametri della rete bilanciata (30 epoche, batch 32).

| Modello | Precision | Recall | F1 | Non adatti trovati | Falsi allarmi |
|---|---|---|---|---|---|
| Baseline a regole | 0,92 | 0,62 | 0,74 | 24 su 39 | 2 |
| Rete, training normale | 0 | 0 | 0 | 0 su 39 | 0 |
| Rete, training normale + class_weight | 0,48 | 0,41 | 0,44 | 16 su 39 | 17 |
| Rete, training bilanciato (sintetici) | 0,41 | 0,36 | 0,38 | 14 su 39 | 20 |

Matrici di confusione e grafico a barre sono in `grafici/matrici_confronto.png`
e `grafici/confronto_modelli.png`. I risultati sono riproducibili: eseguendo lo
script su due computer diversi abbiamo ottenuto esattamente gli stessi numeri.

**Cosa abbiamo imparato.**
- La **baseline a regole** resta il modello migliore su tutte le metriche e fa
  solo 2 falsi allarmi.
- Lo **sbilanciamento** blocca la rete: senza correzioni dice sempre "adatto".
  Entrambe le correzioni la sbloccano.
- Il **class_weight** funziona un po' meglio dei **dati sintetici** (F1 0,44
  contro 0,38), senza bisogno di generare dati. Una possibile spiegazione è
  che i sintetici hanno uno stile diverso dai titoli veri, mentre il
  class_weight lavora solo su titoli veri.

**Analisi degli errori** (baseline contro rete bilanciata, file
`risultati/errori_confronto.csv`):
- **11 titoli** li trova solo la baseline: contengono parole chiave precise
  (*Trump*, *Obama*, *drugs*, *shooting*, *charges*) che la rete, con pochi
  esempi, non ha imparato a pesare abbastanza.
- **1 titolo** lo trova solo la rete ("Hulk Hogan Goes On Tweeting Spree
  Thanking Fans After WWE Cuts Ties"): non ha parole chiave, ma la rete
  riconosce il contesto negativo.
- **14 titoli** non li trova nessuno dei due: sono rischi impliciti, che si
  capiscono solo conoscendo il contesto (per esempio "We All Live In Flint
  Now", la crisi dell'acqua di Flint, o "The Last Jedi" rimontato senza
  donne, una polemica di genere). Per riconoscerli servirebbe conoscenza del
  mondo che né le parole chiave né la nostra piccola rete hanno.

## Risultati
Il nostro miglior classificatore è la **baseline a regole**: precision 0,92,
recall 0,62, F1 0,74 sulla classe "non adatto". La rete neurale vista a
lezione, con i nostri dati, non riesce a superarla. Le ragioni principali sono
tre: abbiamo pochi dati (756 titoli veri, contro le 25.000 recensioni
dell'esempio visto a lezione), i titoli sono molto corti e quindi contengono
poca informazione, e le regole contengono conoscenza del dominio che la rete
dovrebbe ricavare da sola dai dati.

La data augmentation con un LLM ha **aiutato** la rete (da F1 0 a 0,38), ma
meno del previsto: la rete ha imparato in parte lo stile dei titoli sintetici.
Il class_weight ha dato un risultato leggermente migliore senza dati
sintetici. Per un uso reale, la strada più promettente sarebbe **combinare**
i due approcci: usare le regole come primo filtro e un modello per segnalare i
rischi impliciti che le parole chiave non vedono, con più dati veri
etichettati.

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
- I titoli sintetici hanno uno stile diverso da quelli veri (nomi inventati,
  espressioni ricorrenti): la rete rischia di imparare lo stile dell'LLM invece
  del rischio. Per questo il test set contiene solo titoli veri.
- Il modello usato per generare i sintetici è pensato per la robotica e non
  per la scrittura: l'abbiamo scelto perché era gratuito e permetteva di
  cambiare la temperatura. Un modello diverso potrebbe dare titoli diversi.
- Con pochi dati i risultati della rete dipendono molto dalla divisione tra
  training e validazione: con un seed diverso i numeri potrebbero cambiare.

## Uso dell'intelligenza artificiale
Come richiesto dall'AI Act, dichiariamo come abbiamo usato l'AI:
- il codice è stato scritto con il supporto di strumenti di AI generativa
  (vibe coding) e poi studiato, commentato e verificato da noi;
- una parte dei titoli non comuni è stata pre-etichettata con un LLM e poi
  riletta e corretta a mano; i 50 titoli comuni li abbiamo etichettati senza
  alcun aiuto dell'AI;
- i 495 titoli sintetici della data augmentation sono stati generati con
  Google AI Studio (modello Gemini Robotics-ER 2 Preview, temperatura 1.5,
  top-p 0.95) e sono dichiarati come tali: nel training bilanciato ogni titolo
  ha la colonna `sintetico` (1 = generato dall'LLM, 0 = vero). Prompt e
  parametri sono in [`prompt_dati_sintetici.md`](prompt_dati_sintetici.md).
  Tutti i nomi sono inventati e i titoli sono stati riletti da noi.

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

