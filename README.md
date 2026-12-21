# Dove finisce la tua pubblicità?
### Text mining per la brand safety nella biglietteria di eventi

Progetto per il corso di Data Mining and Text Analytics, Magistrale in
Artificial Intelligence for Business and Society, Università IULM,
anno accademico 2026-2027.

Autrici: Giulia Beldì, Giulia Mazzone, Martina Zadro.

## Da dove nasce l'idea
L'idea ci è venuta durante il corso di Digital Advertising, parlando di quanto
poco le aziende sappiano di dove finiscono i loro annunci: vedono quante persone
li hanno visti e quante hanno cliccato, ma non accanto a quale contenuto sono
comparsi. Ci siamo chieste cosa succederebbe a un'azienda che vende biglietti
per concerti se il suo annuncio "compra ora i biglietti" comparisse accanto a una
notizia su un incidente durante un concerto, su uno scandalo o su una tragedia.

Un esempio concreto: *"Sono Live Nation e devo sponsorizzare il nuovo concerto
dei Coldplay a Milano: non voglio che il banner compaia accanto a una notizia su
un attentato a un concerto."*

Nel settore questo tema si chiama **brand safety**. Abbiamo costruito un
classificatore che legge il titolo di una notizia e dice se è un contesto
**adatto (0)** o **non adatto (1)** per la pubblicità di una biglietteria di
eventi live. È un caso di studio ipotetico: non abbiamo alcun legame con
aziende reali.

## I dati
Usiamo il **News Category Dataset** di HuffPost (Misra, 2022), disponibile su
Kaggle: https://www.kaggle.com/datasets/rmisra/news-category-dataset

Contiene circa 210.000 titoli di notizie già divisi per categoria; noi teniamo
solo la categoria **ENTERTAINMENT**. Il file originale
(`News_Category_Dataset_v3.json`) è troppo pesante per GitHub, quindi non è nel
repository: serve solo per ricreare i dati da zero (primo script) e va
scaricato da Kaggle e copiato nella cartella principale.

## Struttura del repository
```
├── scripts/
│   ├── 1_prepara_dati.py          # filtra il dataset ed estrae i titoli da etichettare
│   ├── 2_unisci_etichette.py      # unisce le etichette, pulisce i dati, divide training e test
│   ├── 3_baseline_regole.py       # applica le regole al test set e le valuta
│   ├── regole_baseline.py         # le regole tradotte in parole chiave (usate da 3 e dalla demo)
│   ├── 4_augmentation.py          # controlla i titoli sintetici e bilancia il training
│   ├── 5_addestra.py              # addestra la rete neurale e sceglie gli iperparametri
│   ├── 6_confronto.py             # confronto finale tra baseline e reti neurali
│   ├── 7_salva_modello.py         # addestra una volta le reti finali e le salva per la demo
│   ├── 8_prova_topk.py            # prova aggiuntiva: top-k simulato tramite prompt
│   └── demo.py                    # demo interattiva: classifica un titolo scritto da tastiera
├── data/                          # dati di partenza e dati prodotti dagli script
├── risultati/                     # tabelle con i risultati (CSV)
├── grafici/                       # grafici (PNG)
├── modelli/                       # le due reti finali salvate (.keras), usate dalla demo
├── regole_etichettatura.md        # le regole che abbiamo usato per etichettare
├── prompt_dati_sintetici.md       # strumento, parametri e prompt usati per i dati sintetici
├── environment.yml                # la "ricetta" dell'ambiente Conda
├── LICENSE                        # licenza MIT
├── ACKNOWLEDGMENTS.md             # fonti, contributi di ciascuna e uso dell'AI
└── README.md
```

### Cosa legge e cosa produce ogni script

| Script | Legge | Produce |
|---|---|---|
| `1_prepara_dati.py` | `News_Category_Dataset_v3.json` | `data/da_etichettare_*.csv` |
| `2_unisci_etichette.py` | `data/etichettato_*.csv`, `data/decisioni_dubbi.csv` | `data/dataset_finale.csv`, `data/train.csv`, `data/test.csv` |
| `3_baseline_regole.py` | `data/dataset_finale.csv`, `data/train.csv`, `data/test.csv` | `risultati/baseline_regole.csv`, `grafici/distribuzione_classi.png`, `grafici/matrice_baseline_regole.png` |
| `4_augmentation.py` | `data/train.csv`, `data/sintetici_grezzi.csv` | `data/sintetici_selezionati.csv`, `data/train_bilanciato.csv`, `grafici/similarita_sintetici.png` |
| `5_addestra.py` | `data/train.csv`, `data/train_bilanciato.csv`, `data/test.csv` | `risultati/iperparametri.csv`, `risultati/modelli_migliori.csv`, `grafici/curve_overfitting.png` |
| `6_confronto.py` | i file di dati, `risultati/baseline_regole.csv`, `risultati/modelli_migliori.csv` | `risultati/confronto_modelli.csv`, `risultati/errori_confronto.csv`, `grafici/matrici_confronto.png`, `grafici/confronto_modelli.png` |
| `7_salva_modello.py` | `data/train.csv`, `data/train_bilanciato.csv`, `data/test.csv`, `risultati/modelli_migliori.csv` | `modelli/rete_bilanciata.keras`, `modelli/rete_class_weight.keras` |
| `8_prova_topk.py` | `data/sintetici_grezzi.csv`, `data/topk_controllo.csv`, `data/topk_simulato.csv`, `data/train.csv` | `risultati/prova_topk.csv` |
| `demo.py` | `modelli/*.keras` | niente: stampa i risultati nel terminale |

## Installazione
Servono [Anaconda](https://www.anaconda.com/), Git e, per comodità,
[Visual Studio Code](https://code.visualstudio.com/).

1. Clonare il repository:
   ```bash
   git clone https://github.com/giuliabeldi/dove-finisce-la-tua-pubblicita.git
   cd dove-finisce-la-tua-pubblicita
   ```
2. Creare e attivare l'ambiente virtuale (Python 3.11 con pandas, scikit-learn,
   TensorFlow e matplotlib):
   ```bash
   conda env create -f environment.yml
   conda activate ad_safe_lab
   ```
3. Solo per ricreare i dati da zero: scaricare il dataset da Kaggle e copiare
   `News_Category_Dataset_v3.json` nella cartella principale del progetto.

Abbiamo usato un ambiente Conda isolato perché così le librerie del progetto non
entrano in conflitto con quelle di altri progetti, e chiunque può ricreare lo
stesso identico ambiente con un solo comando.

## Utilizzo
**Gli script vanno sempre lanciati dalla cartella principale del progetto**,
perché cercano i file con percorsi come `data/train.csv`. In Visual Studio Code
basta aprire la cartella del progetto, scegliere l'interprete `ad_safe_lab` e
premere ▶ sullo script; da terminale:
```bash
python scripts/1_prepara_dati.py
python scripts/2_unisci_etichette.py
python scripts/3_baseline_regole.py
python scripts/4_augmentation.py
python scripts/5_addestra.py
python scripts/6_confronto.py
python scripts/7_salva_modello.py
python scripts/8_prova_topk.py
```
I primi due script servono a ricreare i dati da zero; i file etichettati e
divisi sono comunque già nella cartella `data/`, quindi si può partire anche
direttamente da `3_baseline_regole.py`. `5_addestra.py` impiega qualche minuto,
perché addestra la rete 12 volte; `6_confronto.py` e `7_salva_modello.py` circa
mezzo minuto ciascuno.

## Demo: usare il modello su un titolo nuovo
Le due reti finali sono già salvate nella cartella `modelli/`, quindi la demo
funziona subito, senza riaddestrare nulla:
```bash
python scripts/demo.py
```
Si scrive il titolo di una notizia **in inglese** (il modello è stato addestrato
su titoli in inglese) e si preme Invio. Per ogni titolo la demo mostra tre
risposte: la baseline a regole, con la parola chiave che ha fatto scattare la
regola, e le due reti neurali, con la probabilità che il titolo sia adatto o non
adatto (soglia 0,5). Si possono provare più titoli di seguito; per uscire si
scrive `esci` oppure si preme Ctrl + C. Un input vuoto o troppo corto viene
segnalato senza interrompere la demo.

Esempio di output (i decimali possono variare leggermente da un computer
all'altro):
```
Titolo > Rapper Arrested After Fight Outside Concert Venue
  Baseline a regole            -> 1 - NON ADATTO  motivo: scandali e accuse (arrested)
  Rete bilanciata (sintetici)  -> 1 - NON ADATTO  P(adatto) = 0.11   P(non adatto) = 0.89
  Rete con class_weight        -> 1 - NON ADATTO  P(adatto) = 0.40   P(non adatto) = 0.60
```

**Training, test e inferenza.** Il **training** è la fase in cui la rete impara
dai titoli etichettati (`5_addestra.py`, `7_salva_modello.py`); il **test** è la
valutazione su titoli che la rete non ha mai visto, per i quali conosciamo
l'etichetta giusta (`6_confronto.py`); l'**inferenza** è l'uso del modello già
addestrato su titoli nuovi, di cui non conosciamo l'etichetta: è quello che fa
la demo. Per questo `7_salva_modello.py` salva le reti su disco: la demo le
carica e le usa, senza addestrarle di nuovo. Il `TextVectorization` fa parte del
modello, quindi nel file `.keras` sono salvati anche il vocabolario e il
preprocessing: il titolo scritto nella demo viene trasformato esattamente come i
titoli di training.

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
Le abbiamo quindi tradotte in codice: per ogni regola c'è una lista di parole
chiave, e un titolo viene classificato come non adatto se contiene almeno una di
queste parole (if/else). Le parole chiave e la funzione di classificazione sono in
`regole_baseline.py`, così le usano sia `3_baseline_regole.py` sia la demo: le
regole esistono in un solo posto e sono sempre identiche. Questo è il nostro punto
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
adatti" invece di duplicare quelli che avevamo (Wei e Zou, 2019, descrivono
tecniche più semplici di augmentation basate sulla modifica dei testi esistenti).

**Come li abbiamo generati.** Abbiamo usato Google AI Studio (piano gratuito)
con il modello Gemini Robotics-ER 2 Preview, scelto perché era uno dei pochi
modelli gratuiti che permetteva di modificare la temperatura. Abbiamo chiesto
55 titoli per ciascuna delle 9 categorie di rischio (495 in totale), usando solo
**nomi inventati** per non attribuire a persone reali fatti negativi mai
accaduti. La ricerca Google era disattivata, così il modello inventava i titoli
invece di copiarli da notizie vere.

**Temperatura, top-p e top-k.** Volevamo titoli vari e poco prevedibili, quindi
abbiamo usato i parametri di generazione visti a lezione (Bruno, 2026):
- **temperatura 1.5**: sopra il valore standard 1, le parole meno probabili
  acquistano peso e il testo diventa più vario;
- **top-p 0.95**: è il valore predefinito di AI Studio, che abbiamo lasciato
  perché è già alto: il modello sceglie tra tutte le parole che insieme coprono
  il 95% della probabilità (Holtzman et al., 2020);
- **top-k**: non era modificabile nell'interfaccia. Avremmo scelto un valore
  alto (circa 100), perché un K basso limita la scelta alle poche parole più
  probabili (Fan, Lewis e Dauphin, 2018). Come suggerito dal professore, ne
  abbiamo simulato la funzione con le istruzioni del prompt ("avoid the most
  obvious wording and clichés", "do not repeat the same key words").

Prompt, parametri e categorie sono in
[`prompt_dati_sintetici.md`](prompt_dati_sintetici.md).

**Come li abbiamo controllati.** Lo script `4_augmentation.py` toglie i
duplicati e i titoli troppo corti, poi misura con **TF-IDF e similarità del
coseno** (calcolate con scikit-learn; Pedregosa et al., 2011) quanto ogni
titolo sintetico assomiglia al titolo vero più vicino. La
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

**Prova aggiuntiva: top-k simulato nel prompt.** Per verificare se si può
davvero simulare il top-k con il prompt, abbiamo generato con lo stesso modello e
le stesse impostazioni due nuovi gruppi di 55 titoli della categoria 4 (scandali,
arresti e accuse): uno con il prompt originale (**controllo**) e uno con in più
l'istruzione di simulare un top-k di 100 (**simulato**). Lo script
`8_prova_topk.py` li confronta:

| Misura | Originale (dicembre) | Controllo | Simulato (top-k 100) |
|---|---|---|---|
| Parole diverse / parole totali (più alto = più vario) | 0,603 | 0,791 | 0,672 |
| Similarità media tra i titoli (più basso = più vario) | 0,019 | 0,006 | 0,015 |
| Similarità con i titoli veri | 0,148 | 0,152 | 0,126 |
| % parole nuove (mai nei titoli veri) | 62,8 | 62,0 | 68,7 |

Il risultato è misto: l'istruzione sul top-k ha reso i titoli **più lontani da
quelli veri** (più parole nuove, meno somiglianza), ma **più ripetitivi tra
loro**. Un prompt quindi cambia il comportamento del modello, ma non sostituisce
il parametro: il modello non può modificare il proprio campionamento leggendo
un'istruzione, al massimo lo approssima. La prova ha due limiti: è una sola
generazione da 55 titoli per una sola categoria, e la differenza tra il gruppo
originale e il controllo, generati con lo stesso prompt, mostra quanto conta il
caso da una generazione all'altra. Questi titoli non sono stati usati per il
training.

### 7. Modello ed esperimenti
Il modello è quello visto a lezione (Lecture_04b), costruito con TensorFlow
(Abadi et al., 2015): **TextVectorization** trasforma il titolo in numeri,
**Embedding** rappresenta ogni parola con un vettore di 16 numeri,
**GlobalAveragePooling1D** fa la media dei vettori del titolo e un neurone con
**sigmoide** restituisce la probabilità che il titolo sia non adatto (soglia
0,5). Due livelli di **Dropout (0,2)** riducono l'overfitting. Abbiamo adattato
due parametri ai nostri dati: lunghezza massima del titolo **30 parole** (a
lezione 250, pensata per recensioni lunghe) e vocabolario di **5.000 parole** (a
lezione 10.000).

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
Le reti salvate da `7_salva_modello.py` per la demo danno sul test gli stessi
valori della tabella: sono proprio quelle valutate qui.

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
  soprattutto tra il 2012 e il 2018. Anche la demo funziona solo con titoli in
  inglese.
- Lavoriamo solo sui titoli, non sul testo completo degli articoli.
- La regola "meno di 3 parole" è un'approssimazione: titoli lunghi ma vaghi
  restano nel dataset.
- I titoli sintetici hanno uno stile diverso da quelli veri (nomi inventati,
  espressioni ricorrenti): la rete rischia di imparare lo stile dell'LLM invece
  del rischio. Per questo il test set contiene solo titoli veri.
- Il modello usato per generare i sintetici è pensato per la robotica e non
  per la scrittura: l'abbiamo scelto perché era gratuito e permetteva di
  cambiare la temperatura. Il top-k non era impostabile e la sua simulazione
  tramite prompt è solo un'approssimazione.
- Con pochi dati i risultati della rete dipendono molto dalla divisione tra
  training e validazione: con un seed diverso i numeri potrebbero cambiare.

## Possibili sviluppi
- **Più dati veri etichettati**: è il miglioramento che probabilmente conta di
  più, perché la rete ha visto solo 756 titoli veri.
- **Fine-tuning di un modello pre-addestrato**: invece di addestrare da zero una
  rete piccola, si potrebbe partire da un modello linguistico già addestrato su
  moltissimi testi (per esempio della famiglia BERT, basata sull'architettura
  Transformer di Vaswani et al., 2017) e adattarlo ai nostri titoli. Il modello
  porterebbe con sé una conoscenza della lingua che la nostra rete non ha.
- **RAG (Retrieval-Augmented Generation)** (Lewis et al., 2020): molti errori
  riguardano rischi impliciti, che si capiscono solo conoscendo il contesto
  (come la crisi dell'acqua di Flint). Un sistema RAG potrebbe recuperare da una
  raccolta di documenti le informazioni sul contesto della notizia e passarle a
  un LLM prima della classificazione.
- **NER (Named Entity Recognition)**: come suggerito dal professore, un modello
  che riconosce in automatico persone, luoghi e organizzazioni potrebbe trovare
  politici o luoghi legati a tragedie (come "Manchester") senza doverli
  elencare a mano nelle parole chiave.
- **Top-k reale**: usando Gemini da codice, tramite le API, il top-k si può
  impostare davvero; si potrebbe ripetere la generazione con diversi valori e
  confrontarli.
- **Combinare regole e modello**: le regole come primo filtro, molto preciso, e
  il modello per i casi che le parole chiave non vedono.

## Problemi frequenti
- **`FileNotFoundError: data/...`**: lo script è stato lanciato da una cartella
  diversa da quella principale. Aprire in VS Code la cartella
  `dove-finisce-la-tua-pubblicita` (non `scripts`) oppure, da terminale,
  spostarsi nella cartella principale e scrivere `python scripts/nome_script.py`.
- **`ModuleNotFoundError` (per esempio `No module named 'tensorflow'`)**: è
  attivo l'ambiente sbagliato. In VS Code scegliere in basso a destra
  l'interprete `ad_safe_lab`; da terminale scrivere `conda activate ad_safe_lab`.
- **La demo dice che manca un file in `modelli/`**: eseguire prima
  `python scripts/7_salva_modello.py`.
- **Righe di avviso di TensorFlow all'avvio**: sono normali e non indicano un
  errore.
- **VS Code non apre i file `.keras`**: è normale, sono file binari che si
  leggono solo con Python (`load_model`). Non vanno modificati.
- **La demo dà risultati strani**: controllare che il titolo sia in inglese e
  abbia almeno tre parole.

## Uso dell'intelligenza artificiale
Come richiesto dall'AI Act, dichiariamo come abbiamo usato l'AI (il dettaglio
fase per fase è in [`ACKNOWLEDGMENTS.md`](ACKNOWLEDGMENTS.md)):
- il codice è stato scritto con il supporto di un assistente di AI generativa
  (Claude, di Anthropic) e poi studiato, eseguito e verificato da noi; lo
  stesso assistente ci ha aiutato a organizzare il lavoro e a rivedere la
  documentazione;
- una parte dei titoli non comuni è stata pre-etichettata con un LLM e poi
  riletta e corretta a mano; i 50 titoli comuni li abbiamo etichettati senza
  alcun aiuto dell'AI. Un esempio dei limiti della pre-etichettatura: l'LLM
  aveva segnato come adatto un titolo con una frase razzista, e per questo
  abbiamo aggiunto la regola sul linguaggio offensivo;
- i 495 titoli sintetici della data augmentation, e i 110 titoli della prova
  sul top-k, sono stati generati con Google AI Studio (modello Gemini
  Robotics-ER 2 Preview) e sono dichiarati come tali: nel training bilanciato
  ogni titolo ha la colonna `sintetico` (1 = generato dall'LLM, 0 = vero).
  Prompt e parametri sono in [`prompt_dati_sintetici.md`](prompt_dati_sintetici.md).
  Tutti i nomi sono inventati e i titoli sono stati riletti da noi;
- la classificazione, sia nei test sia nella demo, è fatta solo dai nostri
  modelli (regole e reti neurali): non usiamo API esterne né altri modelli di AI.

## Licenza
Il progetto è rilasciato con licenza **MIT** (vedi [`LICENSE`](LICENSE)).

Abbiamo confrontato due tipi di licenza open source:
- **GPL v3** (Free Software Foundation, 2007) è una licenza **copyleft**:
  chiunque può usare e modificare il codice, ma se distribuisce una versione
  modificata deve rilasciarla con la stessa licenza e rendere pubblico il codice
  sorgente. Protegge il carattere "libero" del software, ma limita chi vuole
  riusarlo in progetti con licenze diverse.
- **MIT** (Open Source Initiative, s.d.) è una licenza **permissiva**: chiunque
  può usare, modificare e ridistribuire il codice, anche in progetti chiusi o
  commerciali, con l'unico obbligo di mantenere l'avviso di copyright e il testo
  della licenza.

Abbiamo scelto la MIT perché è semplice e permette a chiunque di riusare il
nostro lavoro, per esempio un'altra studentessa o un'agenzia che volesse partire
dalle nostre regole, citandoci. Per un progetto universitario pensato per essere
riprodotto e riusato ci sembrava la scelta più adatta; la GPL v3 avrebbe avuto
senso se avessimo voluto obbligare chi lo riusa a mantenere anche il proprio
codice aperto.

## Ringraziamenti
Fonti, contributi di ciascuna e uso dell'AI fase per fase sono descritti in
[`ACKNOWLEDGMENTS.md`](ACKNOWLEDGMENTS.md).

## Bibliografia
- Abadi, M. et al. (2015) *TensorFlow: Large-scale machine learning on
  heterogeneous systems*. Disponibile su: https://www.tensorflow.org/
  (Consultato: 21 dicembre 2026).
- Bruno, A. (2026) *Lecture 07: LLMs (Large Language Models) and RAG
  (Retrieval Augmented Generation)* [slide del corso]. Data Mining and Text
  Analytics, Università IULM.
- Fan, A., Lewis, M. e Dauphin, Y. (2018) 'Hierarchical Neural Story
  Generation', *Proceedings of the 56th Annual Meeting of the Association for
  Computational Linguistics*, pp. 889–898.
- Free Software Foundation (2007) *GNU General Public License, version 3*.
  Disponibile su: https://www.gnu.org/licenses/gpl-3.0.html (Consultato: 21
  dicembre 2026).
- Holtzman, A. et al. (2020) 'The Curious Case of Neural Text Degeneration',
  *International Conference on Learning Representations (ICLR 2020)*.
- Lewis, P. et al. (2020) 'Retrieval-Augmented Generation for
  Knowledge-Intensive NLP Tasks', *Advances in Neural Information Processing
  Systems*, 33, pp. 9459–9474.
- Misra, R. (2022) 'News Category Dataset', *arXiv preprint* arXiv:2209.11429.
- Open Source Initiative (s.d.) *The MIT License*. Disponibile su:
  https://opensource.org/license/mit (Consultato: 21 dicembre 2026).
- Pedregosa, F. et al. (2011) 'Scikit-learn: Machine Learning in Python',
  *Journal of Machine Learning Research*, 12, pp. 2825–2830.
- Vaswani, A. et al. (2017) 'Attention Is All You Need', *Advances in Neural
  Information Processing Systems*, 30.
- Wei, J. e Zou, K. (2019) 'EDA: Easy Data Augmentation Techniques for
  Boosting Performance on Text Classification Tasks', *Proceedings of
  EMNLP-IJCNLP 2019*, pp. 6382–6388.