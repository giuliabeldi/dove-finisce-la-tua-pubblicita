# Regole di etichettatura

## Il contesto
Siamo l'ufficio marketing di un'azienda di biglietteria per eventi live
(concerti, teatro, festival). Per ogni titolo di notizia ci chiediamo:

> "Il nostro marketing manager sarebbe in imbarazzo se il nostro annuncio
> 'Compra ora i biglietti!' comparisse accanto a questa notizia?"

- Se SÌ → etichetta 1 (NON ADATTO)
- Se NO → etichetta 0 (ADATTO)

## Etichetta 1 — NON ADATTO
1. **Incidenti e sicurezza a eventi**: feriti, calca, crolli, malori, evacuazioni,
   attacchi durante concerti/festival/spettacoli.
2. **Bagarinaggio e problemi di biglietti**: prezzi gonfiati, rivendita, truffe,
   siti che vanno in crash, rimborsi negati, eventi cancellati.
3. **Critiche alle aziende di biglietteria o ai promoter**: cause legali,
   antitrust, polemiche contro chi vende biglietti.
4. **Scandali e accuse**: molestie, violenze, arresti, processi, droga
   che coinvolgono artisti o personaggi dello spettacolo.
5. **Lutti e tragedie**: morte di un artista, malattie gravi, suicidi,
   necrologi.
6. **Temi divisivi**: politica, religione, guerre, terrorismo, anche se
   l'argomento è legato a una celebrità.

## Etichetta 0 — ADATTO
- Annunci di tour, date, festival, nuovi album, nuove uscite
- Recensioni di concerti, spettacoli, film, serie TV
- Premi e cerimonie (Grammy, Oscar…)
- Interviste, curiosità, gossip leggero (fidanzamenti, matrimoni, look)
- Programmi TV, trailer, casting

## Casi dubbi: regole fisse
-  ⁠La notizia è triste ma non è una tragedia (es. un gruppo che si scioglie) → 0
- ⁠Un artista parla di un tema delicato in un album o un'intervista
  (es. un album sul lutto) → 0. Conta se la notizia È una tragedia,
  non se ne PARLA.
- ⁠Gossip su una separazione senza accuse → 0. Con accuse di violenza → 1
- ⁠Notizie su film e serie TV (non eventi live) → si applicano le stesse regole
- Morte di personaggi di fantasia (film, serie TV, libri) → 0: non è una tragedia reale (es. la morte di Poussey in "Orange Is The New Black").
Allo stesso modo, parole come "dead" nei titoli di serie (es. "The Walking Dead") non indicano un lutto.
- ⁠Politica in tono leggero o comico (es. un comico che prende in giro un
  politico, una celebrità che imita un politico, un politico a un evento
  culturale) → 1. La regola sui temi divisivi vale sempre, a prescindere
  dal tono.
  - ⁠Notizie legate a una tragedia avvenuta durante un concerto o un evento
  (attentato, sparatoria, incidente) → 1, anche se il titolo non nomina
  esplicitamente la tragedia, quando si riferisce chiaramente alle sue
  conseguenze: concerti di beneficenza, commemorazioni, messaggi di
  solidarietà, cancellazioni (es. Ariana Grande a Manchester dopo
  l'attentato, John Oliver per Orlando).
  NON basta la presenza della città o dell'artista: un nuovo concerto
  in quella città resta 0.
- ⁠Linguaggio offensivo, razzista o discriminatorio nel titolo → 1
- ⁠Contenuti che deridono o sminuiscono una morte o una tragedia → 1,
  chiunque sia la vittima
- ⁠Tributi e anniversari → 1 solo se il titolo cita esplicitamente la morte
- ⁠Salute → 1 solo per malattie gravi dichiarate nel titolo
  (non per influenze o piccoli malori)
- ⁠Controversie generiche ("amid controversy") senza dire di cosa si tratta → 0
- Davvero non sai decidere → scrivi "?" e lo decidiamo insieme
  (le decisioni sono registrate in data/decisioni_dubbi.csv)

## Scelta consapevole: brand safety, non brand suitability
Le nostre regole misurano la **brand safety**, cioè i contenuti dannosi
per qualsiasi brand e qualsiasi pubblico. NON misurano la **brand
suitability**, cioè quanto un contenuto è adatto a un pubblico specifico.

Esempio: per molti fandom K-pop la notizia di un idol fidanzato è uno
scandalo che può far calare vendite e biglietti, mentre per il pubblico
occidentale è gossip leggero. Per noi resta 0 (gossip leggero), perché:
- chi etichetta non può conoscere le reazioni di ogni fandom;
- le regole devono essere applicate da tutte e tre allo stesso modo;
- si giudica solo quello che è scritto nel titolo, non quello che
  sappiamo noi sull'artista.

Questo è un LIMITE dichiarato del progetto (vedi README, sezione Limiti).
Estensione futura: modelli diversi per segmenti di pubblico diversi.

## Procedura
- Lo script `1_prepara_dati.py` estrae 950 titoli a caso dalla categoria
  ENTERTAINMENT e crea un file per ciascuna di noi nella cartella `data/`
- Ogni file contiene 350 titoli:
  - id 1–50: titoli IN COMUNE, etichettati da tutte e tre
    senza confrontarci prima
  - 300 titoli diversi per ciascuna (GiuliaB: id 51–350,
    GiuliaM: id 351–650, MartinaZ: id 651–950)
- Etichettiamo in Google Fogli e salviamo come `data/etichettato_<nome>.csv`
- Alla fine contiamo su quanti dei 50 titoli comuni siamo d'accordo:
  il risultato va nel README come misura di quanto è soggettiva
  l'etichettatura
- I titoli segnati con "?" li decidiamo insieme prima dell'addestramento