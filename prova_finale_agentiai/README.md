# Consegna

## Requisiti
Ogni settimana i nostri analisti leggono centinaia di pagine tra bilanci, relazioni di revisione, memo di credito e verbali dei comitati rischio. È un lavoro prezioso ma lento, e nelle revisioni a campione emergono con regolarità omissioni, incoerenze tra sezioni dello stesso documento e passaggi ambigui che nessuno aveva notato.

Vorremmo capire se un agente AI conversazionale può diventare il primo livello di lettura di questa documentazione. L'idea è un prototipo che sappia fare tre cose:

1. Leggere e strutturare i documenti finanziari, estraendo i KPI rilevanti e segnalando anomalie, dati mancanti o dichiarazioni tra loro incoerenti.
2. Simulare scenari di rischio, mostrando come cambiano gli indicatori al variare di alcune ipotesi economiche di base.
3. Rispondere in modo interattivo alle domande dell'analista sulle analisi prodotte, citando i passaggi dei documenti su cui si basa e suggerendo verifiche o azioni correttive.

Sopra questo vorrei una dashboard di monitoraggio anche minimale, per vedere a colpo d'occhio le esposizioni e i punti di attenzione aperti.

Sul fronte tecnologico ci interessa un approccio basato su LLM con orchestrazione tramite LangChain e indicizzazione documentale con LlamaIndex: vogliamo valutarne la tenuta su documentazione reale prima di portarli nei mandati clienti.

Un punto importante: per ovvie ragioni di riservatezza non possiamo condividere materiale dei clienti. Genera tu un corpus di documenti fittizi ma realistici (bilanci, memo di credito, relazioni di audit) usando un LLM a tua scelta, inserendovi deliberatamente alcune criticità da far emergere. Consegnaceli insieme al codice, così possiamo replicare i test.

Non mi aspetto un sistema pronto per la produzione: mi interessa capire quanto ci si può fidare delle segnalazioni e dove invece serve sempre l'occhio dell'analista. Sii esplicito sui limiti che incontri.

# Spiegazione flusso

L'intero progetto è diviso in due fasi:

- **Fase offline**: viene eseguita una sola volta. Legge i pdf dalla cartella __documents/__, separa testo e tabelle, costruisce l'indice di ricerca salva i dati in un database vettoriale (__ChromaDB__) e in un docstore di __LlamaIndex__. dagli stessi testi e tabelle estrae i __KPI__ e salva in un file JSON segnalazioni e fonti

- **Fase online**: è il cuore dell'applicazione. Un Agente AI  risponde alle domande dell'analista usando l'indice e i KPI prodotti nella fase offline, citando le fonti

Ogni esecuzione della fase offline ricostruisce da zero la collezione di Chroma e l'archivio JSON

![intero_flusso](./server/graphs/intero_flusso.png)

## Fase Offline

![offline](./server/graphs/offline.png)

Il flusso offline è pensato per essere effettuato una volta sola su tutti i documenti PDF presenti nella cartella Documents.
Il flusso inizia dal caricamanento di tutti i PDF (__list_pdfs__) in una lista di __Path__presenti nella cartella __documents/__. 

### Parser
Ogni file viene passato a un parser (__parsing_pdf__) che tramite la libreria __Docling__ permettere di separare il testo dalle tabelle. La funzione restituisce una tupla di liste:

- list[TableModel]: ogni tabella con id, righe (rows), versione markdown, file di origine, pagina e sezione;
- list[TextModel]: ogni blocco di testo con file di origine, etichetta Docling (paragrafo, titolo di sezione, ecc.), pagina e sezione.

Dal Parser il flusso si divide in due rami: il __ramo di ricerca__ e il __ramo KPI__:

#### Ramo di ricerca

1. **text_to_nodes**: i testi vengono raggruppati per coppia (sezione e documento). Per ogni gruppo viene preparata una lista di __TextNode__ formata da metadata e testi. Tramite l'utilizzo del __SentenceSplitter__ di __llman_index__, i nodi vengono spezzettati in __chunk__ di 256 token con sovrapposizione 30 e restituisce in una lista di __TextNode__

2. **table_to_nodes**: le tabelle, invece vengono trattate diversamente rispetto ai testi, in quanto non è una buona pratica separarli perché comporterebbe una perdita di contesto dell'intera tabella; è questo il motivo per cui il metodo __table_to_node__ riceve una lista di __TableModel__ e, per ogni tabella prepara un nodo formato dalla tabella in formato markdown con i sui metadata. Il metodo restituisce la lista dei nodi.

3. I nodi recuperati vengono passati a un construttore di indici che ha il compito di calcolare gli embedding, salvare i vettori in __ChromaDB__  e i nodi nel __docstore__ utile, successivamente, per la ricerca lessicale (__BM25__) della ricerca ibrida.

### Estrazione e calcolo KPI

Un __KPI__ (_Key Performance Indicator_) è un valore numerico che permette di valutare l'efficienza di un'azienda e il suo andamento.

Gli indici calcolati sono:

1. **pfn (Posizione finanziaria netta)**: misura l'indebitamento finanziario netto di un'azienda, cioè la differenza tra i debiti finaziari e le disponibilità liquide.

$$PFN = debiti\_lungo + debiti\_breve - liquidita$$

Una PFN positivo, indica che i debiti finanziari superano la liquidità, mentre una PFN negativo indica che la liquidità e le attività finanziarie superano i debiti.

2. **pfn/ebitda (leva finanziaria)**: misura la sostenibilità del debito aziendale e indica in quanti anni l'azienda può ripagare il proprio debito finanziario usando tutto il margine operativo lordo. 

$$Leva = PFN/EBITDA$$

Valori: Sotto 3x indebitamento sostenibile; tra 3x e 4x leva significativa da monitorare; sopra 4x tensione finanziari. Un valore negativo con EBITDA positivo indica cassa netta superiore ai debiti.

3. **crescita ricavi**: misura la variazione percentuale del fatturato rispetto all'anno precedente.

$$Crescita = (Ricavi periodo corrente - Ricavi Periodo Precedente)/Ricavi periodo precendete X 100$$

4. **copertura oneri**: misura quante volte il margine operativo lordo (EBITDA) riesce a coprire gli interessi e gli oneri finanziari.

$$
\text{Oneri finanziari} = \frac{\text{EBITDA}}{\left| \text{ONERI} \right|}
$$

Valori superiori a 3 indicano una buona sostenibilità del debito; valori prossimi o inferiori a 1 segnalano tensione finanziaria."

#### Ramo di KPI
Per calcolare i KPI e le segnalazioni abbiamo bisogno dei dati presenti sia nelle tabelle che nei testi, utili per effetuare i calcoli.

1.  __raw_facts__ (tabelle): ogni cella numerico di ogni tabella diventa un fatto con documenti, tabella, pagina, etichetta di riga, anno e valore.

2. __text_fact__ (testi): per ogni documento l'LLM legge il testo ed estrae i valori numerici citati nei documenti esplitamente, con anno, etichetta e la frase da cui sono presi nello stesso formato dei fatti delle tabelle. I valori che non hanno un riferimento nel documento vengono scartati.

3. __map_labels__: le etichette di tutti i fatti (tabelle e testi), vengono mandate a un LLM. L'LLM abbina ogni etichetta a una delle voci o dei KPI della tabella sopra; se non c'è corrispondenza restituisce "altro" e il fatto viene ignorato.

4. __compute_and_check__ (codice):
    - Raccoglie i KPI letti con la loro fonte
    - Calcal i KPI derivati per ogni documento e anno
    - esegue quattro controlli deterministici:
        - quadratura: nelle tabelle con righe "Totale", la somma delle voci deve coincidere con il totale (check_totals, lavora sulle tabelle originali);
        - incoerenza tra documenti: lo stesso KPI nello stesso anno ha valori diversi in documenti diversi (tolleranza 0,5%);
        - calcolo errato: il valore dichiarato nel documento è diverso da quello ricalcolato (tolleranza 2%);
        - covenant: PFN/EBITDA supera la soglia di 3,5x.

5. __review_documents__: l'LLM legge ogni documento per intero(testo e tabelle) insieme ai KPI calcolati e restituisce critiche qualitative: incorenze interne, dichierazioni non supportate, dati o allegati citati ma mancanti. Per ogniuno riporta la frase del documento; se la frase non vien ritrovata nel testo, la segnalazione viene marcata come "citazione non verificata".
6. __save_archive__: KPI, segnalazioni dei controlli, segnalazioni dell'LLM e abbinamento etichetta vengono salvati in uno file JSON, all'interno della cartella __storage/__

### Limiti

- Affidabilità delle segnalazioni: i controlli deterministici sono riproducibili e verificabili. La revisione dei documenti e i valori estratti dall'LLM, devono essere controllati da un esperto.
- Embedding: il modello legge al massimo 512 token, quindi le tabelle molto grandi vengono troncate dall'emebedding

## Fase Online

![online](./server/graphs/online.png)

La fase online è la parte più importante in cui l'analista finaziario pone le domande in linguaggio naturare a un agente ReAct. L'agente ha a disposizione dei tool che in base alla domanda che gli viene posta dall'analista decide quale tool chiamare, ragiona e ne osserva il risutlato fino a creare una risposta.

I tool disponibili per l'agente sono:

1. **cerca_documenti**: cerca informazioni nei documenti
2. **leggi_kpi**: legge gli indicatori finanziari
3. **leggi_segnalazioni**: legge le segnalazioni
4. **simula_scenario**: simula scenari ipotetici

La risposta data dall'agente passa per 2 veriche:

1. **Controolo da Codice**: esegue dei controlli automatici verificando la risposta, che i tool  non sono andati tutti in errore e che i valori numerici siano accompagnati dalla pagina
2. **Critico LLM**: solo se il controllo precedente è superato, il moodello linguistico valuta completezza accuratezza nella risposta.

Il flusso termina in uno di questi modi:

- **Risposta con citazioni**: se entrambi i controlli sono stati soddisfatti
- **Risposta con avviso (da verificare)**: se dopo il secondo tentativo restano problemi. In questo modo l'analista sa dove verificare

# Avvio dell'applicativo

## Prerequisiti

- Python **3.12.10**
- pip **26.3.1**

## Installazione

Dalla root del progetto:

1. Creare l'ambiente virtuale:

   ```bash
   python -m venv venv
   ```

   Su macOS / Linux potrebbe essere necessario usare `python3`.

2. Attivare l'ambiente virtuale:

   **macOS / Linux**
   ```bash
   source venv/bin/activate
   ```

   **Windows (Prompt dei comandi)**
   ```bat
   venv\Scripts\activate.bat
   ```

   **Windows (PowerShell)**
   ```powershell
   venv\Scripts\Activate.ps1
   ```

3. Aggiornare pip, se necessario:

   ```bash
   python -m pip install --upgrade pip
   ```

4. Installare le librerie:

   ```bash
   cd server
   pip install -r requirements.txt
   ```

## Configurazione

Creare un file `.env` nella root del progetto con le seguenti variabili:

```env
API_KEY="<valore>"
```

## Avvio del server

Dalla directory `server`, con l'ambiente virtuale attivo:

```bash
python main.py
```

Adesso il server è avviato all'indirizzo <http://127.0.0.1:8001>

# Avvio Client

Dalla directory `client` doppio click su file __index.html__.

# Dashboard

![dashboard](./server/graphs/dashboard.png)

La dashboard è una pagina HTML che mostra tre colonne divise come segue:

-  Nella prima colonna vengono rappresentate le segnalazioni a cui si può applicare un filtro per anno e kpi. Se si vuole filtrare solo per kpi è necessario inserire l'anno di pertinenza.
- Nella seconda tabella è possibile interfarciarsi con l'agente a cui è possibile porre domande sui documenti segnalazioni.
- Infinem nella terza e ultima colonna, viene mostrata la colonna dei kpi calcolati dai documenti

Il codice JavaScript non fa altro che richiamare le API esposte dal server.

# API in ascolto

Una volta avviato, il server sarà in ascolto all'indirizzo <http://127.0.0.1:8001>

## Endpoint disponibili

| Metodo | Endpoint | Descrizione |
|--------|----------|-------------|
| `POST` | `/chat` | Invia un messaggio all'agente |
| `GET` | `/session/{session_id}` | Restituisce una sessione |
| `GET` | `/sessions` | Restituisce la lista delle sessioni |
| `POST` | `/segnalazioni` | Restituisce la lista delle segnalazioni |
| `GET` | `/kpi` | Restituisce la lista dei kpi calcolati |

### `POST /chat`

Invia una domanda all'agente e ne restituisce la risposta.

**Body**

| Campo | Tipo | Obbligatorio | Descrizione |
|-------|------|--------------|-------------|
| `user_id` | `str` | Sì | Identificativo dell'utente |
| `session_id` | `UUID` | No | Identificativo della sessione |
| `message` | `str` | Sì | Messaggio da inviare all'agente |

**Esempio**

```json
{
  "user_id": "utente-1",
  "message": "Ciao, come puoi aiutarmi?"
}
```

### `GET /session/{session_id}`

Restituisce la sessione con il `session_id` indicato e il numero dei suoi messaggi.

**Parametri di path**

| Parametro | Tipo | Obbligatorio | Descrizione |
|-----------|------|--------------|-------------|
| `session_id` | `UUID` | Sì | Identificativo della sessione |

### `GET /sessions`

Restituisce la lista delle sessioni.

### `POST /segnalazioni`

Restituisce le segnalazioni filtrate per anno e, facoltativamente, per KPI.

**Body**

| Campo | Tipo | Obbligatorio | Descrizione |
|-------|------|--------------|-------------|
| `anno` | `int` | Sì | Anno di riferimento delle segnalazioni (es. `2025`) |
| `kpi` | `str` | No | Nome del KPI per cui filtrare; se omesso, restituisce le segnalazioni di tutti i KPI |

**Esempio**

```json
{
  "anno": "2025",
  "message": "ebitda"
}
```

### `POST /kpi`

Restituisce la lista dei kpi calcolati dai documenti

## Implementazioni future

- Aggiungere valutazione del sistema RAG con RAGAS
- Aggiungere monitoraggio con LangSmith
- Pacchettizzare la parte online e offline e la parte frontend in container Docker per separare le responsabilità
- Sviluppare la parte frontend con un framework tipo Angular o React
- Dare uno stile più appropiato alla chat per distinguere i messaggi inviati all'agente dalle sue risposte
- Nella pagina Aggiungere una sezione in cui è possibile aggiungere documenti

## NOTE!

Parti di template di HTML, CSS e JavaScript sono stati copiati da Internet per gli scopi progettuali e dare un minimo di stile e forma

