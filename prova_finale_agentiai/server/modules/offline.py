#IMPORT
import re
import json
import modules.costanti as costanti
import modules.model as model
import modules.utility as utility
from modules.llm import get_llm
from pathlib import Path
from itertools import groupby
from collections import defaultdict
from llama_index.core.schema import TextNode
from modules.storage import VectorStoreIndex, build_index
from docling.document_converter import DocumentConverter
from llama_index.core.node_parser import SentenceSplitter
from docling_core.types.doc import DocItemLabel, TableItem, TextItem


# FASE OFFLINE
def list_pdfs(folder: Path) -> list[Path]:
    """Restituisce i file PDF presenti nella cartella."""
    return sorted(f for f in folder.iterdir() if f.is_file() and f.suffix.lower() == ".pdf")

def parsing_pdf(file_path: Path, converter: DocumentConverter) -> tuple[list[model.TableModel], list[model.TextModel]]:
    """Estrae da un PDF le tabelle e i testi, con pagina e sezione di appartenenza."""
    document = converter.convert(file_path).document
    tables, texts = [], []
    section = None

    for item, _ in document.iterate_items():
        page = item.prov[0].page_no if item.prov else None

        if isinstance(item, TableItem):
            df = item.export_to_dataframe(doc=document)
            tables.append(model.TableModel(
                id=f"{file_path.stem}_page_{page}_table_{len(tables)}",
                rows=df.to_dict(orient="records"),
                markdown=df.to_markdown(index=False, disable_numparse=True),
                source=file_path.name,
                page=page,
                section=section,
            ))

        elif isinstance(item, TextItem):
            if item.label == DocItemLabel.SECTION_HEADER:
                section = item.text
            texts.append(model.TextModel(
                text=item.text,
                source=file_path.name,
                label=item.label,
                page=page,
                section=section,
            ))

    return tables, texts

def parse_corpus(folder: Path = costanti.DOCUMENTS) -> tuple[list[model.TableModel], list[model.TextModel]]:
    """Esegue il parsing di tutti i PDF della cartella."""
    converter = DocumentConverter()
    tables, texts = [], []
    for pdf in list_pdfs(folder):
        pdf_tables, pdf_texts = parsing_pdf(pdf, converter)
        tables.extend(pdf_tables)
        texts.extend(pdf_texts)
    return tables, texts

# Traformazione testi e tabelle in Fatti
def raw_facts(tables: list[model.TableModel]) -> list[dict]:
    """Ogni cella numerica sotto una colonna con un anno diventa un fatto: fonte, etichetta, anno, valore."""
    facts = []
    for table in tables:
        for row in table.rows:
            celle = list(row.items())
            etichetta = re.sub(r"\(.*?\)", "", str(celle[0][1])).strip()
            for colonna, valore in celle[1:]:
                anno = re.search(r"(19|20)\d\d", str(colonna))
                numero = utility.to_number(valore)
                if anno and numero is not None:
                    facts.append({
                        "source": table.source, "table_id": table.id, "page": table.page,
                        "label": etichetta, "year": int(anno.group()),
                        "value": numero, "raw": str(valore),
                    })
    return facts

def text_facts(texts: list[model.TextModel]) -> list[dict]:
    """
    Legge il testo di ogni documento con l'LLM, a blocchi che stanno nel contesto,
    e restituisce i valori numerici citati nello stesso formato di raw_facts.
    """
    istruzioni = (
        "Sei un analista finanziario. Dal testo seguente estrai SOLO i valori numerici "
        "esplicitamente scritti nel testo (importi, percentuali, multipli), con l'anno a cui si riferiscono. "
        "Gli importi vanno in migliaia di euro. Per ogni valore copia parola per parola la frase da cui lo prendi. "
        "Non calcolare nulla e non inventare valori.\n\n"
    )
    budget = utility._budget(istruzioni)

    facts, visti = [], set()
    for source in sorted({t.source for t in texts}):
        for blocco in utility.blocchi_documento(source, texts, [], budget):
            risposta = get_llm().invoke(istruzioni + blocco, model.FattiTesto)
            for f in risposta.fatti:
                if not utility._verifica_frase(f.frase, blocco):
                    continue
                chiave = (source, f.etichetta, f.anno, f.valore, f.frase)
                if chiave in visti:
                    continue
                visti.add(chiave)
                facts.append({
                    "source": source, "table_id": None,
                    "page": utility._trova_pagina(f.frase, source, texts),
                    "label": f.etichetta, "year": f.anno,
                    "value": f.valore, "raw": f.frase,
                })
    return facts

# Abbinamento etichette con KPI standard
def map_labels(etichette: list[str], blocco: int = 40) -> dict[str, str]:
    """
    Chiede all'LLM di abbinare ogni etichetta a un KPI di KPI_STANDARD.
    Le etichette vengono inviate a blocchi, così la risposta non supera il limite di token.
    """
    abbinamenti = {}
    for i in range(0, len(etichette), blocco):
        parte = etichette[i:i + blocco]
        prompt = ("Sei un esperto di finanza e contabilità. Per ogni etichetta presa da tabelle o testi di documenti "
                  "finanziari, indica il KPI standard corrispondente. Se non c'è corrispondenza, scrivi 'altro'. "
                  "Riporta ogni etichetta esattamente come è scritta.\n\n"
                  + "\n".join(f"- {etichetta}" for etichetta in parte))
        risposta = get_llm().invoke(prompt, model.Abbinamenti)
        abbinamenti.update({a.etichetta: a.kpi for a in risposta.risultati if a.kpi != "altro"})
    return abbinamenti

# Calcoli e controlli
def check_totals(tables: list[model.TableModel]) -> list[model.Segnalazione]:
    """
    Controlla le quadrature: nelle tabelle con righe "Totale" la somma delle voci
    deve coincidere con il totale. Gestisce anche subtotali seguiti da un totale generale.
    """
    segnalazioni = []
    for table in tables:
        if not table.rows or "totale" not in table.markdown.lower():
            continue
        prima, *colonne = table.rows[0].keys()
        righe = [(str(row[prima]).strip(), [utility.to_number(row[c]) for c in colonne])
                 for row in table.rows]

        for i, colonna in enumerate(colonne):
            anno = re.search(r"(19|20)\d\d", str(colonna))
            anno = int(anno.group()) if anno else None
            voci, subtotali = [], []

            for etichetta, numeri in righe:
                if all(n is None for n in numeri):
                    voci, subtotali = [], []
                    continue
                valore = numeri[i]
                if valore is None:
                    continue
                if not etichetta.lower().startswith("totale"):
                    voci.append(valore)
                    continue

                parziale, voci = sum(voci), []
                if subtotali and not utility._diversi(valore, sum(subtotali) + parziale, costanti.TOLLERANZA_QUADRATURA):
                    subtotali = []
                    continue
                if utility._diversi(valore, parziale, costanti.TOLLERANZA_QUADRATURA):
                    segnalazioni.append(model.Segnalazione(
                        tipo="quadratura", origine="codice", documenti=[table.source],
                        anno=anno, pagina=table.page,
                        descrizione=f"'{etichetta}' (colonna {colonna}) indica {round(valore, 2)}, "
                                    f"ma la somma delle voci è {round(parziale, 2)} "
                                    f"(differenza {round(valore - parziale, 2)})",
                        fonti=[f"{table.source}, pag. {table.page}, tabella {table.id}"],
                    ))
                subtotali.append(valore)
    return segnalazioni

def compute_and_check(facts: list[dict], abbinamenti: dict[str, str],
                      tables: list[model.TableModel]) -> dict:
    """
    1. raccoglie i KPI letti nei documenti, con la fonte;
    2. calcola i KPI derivati (FORMULE), documento per documento;
    3. controlli: quadrature, stesso dato diverso tra documenti o nello stesso documento,
       valore dichiarato diverso da quello ricalcolato, covenant PFN/EBITDA.
    Restituisce {"kpi": [...], "segnalazioni": [...]}.
    """
    abbinamenti = {k.lower().strip(): v for k, v in abbinamenti.items()}

    # 1. KPI LETTI: (documento, anno, kpi) -> valore e fonte
    letti = {}
    occorrenze = defaultdict(list)
    for f in facts:
        kpi = abbinamenti.get(f["label"].lower().strip())
        if not kpi or f["value"] is None:
            continue
        occorrenze[(f["source"], f["year"], kpi)].append(f)
        letti.setdefault((f["source"], f["year"], kpi), {"valore": f["value"], "fonti": [utility._fonte(f)]})

    # 2. KPI CALCOLATI, per ogni documento e anno
    calcolati = {}

    def valore(doc, anno, kpi):
        """Preferisce il valore calcolato (es. pfn dalle sue componenti) a quello letto."""
        return calcolati.get((doc, anno, kpi)) or letti.get((doc, anno, kpi))

    coppie = sorted({(d, a) for d, a, _ in letti})

    for doc, anno in coppie:
        for kpi, (ingressi, funzione, formula, schema) in costanti.FORMULE.items():
            dati = [valore(doc, anno + scarto, nome) for nome, scarto in ingressi]
            if any(d is None for d in dati):
                continue
            numeri = [d["valore"] for d in dati]
            try:
                risultato = funzione(*numeri)
            except ZeroDivisionError:
                continue
            calcolati[(doc, anno, kpi)] = {
                "valore": round(risultato, 4),
                "calcolo": f"{formula} = " + schema.format(*[round(n, 2) for n in numeri]) + f" = {round(risultato, 2)}",
                "fonti": list(dict.fromkeys(fonte for d in dati for fonte in d["fonti"])),
            }

    kpi = [{"documento": d, "anno": a, "kpi": k, "valore": v["valore"],
            "calcolo": "letto dal documento", "fonti": v["fonti"]}
           for (d, a, k), v in letti.items()]
    kpi += [{"documento": d, "anno": a, "kpi": k, **v} for (d, a, k), v in calcolati.items()]

    # 3. CONTROLLI
    segnalazioni = check_totals(tables)

    #Stesso KPI, stesso anno, valori diversi in documenti diversi
    per_kpi = defaultdict(list)
    for (doc, anno, nome), v in letti.items():
        per_kpi[(anno, nome)].append((doc, v["valore"]))
    for (anno, nome), valori in per_kpi.items():
        primo = valori[0][1]
        if any(utility._diversi(primo, v, costanti.TOLLERANZA_DOCUMENTI) for _, v in valori[1:]):
            elenco = "; ".join(f"{doc}: {round(v, 2)}" for doc, v in valori)
            segnalazioni.append(model.Segnalazione(
                tipo="incoerenza_documenti", origine="codice", documenti=[doc for doc, _ in valori],
                anno=anno, kpi=nome, descrizione=f"{nome} ha valori diversi -> {elenco}",
                fonti=[fonte for doc, _ in valori for fonte in letti[(doc, anno, nome)]["fonti"]],
            ))

    #Stesso KPI, stesso anno, valori diversi nello stesso documento (es. tabella e testo)
    for (doc, anno, nome), fatti in occorrenze.items():
        distinti = []
        for f in fatti:
            if all(utility._diversi(f["value"], d["value"], costanti.TOLLERANZA_INTERNA) for d in distinti):
                distinti.append(f)
        if len(distinti) > 1:
            elenco = "; ".join(f"{round(d['value'], 2)} ('{d['label']}')" for d in distinti)
            segnalazioni.append(model.Segnalazione(
                tipo="incoerenza_interna", origine="codice", documenti=[doc], anno=anno, kpi=nome,
                pagina=distinti[1]["page"],
                descrizione=f"{nome} ha valori diversi nello stesso documento -> {elenco}",
                fonti=[utility._fonte(d) for d in distinti],
            ))

    #Valore dichiarato diverso da quello ricalcolato
    for (doc_c, anno, nome), c in calcolati.items():
        for doc, v in per_kpi.get((anno, nome), []):
            if not utility._diversi(v, c["valore"], costanti.TOLLERANZA_CALCOLO):
                continue
            tipo = "calcolo_errato" if doc_c == doc else "incoerenza_documenti"
            segnalazioni.append(model.Segnalazione(
                tipo=tipo, origine="codice", documenti=list(dict.fromkeys([doc, doc_c])),
                anno=anno, kpi=nome,
                descrizione=f"{nome} dichiarato {round(v, 2)} in {doc}, "
                            f"ricalcolato dai dati di {doc_c}: {round(c['valore'], 2)} ({c['calcolo']})",
                fonti=list(dict.fromkeys(letti[(doc, anno, nome)]["fonti"] + c["fonti"])),
            ))

    #Covenant: PFN/EBITDA (calcolato o letto) sopra la soglia contrattuale
    for doc, anno in coppie:
        c = valore(doc, anno, "pfn_ebitda")
        if c and c["valore"] > costanti.SOGLIA_COVENANT:
            segnalazioni.append(model.Segnalazione(
                tipo="covenant", origine="codice", documenti=[doc], anno=anno, kpi="pfn_ebitda",
                descrizione=f"PFN/EBITDA = {round(c['valore'], 2)}x supera la soglia "
                            f"di {costanti.SOGLIA_COVENANT}x" + (f" ({c['calcolo']})" if "calcolo" in c else ""),
                fonti=c["fonti"],
            ))

    return {"kpi": kpi, "segnalazioni": segnalazioni}

# Revisione documenti
def review_documents(texts: list[model.TextModel], tables: list[model.TableModel], risultati: dict) -> list[model.Segnalazione]:
    """
    L'LLM legge ogni documento a blocchi (testo + tabelle) insieme ai KPI calcolati
    per quel documento e restituisce le criticità qualitative.
    """
    segnalazioni = []
    for source in sorted({t.source for t in texts}):
        riepilogo_kpi = "\n".join(
            f" - {k['anno']} {k['kpi']}: {k['valore']}"
            for k in risultati["kpi"] if k["documento"] == source
        )
        istruzioni = (
            "Sei un revisore che fa un primo livello di lettura di documenti finanziari. "
            "Segnala SOLO criticità concrete: affermazioni non supportate o contraddette dai numeri, "
            "incoerenze tra sezioni, dati o allegati citati ma mancanti, passaggi ambigui. "
            "Stai leggendo UNA PARTE del documento: non segnalare come mancante un dato "
            "che potrebbe trovarsi in un'altra parte. "
            "Per ogni criticità copia parola per parola la frase del documento. "
            "Se non trovi nulla restituisci una lista vuota.\n\n"
            f"KPI calcolati dal sistema per questo documento:\n{riepilogo_kpi}\n\n"
            f"DOCUMENTO {source} (parte 99 di 99):\n" 
        )
        blocchi = utility.blocchi_documento(source, texts, tables, utility._budget(istruzioni))

        for i, blocco in enumerate(blocchi, 1):
            prompt = istruzioni.replace("(parte 99 di 99)", f"(parte {i} di {len(blocchi)})") + blocco
            risposta = get_llm().invoke(prompt, model.SegnalazioniLLM)
            for s in risposta.segnalazioni:
                segnalazioni.append(model.Segnalazione(
                    tipo=s.tipo, origine="llm", documenti=[source], descrizione=s.motivo,
                    frase=s.frase, pagina=utility._trova_pagina(s.frase, source, texts, tables),
                    verificata=utility._verifica_frase(s.frase, blocco),
                ))
    return segnalazioni

# Gestione risultato e salvataggio su archivio
def extract_kpis(tables: list[model.TableModel], texts: list[model.TextModel]) -> dict:
    """
    raw_facts + text_facts -> map_labels -> compute_and_check -> review_documents.
    Restituisce {"kpi", "segnalazioni", "abbinamenti"}.
    """
    facts = raw_facts(tables) + text_facts(texts)
    etichette = sorted({f["label"] for f in facts})
    abbinamenti = map_labels(etichette)
    risultato = compute_and_check(facts, abbinamenti, tables)
    risultato["segnalazioni"] += review_documents(texts, tables, risultato)
    # id progressivo: permette ad agente e dashboard di riferirsi alla singola segnalazione
    risultato["segnalazioni"] = [{"id": f"S{i:03d}", **s.model_dump()}
                                 for i, s in enumerate(risultato["segnalazioni"], 1)]
    risultato["abbinamenti"] = abbinamenti
    return risultato

def save_archive(risultato: dict, path: Path = costanti.ARCHIVE) -> None:
    """Salva KPI, segnalazioni e abbinamenti in un file JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(risultato, f, ensure_ascii=False, indent=2)

# 3. INDICIZZAZIONE
def text_to_nodes(texts: list[model.TextModel], chunk_size: int = 256, chunk_overlap: int = 30) -> list[TextNode]:
    """Raggruppa i testi per (sezione, documento) e li divide in chunk con il SentenceSplitter."""
    nodes = []
    for (section, source), group in groupby(texts, key=lambda x: (x.section, x.source)):
        items = [g for g in group if g.label != DocItemLabel.SECTION_HEADER]
        if not items:
            continue
        pages = [item.page for item in items if item.page is not None]

        metadata = model.Metadata(
            source=source,
            section=section,
            type="text",
            page_start=min(pages) if pages else None,
            page_end=max(pages) if pages else None,
        )
        nodes.append(TextNode(
            text="\n\n".join(item.text for item in items),
            metadata=metadata.model_dump(exclude_none=True),
            excluded_embed_metadata_keys=["type", "page_start", "page_end"],
        ))

    splitter = SentenceSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return splitter.get_nodes_from_documents(nodes)

def table_to_nodes(tables: list[model.TableModel]) -> list[TextNode]:
    """Un TextNode per tabella (markdown + metadata): le tabelle non vengono divise in chunk."""
    nodes = []
    for table in tables:
        metadata = model.Metadata(
            source=table.source,
            section=table.section,
            type="table",
            page_start=table.page,
            page_end=table.page,
            table_id=table.id,
        )
        nodes.append(TextNode(
            text=table.markdown,
            metadata=metadata.model_dump(exclude_none=True),
            excluded_embed_metadata_keys=["type", "page_start", "page_end"],
        ))
    return nodes

# PIPELINE OFFLINE
def run_offline() -> VectorStoreIndex:
    tables, texts = parse_corpus(costanti.DOCUMENTS)

    risultato = extract_kpis(tables, texts)
    save_archive(risultato)

    nodes = text_to_nodes(texts) + table_to_nodes(tables)
    return build_index(nodes)