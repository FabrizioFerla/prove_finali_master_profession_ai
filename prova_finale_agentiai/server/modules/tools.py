#IMPORT
import json
import chromadb
import modules.model as model
import modules.costanti as costanti
from modules.storage import get_embed_model
from functools import cache
from pydantic import BaseModel
from llama_index.retrievers.bm25 import BM25Retriever
from llama_index.core.retrievers import QueryFusionRetriever
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.core import StorageContext, VectorStoreIndex
from llama_index.core.llms import MockLLM

def pydantic_to_tool_schema(name: str, description: str, params_model: BaseModel | None) -> dict:
    """Genera un tool schema da un modello Pydantic."""
    schema = params_model.model_json_schema() if params_model else {"type": "object", "properties": {}}
    if params_model:
        schema.pop("title", None)
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": schema
        }
    }

@cache
def get_index() -> VectorStoreIndex:
    """Ricarica da disco l'indice creato nella fase offline."""
    collection = chromadb.PersistentClient(path=costanti.CHROMA_DIR).get_collection(costanti.COLLECTION)
    storage_context = StorageContext.from_defaults(
        vector_store=ChromaVectorStore(chroma_collection=collection),
        persist_dir= costanti.DOCSTORE_DIR,
    )
    return VectorStoreIndex(nodes=[], storage_context=storage_context,
                            embed_model=get_embed_model())

@cache
def get_retriever() -> QueryFusionRetriever:
    index = get_index()
    return QueryFusionRetriever(
        retrievers=[
            BM25Retriever.from_defaults(docstore=index.docstore, similarity_top_k=5),
            index.as_retriever(similarity_top_k=5),
        ],
        retriever_weights=[0.4, 0.6],
        mode="relative_score",
        similarity_top_k=5,
        num_queries=1,
        use_async=False,
        llm=MockLLM(),
    )

def cerca_documenti(query: str) -> dict:
    return {"risultati": [
        {"testo": r.node.get_content(), "score": float(r.score or 0), "metadata": r.node.metadata}
        for r in get_retriever().retrieve(query)
    ]}

@cache
def load_documents() -> list[dict]:
  """
  Carica i dati da un file json
  """
  with open(costanti.ARCHIVE, "r", encoding="utf-8") as f:
      archive_records = json.load(f)

  return archive_records

@cache
def extract_data(key: str) -> list[dict]:
    """Restituisce il contenuto associato alla chiave richiesta."""
    
    archive_records = load_documents()
    
    return archive_records[key]

@cache
def leggi_kpi() -> dict:
    """
    Restituisce i kpi
    """
    kpis = extract_data("kpi")
    
    return {"risultati": [
            {"fonti": k["fonti"], "kpi": k["kpi"], "valore": k["valore"], "calcolo": k["calcolo"]}
            for k in kpis
        ]}

def leggi_segnalazioni(anno: int | None = None, kpi: str | None = None) -> dict:
    """Restituisce le segnalazioni, filtrate per anno e/o KPI."""
    campi = ("id", "tipo", "descrizione", "anno", "kpi", "verificata", "fonti", "documenti")
    risultati = [
        {c: s[c] for c in campi}
        for s in extract_data("segnalazioni")
        if (anno is None or str(anno) in str(s["anno"]))
        and (kpi is None or kpi.lower() in str(s["kpi"] or "").lower())
    ]
    return model.SegnaletaionResult(totale=len(risultati), segnalazioni=risultati)

def calcola_kpi(corrente: dict, precedente: dict) -> dict:
    """Calcola tutti i KPI di FORMULE.

    Ogni voce è (nome, offset): 0 = anno corrente, -1 = anno precedente.
    """
    valori = {0: dict(corrente), -1: dict(precedente)}
    risultati = {}

    for nome, (voci, funzione, formula, modello) in costanti.FORMULE.items():
        argomenti = [valori[offset].get(voce) for voce, offset in voci]

        if None in argomenti:
            valore, calcolo = None, "dati mancanti"
        else:
            calcolo = modello.format(*(f"{a:.2f}" for a in argomenti))
            try:
                valore = round(funzione(*argomenti), 2)
            except ZeroDivisionError:
                valore = None

        valori[0][nome] = valore  # rende il KPI disponibile ai successivi (pfn -> pfn_ebitda)
        risultati[nome] = {"valore": valore, "formula": formula, "calcolo": calcolo}

    return risultati

def simula_scenario(ricavi: float, ricavi_precedenti: float, ebitda: float, debiti_lungo: float,
                    debiti_breve: float, liquidita: float, oneri_finanziari: float,
                    delta_ricavi: float = 0, delta_costi: float = 0, delta_tassi: float = 0) -> dict:
    """Confronta i KPI di partenza con quelli ottenuti variando ricavi, costi e tassi.

    I costi operativi (ricavi - EBITDA) variano solo con delta_costi, non con i ricavi.
    """
    oneri = abs(oneri_finanziari)
    costi = ricavi - ebitda
    nuovi_ricavi = ricavi * (1 + delta_ricavi / 100)

    voci_base = {"ricavi": ricavi, "ebitda": ebitda, "debiti_lungo": debiti_lungo,
                 "debiti_breve": debiti_breve, "liquidita": liquidita, "oneri_finanziari": oneri}
    voci_scenario = {
        **voci_base,
        "ricavi": nuovi_ricavi,
        "ebitda": nuovi_ricavi - costi * (1 + delta_costi / 100),
        "oneri_finanziari": max(0, oneri + (debiti_lungo + debiti_breve) * delta_tassi / 100),
    }

    precedente = {"ricavi": ricavi_precedenti}
    base = calcola_kpi(voci_base, precedente)
    scenario = calcola_kpi(voci_scenario, precedente)

    variazioni = {}
    for nome in base:
        prima, dopo = base[nome]["valore"], scenario[nome]["valore"]
        variazioni[nome] = None if None in (prima, dopo) else round(dopo - prima, 2)
    
    debiti = debiti_lungo + debiti_breve
    passaggi = {
        "ebitda": f"{nuovi_ricavi:.2f} - {costi:.2f} * (1 + {delta_costi} / 100) = {voci_scenario['ebitda']:.2f}",
        "oneri_finanziari": f"{oneri:.2f} + {debiti:.2f} * {delta_tassi} / 100 = {voci_scenario['oneri_finanziari']:.2f}",
    }

    return {
        "ipotesi": {"delta_ricavi": delta_ricavi, "delta_costi": delta_costi, "delta_tassi": delta_tassi},
        "base": base,
        "passaggi": passaggi,
        "scenario": scenario,
        "variazioni": variazioni,
    }

TOOL_SCHEMAS = [
    pydantic_to_tool_schema("cerca_documenti", "Cerca nei documenti finanziari i passaggi e le tabelle rilevanti, con fonte e pagina.", model.CercaDocumentiInput),
    pydantic_to_tool_schema("leggi_kpi","Restituisce i KPI finanziari estratti dai documenti, con anno, valore e fonti.",model.LeggiKpiInput),
    pydantic_to_tool_schema("leggi_segnalazioni","Restituisce le anomalie rilevate nei documenti: errori di quadratura nelle tabelle e valori incoerenti tra documenti diversi, con anno, KPI e fonti.", model.LeggiSegnalazioniInput),
    pydantic_to_tool_schema("simula_scenario", "Makes a reservation at the given restaurant", model.SimulaScenarioInput),
]

TOOL_FUNCTIONS = {
    "cerca_documenti": cerca_documenti,
    "leggi_kpi": leggi_kpi,
    "leggi_segnalazioni": leggi_segnalazioni,
    "simula_scenario": simula_scenario,
}