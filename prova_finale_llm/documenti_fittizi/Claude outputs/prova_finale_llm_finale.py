# Imports
import os
import json
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, field, asdict
from abc import ABC, abstractmethod
from email import policy
from email.parser import BytesParser
from pathlib import Path

import numpy as np
import chromadb
from dotenv import load_dotenv
from pydantic import BaseModel, Field, field_validator
from sentence_transformers import SentenceTransformer
from langchain_core.documents import Document
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from langchain_community.document_loaders import Docx2txtLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline
from langchain_openai import ChatOpenAI

load_dotenv()

# =============================================================================
# COSTANTI
# =============================================================================
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
EMBEDDING_MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"
BATCH_SIZE = 32
TOP_K_PER_DOC_THEME = 4          # chunk recuperati PER DOCUMENTO per ogni tema
MAX_TOKENS = 4096
# Limite di testo passato al modello in una sola chiamata. I documenti più lunghi
# vengono analizzati a finestre (map-reduce). ~24k caratteri = ~7k token: resta
# sotto i limiti di token/minuto del piano gratuito di Groq e nel contesto di Qwen-7B.
MAX_CONTEXT_CHARS = 24_000
# Per la verifica incrociata: se il corpus completo sta sotto questa soglia si passano
# i testi integrali, altrimenti le analisi strutturate dei singoli documenti.
MAX_CROSS_CONTEXT_CHARS = 24_000
DEVICE_MAP = "auto"
LOCAL_LLM_MODEL = "Qwen/Qwen2.5-7B-Instruct"
GROQ_MODEL = "openai/gpt-oss-120b"
LLM_API_BASE_URL = "https://api.groq.com/openai/v1"
BASE_FOLDER = Path(__file__).resolve().parent
VECTOR_FOLDER = str(BASE_FOLDER / "chroma_db")
COLLECTION_NAME = "datatrust_documents"
DATA_FOLDER = BASE_FOLDER / "documenti_fittizi"
OUTPUT_FOLDER = BASE_FOLDER / "output"
GROUND_TRUTH_PATH = BASE_FOLDER / "ground_truth.json"
SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".eml"}

CATEGORIES = [
    "Compliance",
    "Performance Finanziaria",
    "Strategia Aziendale",
    "Governance",
    "Relazioni con i clienti",
]

# Stesse etichette delle categorie, così report e classificazione parlano la stessa lingua
THEMES = {
    "Compliance": "rischi di compliance, obblighi normativi, scadenze regolamentari",
    "Performance Finanziaria": "risultati finanziari, ricavi, costi, margini, indicatori di performance",
    "Strategia Aziendale": "decisioni strategiche, piani futuri, iniziative di investimento",
    "Governance": "struttura organizzativa, ruoli e responsabilità, processi decisionali, "
                  "controlli interni, deleghe e poteri, delibere",
    "Relazioni con i clienti": "relazioni con i clienti, soddisfazione e reclami, fidelizzazione, "
                               "contratti e accordi commerciali, penali, rinnovi",
}

NOT_RELEVANT_TOKEN = "NON_PERTINENTE"


# =============================================================================
# SCHEMI E DATACLASS
# =============================================================================
class _LLMAnalysisSchema(BaseModel):
    category: str = Field(description="Una delle categorie ammesse")
    category_confidence: float = Field(default=0.0, description="Valore numerico tra 0.0 e 1.0")
    summary: str = Field(default="", description="Riassunto in 2-3 frasi")
    key_insights: List[str] = Field(default_factory=list,
                                    description="Fatti chiave per il management, con numeri esatti")
    recorded_dates: List[str] = Field(default_factory=list,
                                      description="Date e scadenze con il loro significato")
    detected_entities: List[str] = Field(default_factory=list,
                                         description="Persone, organi, clienti, normative citate")
    detected_amounts: List[str] = Field(default_factory=list,
                                        description="Importi e percentuali CON il loro significato, "
                                                    "es. 'EBITDA Q2 2026: 1,58 mln €'")
    critical_issues: List[str] = Field(default_factory=list,
                                       description="Non conformità normative, scadenze a rischio, "
                                                   "incongruenze numeriche, decisioni senza seguito, "
                                                   "rischi citati di passaggio ma rilevanti")
    recommendation: str = Field(default="", description="Azione raccomandata al management")

    # Il modello a volte emette null per un campo: lo normalizziamo invece di scartare tutto
    @field_validator("key_insights", "recorded_dates", "detected_entities",
                     "detected_amounts", "critical_issues", mode="before")
    @classmethod
    def _none_to_list(cls, v):
        return [] if v is None else v

    @field_validator("summary", "recommendation", mode="before")
    @classmethod
    def _none_to_str(cls, v):
        return "" if v is None else v

    @field_validator("category_confidence", mode="before")
    @classmethod
    def _none_to_zero(cls, v):
        return 0.0 if v is None else v


class _CrossFinding(BaseModel):
    type: str = Field(description="incongruenza_numerica | non_conformita | delibera_senza_seguito | "
                                  "rischio_sottovalutato | altro")
    description: str = Field(description="Descrizione precisa dell'anomalia, con i numeri")
    documents: List[str] = Field(default_factory=list, description="Nomi dei file coinvolti")
    evidence: str = Field(default="", description="Citazioni testuali che la dimostrano")
    severity: str = Field(default="media", description="alta | media | bassa")


class _CrossCheckSchema(BaseModel):
    findings: List[_CrossFinding] = Field(default_factory=list)


class _JudgeItem(BaseModel):
    id: str
    found: bool
    evidence: str = ""


class _JudgeSchema(BaseModel):
    results: List[_JudgeItem] = Field(default_factory=list)


@dataclass
class DocumentChunk:
    """Rappresentazione di un singolo chunk di testo"""
    chunk_id: str
    text: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    embedding: Optional[np.ndarray] = None


@dataclass
class DocumentAnalysis:
    """Risultati dell'analisi di un singolo documento"""
    file_name: str
    format: str
    category: str = "Unclassified"
    category_confidence: float = 0.0
    summary: str = ""
    key_insights: List[str] = field(default_factory=list)
    detected_dates: List[str] = field(default_factory=list)
    detected_amounts: List[str] = field(default_factory=list)
    detected_entities: List[str] = field(default_factory=list)
    critical_issues: List[str] = field(default_factory=list)
    recommendation: str = ""
    number_of_parts_analyzed: int = 0

    def as_text(self) -> str:
        """Versione testuale compatta, usata da verifica incrociata e valutazione."""
        def block(title, items):
            return f"{title}:\n" + ("\n".join(f"- {i}" for i in items) if items else "- nessuno")
        return "\n".join([
            f"DOCUMENTO: {self.file_name} ({self.format}) - categoria: {self.category}",
            f"Riassunto: {self.summary}",
            block("Insight", self.key_insights),
            block("Date", self.detected_dates),
            block("Importi", self.detected_amounts),
            block("Entità", self.detected_entities),
            block("Criticità", self.critical_issues),
            f"Raccomandazione: {self.recommendation}",
        ])


def save_json(data: Any, path: Path) -> None:
    """Scrive su un file temporaneo e poi lo rinomina: un'interruzione
    durante la scrittura non lascia mai un JSON corrotto."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


# =============================================================================
# ESTRATTORI
# =============================================================================
class Extractor(ABC):
    """Classe base astratta per la lettura dei documenti."""
    format: str

    @abstractmethod
    def extract(self, file_path: Path) -> List[Document]:
        ...

    def _enrich_metadata(self, file_path: Path, documents: List[Document]) -> List[Document]:
        for doc in documents:
            doc.metadata["file_name"] = file_path.name
            doc.metadata["format"] = self.format
        return documents


class PDFExtractor(Extractor):
    """Estrae il contenuto di un file PDF tramite PyPDFLoader."""
    format = "PDF"

    def extract(self, file_path: Path) -> List[Document]:
        documents = PyPDFLoader(str(file_path)).load()
        return self._enrich_metadata(file_path, documents)


class EmailExtractor(Extractor):
    """Estrae il contenuto di un'email (.eml) tramite email.parser."""
    format = "email"

    def extract(self, file_path: Path) -> List[Document]:
        with open(file_path, "rb") as file:
            message = BytesParser(policy=policy.default).parse(file)

        body = message.get_body(preferencelist=("plain", "html"))
        body_text = body.get_content() if body else ""

        headers = (
            f"Da: {message.get('From', '')}\n"
            f"A: {message.get('To', '')}\n"
            f"Cc: {message.get('Cc', '')}\n"
            f"Oggetto: {message.get('Subject', '')}\n"
            f"Data: {message.get('Date', '')}\n\n"
        )
        document = Document(page_content=headers + body_text)
        return self._enrich_metadata(file_path, [document])


class DocxExtractor(Extractor):
    """Estrae il contenuto di un documento Word tramite Docx2txtLoader."""
    format = "docx"

    def extract(self, file_path: Path) -> List[Document]:
        documents = Docx2txtLoader(str(file_path)).load()
        return self._enrich_metadata(file_path, documents)


class FormatManager:
    """Gestisce i formati di documento supportati (.docx, .pdf, .eml)."""
    def __init__(self):
        self.extractors: Dict[str, Extractor] = {
            ".eml": EmailExtractor(),
            ".pdf": PDFExtractor(),
            ".docx": DocxExtractor(),
        }

    def extract_document(self, file_path: Path) -> Document:
        extractor = self.extractors.get(file_path.suffix.lower())
        if extractor is None:
            raise ValueError(f"Nessun estrattore disponibile per il formato: {file_path.suffix}")

        contents = extractor.extract(file_path)
        combined_text = "\n".join(p.page_content for p in contents).strip()
        metadata = {"file_name": file_path.name, "format": extractor.format}
        return Document(page_content=combined_text, metadata=metadata)


# =============================================================================
# CHUNKER
# =============================================================================
class DocumentChunker:
    """Suddivisione dei documenti in chunk per l'indicizzazione."""
    def __init__(self, chunk_size: int = CHUNK_SIZE, chunk_overlap: int = CHUNK_OVERLAP):
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    def chunk_content(self, content: Document) -> List[DocumentChunk]:
        if not content.page_content.strip():
            return []

        chunks = []
        for i, text_chunk in enumerate(self.text_splitter.split_text(content.page_content)):
            chunks.append(DocumentChunk(
                chunk_id=f"{content.metadata.get('file_name')}_{content.metadata.get('format')}_{i}",
                text=text_chunk,
                metadata={**content.metadata, "chunk_index": i, "chunk_length": len(text_chunk)},
            ))
        return chunks


# =============================================================================
# EMBEDDING
# =============================================================================
class EmbeddingManager:
    """Genera gli embedding tramite un modello SentenceTransformer."""
    def __init__(self, model_name: str = EMBEDDING_MODEL_NAME):
        self.model = SentenceTransformer(model_name)

    def encode_text(self, texts: List[str], batch_size: int = BATCH_SIZE) -> np.ndarray:
        if not texts:
            return np.array([])
        return self.model.encode(texts, batch_size=batch_size)


# =============================================================================
# LLM
# =============================================================================
class LLM(ABC):
    @property
    def chat_model(self):
        """Accesso in sola lettura al modello chat di LangChain."""
        return self._chat


class LocalLLM(LLM):
    """Modello chat locale tramite HuggingFacePipeline e ChatHuggingFace."""
    def __init__(self, model_name: str = LOCAL_LLM_MODEL, device_map: str = DEVICE_MAP,
                 max_new_tokens: int = MAX_TOKENS):
        print(f"Caricamento modello locale '{model_name}' (verrà scaricato al primo avvio)...")
        pipeline_hf = HuggingFacePipeline.from_model_id(
            model_id=model_name,
            task="text-generation",
            device_map=device_map,
            pipeline_kwargs={
                "max_new_tokens": max_new_tokens,
                "max_length": None,
                "do_sample": False,
                "return_full_text": False,
            },
        )
        self._chat = ChatHuggingFace(llm=pipeline_hf)
        print("Modello locale pronto.\n")


class ApiLLM(LLM):
    """Modello chat remoto tramite endpoint compatibile OpenAI (Groq, OpenRouter, OpenAI...)."""
    def __init__(self, api_key: str):
        self._chat = ChatOpenAI(
            model=GROQ_MODEL,
            api_key=api_key,
            base_url=LLM_API_BASE_URL,
            reasoning_effort="low",
            temperature=0,
            max_retries=4,
            max_tokens=MAX_TOKENS,
        )


def get_llm() -> LLM:
    api_key = os.getenv("GROQ_API_KEY")
    if api_key:
        return ApiLLM(api_key)
    print("GROQ_API_KEY non impostata: uso il modello locale.")
    return LocalLLM()


def invoke_json(chain, inputs: Dict[str, Any], schema: type[BaseModel]) -> BaseModel:
    """Invoca una catena che termina con JsonOutputParser e valida il risultato.
    Solleva ValueError se il modello non restituisce un oggetto JSON (es. `null`)."""
    raw = chain.invoke(inputs)
    if not isinstance(raw, dict):
        raise ValueError(f"output LLM non è un oggetto JSON: {raw!r}")
    return schema.model_validate(raw)


# =============================================================================
# ARCHIVIO VETTORIALE (ChromaDB)
# =============================================================================
class VectorArchive:
    """Interfaccia verso ChromaDB per indicizzazione e recupero."""
    def __init__(self, collection_name: str = COLLECTION_NAME, persist_dir: str = VECTOR_FOLDER):
        self.client = chromadb.PersistentClient(path=persist_dir)
        # Ricreo la collection a ogni esecuzione: niente dati vecchi e niente
        # collection orfane che si accumulano nella cartella chroma_db
        try:
            self.client.delete_collection(collection_name)
        except Exception:
            pass
        self.collection = self.client.create_collection(
            name=collection_name, metadata={"hnsw:space": "cosine"}
        )
        self.total_chunks = 0

    def add_chunks(self, chunks: List[DocumentChunk], embeddings: np.ndarray) -> None:
        if not chunks:
            return
        if len(chunks) != len(embeddings):
            raise ValueError(f"Chunk ({len(chunks)}) ed embedding ({len(embeddings)}) non corrispondono")

        batch_size = 100
        for start in range(0, len(chunks), batch_size):
            batch_chunks = chunks[start:start + batch_size]
            batch_embeddings = embeddings[start:start + batch_size]
            self.collection.add(
                ids=[c.chunk_id for c in batch_chunks],
                documents=[c.text for c in batch_chunks],
                metadatas=[c.metadata for c in batch_chunks],
                embeddings=[e.tolist() for e in batch_embeddings],
            )
            self.total_chunks += len(batch_chunks)

    def search(self, query_embedding: np.ndarray, file_name: Optional[str] = None,
               top_k: int = TOP_K_PER_DOC_THEME) -> List[Document]:
        """Ricerca semantica, filtrando opzionalmente per singolo file.
        I risultati sono riordinati secondo la posizione nel documento."""
        results = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=top_k,
            where={"file_name": file_name} if file_name else None,
            include=["documents", "metadatas", "distances"],
        )
        documents = [
            Document(page_content=text, metadata=meta)
            for text, meta in zip(results["documents"][0], results["metadatas"][0])
        ] if results["ids"] and results["ids"][0] else []
        return sorted(documents, key=lambda d: d.metadata.get("chunk_index", 0))


# =============================================================================
# REPORT TEMATICO: recupero PER DOCUMENTO, poi aggregazione PER TEMA
# =============================================================================
class ThematicReporter:
    """Per ogni tema interroga ogni documento separatamente (così nessun file resta
    escluso perché un altro 'occupa' tutti i posti del top-k globale), scarta i
    documenti non pertinenti e poi aggrega in un memo per tema."""

    def __init__(self, llm: LLM, archive: VectorArchive, embedding_manager: EmbeddingManager):
        self._llm = llm
        self._archive = archive
        self._em = embedding_manager

    def summarize_theme(self, theme_name: str, theme_query: str, file_names: List[str]) -> Dict[str, str]:
        query_embedding = self._em.encode_text([theme_query])[0]
        summaries: Dict[str, str] = {}

        for fname in file_names:
            chunks = self._archive.search(query_embedding, file_name=fname, top_k=TOP_K_PER_DOC_THEME)
            if not chunks:
                continue
            text = "\n\n".join(c.page_content for c in chunks)
            response = self._llm.chat_model.invoke([
                HumanMessage(content=(
                    f"Tema: {theme_name} ({theme_query}).\n\n"
                    f"Estratti dal documento '{fname}':\n\"\"\"\n{text}\n\"\"\"\n\n"
                    "Riassumi in 3-5 frasi SOLO i punti di questo documento relativi al tema, "
                    "riportando numeri, date e responsabili esatti. "
                    f"Se gli estratti non contengono nulla di davvero pertinente al tema "
                    f"rispondi esclusivamente: {NOT_RELEVANT_TOKEN}"
                ))
            ])
            content = (response.content or "").strip()
            if content and NOT_RELEVANT_TOKEN not in content:
                summaries[fname] = content
        return summaries

    def build_final_memo(self, theme_name: str, theme_query: str, summaries: Dict[str, str]) -> str:
        if not summaries:
            return "Nessun documento rilevante trovato per questo tema."

        per_doc_section = "\n\n".join(f"### {fname}\n{s}" for fname, s in summaries.items())
        response = self._llm.chat_model.invoke([
            SystemMessage(content=(
                "Sei un assistente specializzato in report operativi. Ti vengono forniti "
                "riassunti divisi per documento: NON riscriverli. Produci solo due sezioni:\n"
                "## Sintesi tematica (elementi in comune e collegamenti tra i documenti)\n"
                "## Action item operativi (con responsabile e scadenza se indicati)\n"
                "Segnala esplicitamente eventuali numeri o impegni che non coincidono tra documenti. "
                "Se non ci sono elementi per una sezione, scrivi 'Nessuno rilevato'."
            )),
            HumanMessage(content=f"Tema: {theme_name} ({theme_query})\n\n{per_doc_section}"),
        ])
        return f"{per_doc_section}\n\n{response.content}"

    def build_report(self, file_names: List[str], report_path: Path) -> Dict[str, List[str]]:
        """Scrive il report una sezione alla volta. Restituisce, per ogni tema,
        i documenti effettivamente inclusi (usato dalla valutazione di copertura)."""
        report_path.write_text("", encoding="utf-8")
        coverage: Dict[str, List[str]] = {}

        for i, (theme_name, theme_query) in enumerate(THEMES.items()):
            print(f"      - Tema: {theme_name} ...")
            try:
                summaries = self.summarize_theme(theme_name, theme_query, file_names)
                memo = self.build_final_memo(theme_name, theme_query, summaries)
                coverage[theme_name] = list(summaries.keys())
            except Exception as e:
                memo = f"_Sezione non generata: {type(e).__name__}: {e}_"
                coverage[theme_name] = []

            print(f"        documenti inclusi: {len(coverage[theme_name])}/{len(file_names)}")
            separator = "\n\n---\n\n" if i > 0 else ""
            with report_path.open("a", encoding="utf-8") as f:
                f.write(f"{separator}# {theme_name}\n\n{memo}")
        return coverage


# =============================================================================
# ANALISI DEL SINGOLO DOCUMENTO (testo integrale, map-reduce se troppo lungo)
# =============================================================================
class DocumentAnalyzer:
    """Classificazione ed estrazione strutturata forzando l'LLM a rispondere in JSON."""

    def __init__(self, llm: LLM):
        self._parser = JsonOutputParser(pydantic_object=_LLMAnalysisSchema)
        self._window_splitter = RecursiveCharacterTextSplitter(
            chunk_size=MAX_CONTEXT_CHARS,
            chunk_overlap=min(1000, MAX_CONTEXT_CHARS // 10),
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        prompt = ChatPromptTemplate.from_messages([
            ("system",
             "Sei un analista di compliance e finanza aziendale. "
             "Rispondi ESCLUSIVAMENTE con un oggetto JSON valido (mai null) "
             "seguendo queste istruzioni:\n{format_instructions}"),
            ("human",
             "Analizza il documento '{file_name}'.\n"
             "Categorie ammesse per 'category': {categories}.\n"
             "In 'critical_issues' riporta: non conformità normative, scadenze a rischio, "
             "incongruenze numeriche interne al documento (verifica che totali, percentuali e "
             "differenze tornino), decisioni o azioni senza responsabile o senza seguito, "
             "rischi citati di passaggio ma rilevanti. Cita i numeri esatti.\n\n"
             "CONTENUTO:\n\"\"\"\n{context}\n\"\"\"\n"),
        ])
        self._chain = prompt | llm.chat_model | self._parser

    def _invoke(self, file_name: str, context: str) -> _LLMAnalysisSchema:
        return invoke_json(self._chain, {
            "file_name": file_name,
            "categories": ", ".join(f'"{c}"' for c in CATEGORIES),
            "context": context,
            "format_instructions": self._parser.get_format_instructions(),
        }, _LLMAnalysisSchema)

    def _analyze_long(self, file_name: str, text: str) -> Tuple[_LLMAnalysisSchema, int]:
        """Map-reduce per i documenti che superano MAX_CONTEXT_CHARS."""
        windows = self._window_splitter.split_text(text)
        partials = [
            self._invoke(f"{file_name} (parte {i + 1}/{len(windows)})", w)
            for i, w in enumerate(windows)
        ]
        merged_context = (
            "Queste sono le analisi parziali delle diverse parti dello STESSO documento. "
            "Uniscile in un'unica analisi coerente, senza perdere insight, importi, date "
            "o criticità ed eliminando i duplicati.\n\n"
            + "\n\n".join(p.model_dump_json() for p in partials)
        )
        return self._invoke(file_name, merged_context), len(windows)

    def analyze(self, document: Document) -> DocumentAnalysis:
        file_name = document.metadata["file_name"]
        format = document.metadata["format"]
        text = document.page_content

        try:
            if len(text) <= MAX_CONTEXT_CHARS:
                data, n_parts = self._invoke(file_name, text), 1
            else:
                data, n_parts = self._analyze_long(file_name, text)
        except Exception as e:
            # Qualsiasi errore (null, JSON non valido, schema non rispettato, errore API)
            print(f"      ! {file_name}: {type(e).__name__}: {e} -> revisione manuale")
            return DocumentAnalysis(file_name=file_name, format=format,
                                    category="Revisione manuale richiesta")

        category = data.category if data.category in CATEGORIES else "Revisione manuale richiesta"
        try:
            confidence = round(min(max(float(data.category_confidence), 0.0), 1.0), 2)
        except (TypeError, ValueError):
            confidence = 0.0

        return DocumentAnalysis(
            file_name=file_name,
            format=format,
            category=category,
            category_confidence=confidence,
            summary=data.summary,
            key_insights=data.key_insights,
            detected_dates=data.recorded_dates,
            detected_amounts=data.detected_amounts,
            detected_entities=data.detected_entities,
            critical_issues=data.critical_issues,
            recommendation=data.recommendation,
            number_of_parts_analyzed=n_parts,
        )


# =============================================================================
# VERIFICA INCROCIATA TRA DOCUMENTI
# =============================================================================
class CrossDocumentChecker:
    """Le anomalie più rilevanti per la compliance (numeri che non coincidono,
    delibere mai riprese, scadenze normative contro lo stato reale) si vedono solo
    confrontando documenti diversi: l'analisi del singolo file non può trovarle."""

    def __init__(self, llm: LLM):
        self._parser = JsonOutputParser(pydantic_object=_CrossCheckSchema)
        prompt = ChatPromptTemplate.from_messages([
            ("system",
             "Sei un internal auditor esperto di compliance e controllo di gestione. "
             "Rispondi ESCLUSIVAMENTE con un oggetto JSON valido seguendo queste istruzioni:\n"
             "{format_instructions}"),
            ("human",
             "Ti fornisco il materiale di TUTTI i documenti aziendali ({mode}). "
             "Confrontali tra loro e individua:\n"
             "1. incongruenze_numeriche: lo stesso indicatore (ricavi, costi, EBITDA, margini, "
             "percentuali, conteggi, importi) riportato con valori diversi in documenti diversi, "
             "oppure calcoli che non tornano;\n"
             "2. non_conformita: obblighi o scadenze normative/contrattuali confrontati con lo "
             "stato effettivo di avanzamento riportato altrove (considera la data dei documenti);\n"
             "3. delibere_senza_seguito: decisioni, delibere o azioni assegnate in un documento "
             "che non vengono riprese, eseguite o verificate nei documenti successivi;\n"
             "4. rischi_sottovalutati: rischi con impatto rilevante citati solo di sfuggita.\n"
             "Per ognuna indica i file coinvolti e cita il testo che la dimostra. "
             "Non inventare: riporta solo ciò che è supportato dal materiale.\n\n"
             "MATERIALE:\n{context}"),
        ])
        self._chain = prompt | llm.chat_model | self._parser

    def check(self, documents: List[Document], analyses: List[DocumentAnalysis]) -> List[Dict[str, Any]]:
        full_text = "\n\n".join(
            f"===== {d.metadata['file_name']} =====\n{d.page_content}" for d in documents
        )
        if len(full_text) <= MAX_CROSS_CONTEXT_CHARS:
            context, mode = full_text, "testi integrali"
        else:
            context = "\n\n".join(a.as_text() for a in analyses)
            mode = "analisi strutturate dei singoli documenti"
        print(f"      input: {mode} ({len(context):,} caratteri)")

        result = invoke_json(self._chain, {
            "context": context,
            "mode": mode,
            "format_instructions": self._parser.get_format_instructions(),
        }, _CrossCheckSchema)
        return [f.model_dump() for f in result.findings]


# =============================================================================
# VALUTAZIONE CONTRO LA CHIAVE (ground_truth.json)
# =============================================================================
class Evaluator:
    """Confronta l'output del sistema con la chiave di valutazione attesa.

    Formato di ground_truth.json:
    {
      "documents": {
        "<file>": {"category": "...", "expected_insights": ["...", ...]}
      },
      "anomalies": [{"id": "A1", "type": "...", "description": "...", "documents": ["..."]}],
      "expected_themes": {"<tema>": ["<file>", ...]}      # opzionale
    }
    Il confronto testuale usa l'LLM come giudice (lo stesso fatto può essere
    espresso con parole diverse), un'unica chiamata per documento.
    """

    def __init__(self, llm: LLM, ground_truth: Dict[str, Any]):
        self._gt = ground_truth
        self._parser = JsonOutputParser(pydantic_object=_JudgeSchema)
        prompt = ChatPromptTemplate.from_messages([
            ("system",
             "Sei un valutatore rigoroso. Rispondi ESCLUSIVAMENTE con un oggetto JSON valido "
             "seguendo queste istruzioni:\n{format_instructions}"),
            ("human",
             "OUTPUT DEL SISTEMA:\n\"\"\"\n{produced}\n\"\"\"\n\n"
             "ELEMENTI ATTESI:\n{expected}\n\n"
             "Per ogni elemento atteso indica found=true solo se l'output del sistema contiene "
             "la stessa informazione (anche con parole diverse, ma con numeri e fatti coerenti). "
             "Un accenno generico non basta. In evidence cita la parte dell'output che lo contiene."),
        ])
        self._chain = prompt | llm.chat_model | self._parser

    def _judge(self, produced: str, expected: Dict[str, str]) -> Dict[str, Dict[str, Any]]:
        if not expected:
            return {}
        expected_txt = "\n".join(f"[{k}] {v}" for k, v in expected.items())
        try:
            result = invoke_json(self._chain, {
                "produced": produced,
                "expected": expected_txt,
                "format_instructions": self._parser.get_format_instructions(),
            }, _JudgeSchema)
            judged = {r.id.strip("[]"): {"found": r.found, "evidence": r.evidence} for r in result.results}
        except Exception as e:
            print(f"      ! Giudice non riuscito: {e}")
            judged = {}
        # Un elemento che il giudice non ha restituito conta come non trovato
        return {k: judged.get(k, {"found": False, "evidence": ""}) for k in expected}

    @staticmethod
    def _pct(num: int, den: int) -> str:
        return f"{num}/{den} ({num / den:.0%})" if den else "n/d"

    def evaluate(self, analyses: List[DocumentAnalysis], cross_findings: List[Dict[str, Any]],
                 theme_coverage: Dict[str, List[str]]) -> Dict[str, Any]:
        by_file = {a.file_name: a for a in analyses}
        gt_docs: Dict[str, Any] = self._gt.get("documents", {})
        report: Dict[str, Any] = {"documents": {}, "anomalies": {}, "themes": {}}

        # 1) Categoria e insight per documento
        cat_ok = ins_found = ins_total = 0
        for fname, expected in gt_docs.items():
            analysis = by_file.get(fname)
            produced = analysis.as_text() if analysis else ""
            cat_match = bool(analysis) and analysis.category == expected.get("category")
            cat_ok += cat_match

            insights = {f"I{i + 1}": txt for i, txt in enumerate(expected.get("expected_insights", []))}
            judged = self._judge(produced, insights)
            found = sum(v["found"] for v in judged.values())
            ins_found += found
            ins_total += len(insights)

            report["documents"][fname] = {
                "expected_category": expected.get("category"),
                "predicted_category": analysis.category if analysis else None,
                "category_correct": cat_match,
                "insights": {k: {"expected": insights[k], **v} for k, v in judged.items()},
                "insight_recall": self._pct(found, len(insights)),
            }
            print(f"      - {fname:42s} categoria {'OK' if cat_match else 'NO'}, "
                  f"insight {self._pct(found, len(insights))}")

        # 2) Anomalie piantate: cercate sia nelle criticità dei singoli documenti
        #    sia nella verifica incrociata
        anomalies = {a["id"]: a["description"] for a in self._gt.get("anomalies", [])}
        produced_issues = "\n".join(
            [f"[{a.file_name}] {c}" for a in analyses for c in a.critical_issues]
            + [f"[CROSS: {', '.join(f.get('documents', []))}] {f.get('description', '')} "
               f"-- {f.get('evidence', '')}" for f in cross_findings]
        )
        judged_anom = self._judge(produced_issues, anomalies)
        anom_found = sum(v["found"] for v in judged_anom.values())
        report["anomalies"] = {k: {"expected": anomalies[k], **v} for k, v in judged_anom.items()}

        # 3) Copertura dei temi
        n_docs = len(analyses)
        expected_themes: Dict[str, List[str]] = self._gt.get("expected_themes", {})
        for theme, included in theme_coverage.items():
            entry = {"included": included, "coverage": self._pct(len(included), n_docs)}
            if theme in expected_themes:
                exp = expected_themes[theme]
                hit = [f for f in exp if f in included]
                entry["expected"] = exp
                entry["missing"] = [f for f in exp if f not in included]
                entry["expected_recall"] = self._pct(len(hit), len(exp))
            report["themes"][theme] = entry

        report["summary"] = {
            "category_accuracy": self._pct(cat_ok, len(gt_docs)),
            "insight_recall": self._pct(ins_found, ins_total),
            "anomaly_recall": self._pct(anom_found, len(anomalies)),
            "anomalies_missed": [k for k, v in judged_anom.items() if not v["found"]],
        }
        return report

    @staticmethod
    def to_markdown(report: Dict[str, Any]) -> str:
        s = report["summary"]
        lines = [
            "# Valutazione del sistema",
            "",
            "| Metrica | Risultato |",
            "|---|---|",
            f"| Accuratezza categoria | {s['category_accuracy']} |",
            f"| Recall insight attesi | {s['insight_recall']} |",
            f"| Recall anomalie piantate | {s['anomaly_recall']} |",
            "",
            "## Anomalie",
        ]
        for k, v in report["anomalies"].items():
            lines.append(f"- **{k}** {'✅' if v['found'] else '❌'} {v['expected']}")
        lines += ["", "## Copertura dei temi", "", "| Tema | Documenti inclusi | Attesi mancanti |", "|---|---|---|"]
        for theme, v in report["themes"].items():
            missing = ", ".join(v.get("missing", [])) or "-"
            lines.append(f"| {theme} | {v['coverage']} | {missing} |")
        lines += ["", "## Dettaglio per documento", "",
                  "| Documento | Categoria attesa | Categoria prevista | Insight |", "|---|---|---|---|"]
        for fname, v in report["documents"].items():
            lines.append(f"| {fname} | {v['expected_category']} | {v['predicted_category']} "
                         f"| {v['insight_recall']} |")
        return "\n".join(lines) + "\n"


# =============================================================================
# PIPELINE
# =============================================================================
class DocumentAnalysisPipeline:
    """Orchestra i componenti: ingestion, analisi, verifica incrociata, report, valutazione."""

    def __init__(self):
        self._format_manager = FormatManager()
        self._chunker = DocumentChunker()
        self._embedding_manager = EmbeddingManager()
        self._archive = VectorArchive(COLLECTION_NAME, VECTOR_FOLDER)
        self._llm = get_llm()
        self._analyzer = DocumentAnalyzer(self._llm)
        self._cross_checker = CrossDocumentChecker(self._llm)
        self._reporter = ThematicReporter(self._llm, self._archive, self._embedding_manager)

    # ---------- Fase 1: ingestion ----------
    def _ingest(self) -> List[Document]:
        print("Recupero dei documenti dalla cartella di destinazione...")
        file_paths = sorted(
            p for p in DATA_FOLDER.iterdir()
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
        )

        print("\nEstrazione, chunking e indicizzazione in ChromaDB...")
        documents: List[Document] = []
        for file_path in file_paths:
            try:
                document = self._format_manager.extract_document(file_path)
            except Exception as e:
                print(f"      ! {file_path.name}: estrazione fallita ({e}), file saltato")
                continue
            chunks = self._chunker.chunk_content(document)
            if not chunks:
                print(f"      - {file_path.name}: documento vuoto, saltato")
                continue
            embeddings = self._embedding_manager.encode_text([c.text for c in chunks])
            self._archive.add_chunks(chunks, embeddings)
            documents.append(document)
            print(f"      - {file_path.name}: {len(document.page_content):,} caratteri, "
                  f"{len(chunks)} chunk indicizzati")
        print(f"      Totale chunk nello store: {self._archive.total_chunks}")
        return documents

    # ---------- Fase 2: analisi per documento ----------
    def _analyze_documents(self, documents: List[Document], json_path: Path) -> List[DocumentAnalysis]:
        print("\nAnalisi dei singoli documenti (testo integrale)...")
        results: List[DocumentAnalysis] = []
        for document in documents:
            file_name = document.metadata["file_name"]
            print(f"      - Analisi di: {file_name} ...")
            try:
                res = self._analyzer.analyze(document)
            except Exception as e:
                print(f"      ! Errore su {file_name}: {type(e).__name__}: {e}")
                res = DocumentAnalysis(file_name=file_name, format=document.metadata["format"],
                                       category="Errore di elaborazione")
            results.append(res)
            save_json([asdict(r) for r in results], json_path)  # salvataggio dopo ogni documento

        print("\n--- Riepilogo ---")
        for res in results:
            print(f"  - {res.file_name:42s} -> {res.category:28s} (conf. {res.category_confidence}, "
                  f"criticità: {len(res.critical_issues)})")
        print(f"Risultati salvati in: {json_path}")
        return results

    # ---------- Fase 3: verifica incrociata ----------
    def _cross_check(self, documents: List[Document], analyses: List[DocumentAnalysis],
                     path: Path) -> List[Dict[str, Any]]:
        print("\nVerifica incrociata tra documenti...")
        try:
            findings = self._cross_checker.check(documents, analyses)
        except Exception as e:
            print(f"      ! Verifica incrociata non riuscita: {type(e).__name__}: {e}")
            findings = []
        save_json(findings, path)
        for f in findings:
            print(f"      - [{f.get('severity', '?')}] {f.get('type')}: {f.get('description')}")
        print(f"Anomalie trasversali salvate in: {path}")
        return findings

    # ---------- Fase 4: report tematico ----------
    def _thematic_report(self, documents: List[Document], path: Path) -> Dict[str, List[str]]:
        print("\nGenerazione del report tematico trasversale...")
        file_names = [d.metadata["file_name"] for d in documents]
        try:
            coverage = self._reporter.build_report(file_names, path)
            print(f"Report tematico salvato in: {path}")
        except Exception as e:
            print(f"! Report tematico interrotto: {type(e).__name__}: {e} "
                  f"(sezioni completate in {path})")
            coverage = {}
        return coverage

    # ---------- Fase 5: valutazione ----------
    def _evaluate(self, analyses, findings, coverage) -> Optional[Dict[str, Any]]:
        if not GROUND_TRUTH_PATH.exists():
            print(f"\n! {GROUND_TRUTH_PATH.name} non trovato: valutazione saltata.")
            return None
        print("\nValutazione contro la chiave attesa...")
        ground_truth = json.loads(GROUND_TRUTH_PATH.read_text(encoding="utf-8"))
        evaluator = Evaluator(self._llm, ground_truth)
        report = evaluator.evaluate(analyses, findings, coverage)
        save_json(report, OUTPUT_FOLDER / "evaluation.json")
        (OUTPUT_FOLDER / "evaluation.md").write_text(evaluator.to_markdown(report), encoding="utf-8")

        s = report["summary"]
        print("\n--- Valutazione ---")
        print(f"  Accuratezza categoria : {s['category_accuracy']}")
        print(f"  Recall insight attesi : {s['insight_recall']}")
        print(f"  Recall anomalie       : {s['anomaly_recall']}  (mancate: {s['anomalies_missed'] or '-'})")
        print(f"Dettaglio in: {OUTPUT_FOLDER / 'evaluation.md'}")
        return report

    def run(self) -> List[DocumentAnalysis]:
        OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

        documents = self._ingest()
        if not documents:
            print("Nessun documento da analizzare.")
            return []

        analyses = self._analyze_documents(documents, OUTPUT_FOLDER / "analysis_results.json")
        findings = self._cross_check(documents, analyses, OUTPUT_FOLDER / "cross_document_findings.json")
        coverage = self._thematic_report(documents, OUTPUT_FOLDER / "thematic_report.md")
        self._evaluate(analyses, findings, coverage)
        return analyses


def main() -> None:
    DocumentAnalysisPipeline().run()


if __name__ == "__main__":
    main()
