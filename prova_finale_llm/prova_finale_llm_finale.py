# Imports
import os
import json
import uuid
import numpy as np
import chromadb
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field, asdict
from abc import ABC, abstractmethod
from email import policy
from email.parser import BytesParser
from pathlib import Path
from langchain_core.documents import Document
from langchain_community.document_loaders import Docx2txtLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.messages import SystemMessage, HumanMessage
from sentence_transformers import SentenceTransformer
from langchain_core.prompts import ChatPromptTemplate
from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline
from langchain_core.output_parsers import JsonOutputParser
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

load_dotenv()

# Costanti
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
EMBEDDING_MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"
BATCH_SIZE = 32
TOP_K_RETRIEVAL = 8
MAX_TOKENS = 4096
DEVICE_MAP = "auto"
LOCAL_LLM_MODEL = "Qwen/Qwen2.5-7B-Instruct"
GROQ_MODEL = "openai/gpt-oss-120b"
LLM_API_BASE_URL= "https://api.groq.com/openai/v1"
BASE_FOLDER = Path(__file__).resolve().parent
VECTOR_FOLDER = "./chroma_db"
COLLECTION_NAME = "datatrust_documents"
DATA_FOLDER = BASE_FOLDER / "documenti_fittizi"
OUTPUT_FOLDER = BASE_FOLDER / "output"
SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".eml"}

# [MODIFICA 3] Budget di contesto per l'analisi del singolo documento: sotto questa soglia
# l'intero documento va al modello in una sola chiamata, sopra si usa un map-reduce.
MAX_CONTEXT_CHARS = 16000
# [MODIFICA 5] Chunk recuperati PER DOCUMENTO per ciascun tema (non più 8 chunk globali).
THEME_TOP_K_PER_FILE = 3
NO_RELEVANT_CONTENT = "NESSUN_CONTENUTO_RILEVANTE"
# [MODIFICA 7] Chiave di valutazione (ground truth) prodotta in fase di generazione dei documenti.
EVALUATION_KEY_PATH = BASE_FOLDER / "chiave_valutazione.json"
EVAL_SIMILARITY_THRESHOLD = 0.60   # usata solo se il giudice LLM fallisce
EVAL_CANDIDATES_FOR_JUDGE = 5

THEMES = {
    "compliance": "rischi di compliance, obblighi normativi, scadenze regolamentari",
    "financial_performance": "risultati finanziari, ricavi, margini, indicatori di performance",
    "strategic_directions": "decisioni strategiche, piani futuri, iniziative di investimento",
    "Governance":"struttura organizzativa, ruoli e responsabilità, processi decisionali, controlli interni, deleghe e poteri",
    "Relazioni con i clienti": "relazioni con i clienti, soddisfazione e reclami, fidelizzazione, contratti e accordi commerciali, feedback dal mercato"
}

CATEGORIES = [
    "Compliance",
    "Performance Finanziaria",
    "Strategia Aziendale",
    "Governance",
    "Relazioni con i clienti"
]


# Schemi e Dataclass
class _LLMAnalysisSchema(BaseModel):
    category: str = Field(description="Categoria del documento")
    category_confidence: float = Field(default=0.0, description="Valore numerico tra 0.0 e 1.0")
    summary: str = Field(default="", description="Riassunto in 2-3 frasi")
    key_insights: List[str] = Field(default_factory=list)
    recorded_dates: List[str] = Field(default_factory=list)
    detected_entities: List[str] = Field(default_factory=list)
    detected_amounts: List[str] = Field(default_factory=list, description="Importi con la voce a cui si riferiscono, es. 'Ricavi Q3: 4,2 M€'")
    # [MODIFICA 4] Descrizioni esplicite: il modello deve cercare le anomalie, non solo riassumere.
    critical_issues: List[str] = Field(
        default_factory=list,
        description=(
            "Anomalie e criticità: incongruenze numeriche (totali che non tornano, cifre diverse per la "
            "stessa voce), potenziali non conformità normative, decisioni senza seguito, rischi accennati "
            "anche di sfuggita. Ogni voce deve citare il dato o il passaggio che la giustifica."
        ),
    )
    # [MODIFICA 4] Decisioni/delibere: servono all'audit cross-documento per trovare quelle mai riprese.
    decisions: List[str] = Field(
        default_factory=list,
        description="Decisioni, delibere o impegni presi, con responsabile e scadenza se indicati",
    )
    recommendation: str = Field(default="")


# [MODIFICA 6] Schema per l'audit trasversale fra documenti.
class _CrossDocAnomaly(BaseModel):
    type: str = Field(description="incongruenza_numerica | non_conformita | delibera_senza_seguito | rischio_strategico | altro")
    description: str = Field(description="Descrizione dell'anomalia con i dati che la dimostrano")
    files: List[str] = Field(default_factory=list, description="File coinvolti")


class _CrossDocSchema(BaseModel):
    anomalies: List[_CrossDocAnomaly] = Field(default_factory=list)


# [MODIFICA 7] Schema per il giudice LLM usato in valutazione.
class _JudgeSchema(BaseModel):
    found: bool = Field(description="true se almeno un candidato descrive lo stesso elemento atteso")
    match_index: Optional[int] = Field(default=None, description="Indice del candidato corrispondente, null se nessuno")


@dataclass
class DocumentChunk:
    """Rappresentazione di un singolo chunk di testo"""
    chunk_id: str
    text: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    embedding: Optional[np.ndarray] = None


@dataclass
class DocumentAnalysis:
    """
    Contiene i risultati dell'analisi estratti per un singolo documento
    """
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
    decisions: List[str] = field(default_factory=list)          # [MODIFICA 4]
    recommendation: str = ""
    number_of_chunks_analyzed: int = 0
    number_of_chunks_total: int = 0                              # [MODIFICA 3] copertura misurabile
    error: str = ""                                              # [MODIFICA 1] motivo del fallback


# [MODIFICA 1] Normalizzazione dell'output del parser: tollera None, stringhe singole, liste sporche.
def _as_str_list(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value] if value.strip() else []
    if isinstance(value, (list, tuple)):
        return [str(v).strip() for v in value if v is not None and str(v).strip()]
    return [str(value)]


# [MODIFICA 2] Scrittura atomica: un crash a metà non lascia file corrotti.
def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _write_json(path: Path, data: Any) -> None:
    _atomic_write(path, json.dumps(data, ensure_ascii=False, indent=2))


# Estrattori
class Extractor(ABC):
    """Classe base astratta per la lettura dei documenti."""
    format: str  # Formato del documento

    @abstractmethod
    def extract(self, file_path: Path) -> List[Document]:
        """Metodo astratto per estrarre il contenuto in base al formato del file."""
        ...

    def _enrich_metadata(self, file_path: Path, documents: List[Document]) -> List[Document]:
        """Arricchisce i metadati del documento aggiungendo nome file e formato."""
        for doc in documents:
            doc.metadata["file_name"] = file_path.name
            doc.metadata["format"] = self.format
        return documents


class PDFExtractor(Extractor):
    """Estrae il contenuto di un file PDF tramite PyPDFLoader di LangChain."""
    format = "PDF"

    def extract(self, file_path: Path) -> List[Document]:
        documents = PyPDFLoader(str(file_path)).load()
        return self._enrich_metadata(file_path=file_path, documents=documents)


class EmailExtractor(Extractor):
    """Estrae il contenuto di un'email (.eml) tramite email.parser."""
    format = "email"

    def extract(self, file_path: Path) -> List[Document]:
        with open(file_path, 'rb') as file:
            parser = BytesParser(policy=policy.default)
            message = parser.parse(file)

        body = message.get_body()
        body_text = body.get_content() if body else ""

        headers = (
            f"Da: {message.get('From', '')}\n"
            f"A: {message.get('To', '')}\n"
            f"Oggetto: {message.get('Subject', '')}\n"
            f"Data: {message.get('Date', '')}\n\n"
        )

        document = Document(page_content=headers + body_text)
        return self._enrich_metadata(file_path=file_path, documents=[document])


class DocxExtractor(Extractor):
    """Estrae il contenuto di un documento Word tramite Docx2txtLoader di LangChain."""
    format = "docx"

    def extract(self, file_path: Path) -> List[Document]:
        documents = Docx2txtLoader(str(file_path)).load()
        return self._enrich_metadata(file_path=file_path, documents=documents)


class FormatManager:
    """Gestisce i formati di documento supportati (.docx, .pdf, .eml)."""
    def __init__(self):
        self.extractors: Dict[str, Extractor] = {
            ".eml": EmailExtractor(),
            ".pdf": PDFExtractor(),
            ".docx": DocxExtractor()
        }

    def extract_document(self, file_path: Path) -> Document:
        file_extension = file_path.suffix.lower()
        extractor = self.extractors.get(file_extension)

        if extractor is None:
            raise ValueError(f"Nessun estrattore disponibile per il formato: {file_path.suffix}")

        contents = extractor.extract(file_path=file_path)
        combined_text = "\n".join(p.page_content for p in contents).strip()
        metadata = {"file_name": file_path.name, "format": extractor.format}

        return Document(page_content=combined_text, metadata=metadata)


# --- CHUNKER ---
class DocumentChunker:
    """Sistema di suddivisione (chunking) dei documenti"""
    def __init__(self, chunk_size: int = CHUNK_SIZE, chunk_overlap: int = CHUNK_OVERLAP):
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""]
        )

    def chunk_content(self, content: Document) -> List[DocumentChunk]:
        """Divide il contenuto del documento in porzioni più piccole (chunks)."""
        chunks = []

        if not content.page_content.strip():
            return chunks

        text_chunks = self.text_splitter.split_text(content.page_content)
        for i, text_chunk in enumerate(text_chunks):
            chunk_id = f"{content.metadata.get('file_name')}_{content.metadata.get('format')}_{i}"
            chunk = DocumentChunk(
                chunk_id=chunk_id,
                text=text_chunk,
                metadata={
                    **content.metadata,
                    'chunk_index': i,
                    'chunk_length': len(text_chunk)
                }
            )
            chunks.append(chunk)
        return chunks


# --- SISTEMA DI EMBEDDING ---
class EmbeddingManager:
    """
    Gestisce la generazione di vettori (embeddings) tramite modelli pre-addestrati.\
    """
    def __init__(self, model_name: str = EMBEDDING_MODEL_NAME):
        self.model = SentenceTransformer(model_name)

    def encode_text(self, texts: List[str], batch_size: int = BATCH_SIZE) -> np.ndarray:
        """Genera gli embedding per i testi forniti in ingresso."""
        if not texts:
            return np.array([])

        return self.model.encode(
            texts,
            batch_size=batch_size
        )
class LLM(ABC):

    @property
    def chat_model(self):
        """Proprietà in sola lettura per accedere al modello Chat di LangChain."""
        return self._chat

# --- LLM Locale ---
class LocalLLM(LLM):
    """Espone un modello chat locale tramite HuggingFacePipeline e ChatHuggingFace."""

    def __init__(
        self,
        model_name: str = LOCAL_LLM_MODEL,
        device_map: str = DEVICE_MAP,
        max_new_tokens: int = MAX_TOKENS,
    ):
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


# --- LLM via API ---
class ApiLLM(LLM):
    """Espone un modello chat remoto tramite un endpoint compatibile OpenAI (Groq, OpenRouter, OpenAI...)."""

    def __init__(self, api_key):
        self._chat = ChatOpenAI(
            model=GROQ_MODEL,
            api_key=api_key,
            base_url=LLM_API_BASE_URL,
            reasoning_effort="low",
            temperature=0,
            max_retries=2,
            max_tokens=MAX_TOKENS
        )


def get_llm():
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        print(f"Chiave API mancante: imposta la variabile d'ambiente GROQ_API_KEY.")

    return ApiLLM(api_key) if api_key else LocalLLM()


# --- ARCHIVIO VETTORIALE CON CHROMADB ---
class VectorArchive:
    """Interfaccia verso il database vettoriale ChromaDB per la persistenza e il recupero."""
    def __init__(self, collection_name: str = COLLECTION_NAME, persist_dir: str = VECTOR_FOLDER):
        self.collection_name = collection_name
        self.client = chromadb.PersistentClient(path=persist_dir)

        # Crea una nuova collezione per la sessione corrente
        self.collection = self.client.create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )

        self.total_chunks = 0
        # [MODIFICA 3/5] Numero di chunk indicizzati per file: serve a recuperare per documento
        # e a misurare quanta parte di ciascun documento arriva al modello.
        self.chunks_per_file: Dict[str, int] = {}
        # [MODIFICA 5] Copertura del report tematico: tema -> file effettivamente inclusi.
        self.theme_coverage: Dict[str, List[str]] = {}

    def add_chunks(self, chunks: List[DocumentChunk], embeddings: np.ndarray):
        if chunks is None:
            return

        if len(chunks) != len(embeddings):
            raise ValueError(
                f"Il numero di chunk ({len(chunks)}) non corrisponde al numero di embedding ({len(embeddings)})"
            )

        batch_size = 100

        for batch_start in range(0, len(chunks), batch_size):
            batch_end = min(batch_start + batch_size, len(chunks))
            batch_chunks = chunks[batch_start:batch_end]
            batch_embeddings = embeddings[batch_start:batch_end]

            ids = [c.chunk_id for c in batch_chunks]
            documents = [c.text for c in batch_chunks]
            metadatas = [c.metadata for c in batch_chunks]
            embeddings_list = [e.tolist() for e in batch_embeddings]

            try:
                self.collection.add(
                    ids=ids,
                    documents=documents,
                    metadatas=metadatas,
                    embeddings=embeddings_list
                )
                self.total_chunks += len(batch_chunks)
                for c in batch_chunks:                                   # [MODIFICA 3/5]
                    fname = c.metadata.get("file_name", "doc")
                    self.chunks_per_file[fname] = self.chunks_per_file.get(fname, 0) + 1
            except Exception as e:
                print(f"Errore durante l'aggiunta del batch: {e}")

            print(f"Totale chunk indicizzati nello store: {self.total_chunks}")

    def search(self, query_embedding: np.ndarray, file_name: Optional[str] = None, top_k: int = TOP_K_RETRIEVAL) -> List[Document]:
        """Esegue una ricerca nel vector store, filtrando opzionalmente per singolo file."""
        where_filter = {"file_name": file_name} if file_name else None

        # [MODIFICA 8] n_results non può superare i chunk disponibili (evita warning/errori di Chroma).
        available = self.chunks_per_file.get(file_name, 0) if file_name else self.total_chunks
        n_results = min(top_k, available)
        if n_results <= 0:
            return []

        results = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=n_results,
            where=where_filter,
            include=['documents', 'metadatas', 'distances']
        )

        documents: List[Document] = []
        if results['ids'] and len(results['ids'][0]) > 0:
            for i in range(len(results['ids'][0])):
                documents.append(
                    Document(
                        page_content=results['documents'][0][i],
                        metadata={**results['metadatas'][0][i], "distance": results['distances'][0][i]}
                    )
                )
        return documents

    # [MODIFICA 3] Recupero COMPLETO dei chunk di un file, nell'ordine originale del documento.
    def get_file_chunks(self, file_name: str) -> List[Document]:
        results = self.collection.get(where={"file_name": file_name}, include=["documents", "metadatas"])
        pairs = list(zip(results.get("documents") or [], results.get("metadatas") or []))
        pairs.sort(key=lambda p: p[1].get("chunk_index", 0))
        return [Document(page_content=text, metadata=meta) for text, meta in pairs]

    def summarize_theme(self,llm, embedding_manager: EmbeddingManager, theme_query: str, top_k: int = THEME_TOP_K_PER_FILE) -> Dict[str, str]:
        """
        [MODIFICA 5] Recupera i chunk più rilevanti per il tema DENTRO CIASCUN documento
        (retrieval per documento) e poi aggrega per tema. Prima: una sola query globale da 8 chunk
        su 85, che copriva 3-6 documenti su 10 e lasciava fuori ad esempio il thread di reclamo.
        """
        query_embedding = embedding_manager.encode_text([theme_query])[0]

        summaries = {}
        for fname in self.chunks_per_file:
            results = self.search(query_embedding, file_name=fname, top_k=top_k)
            if not results:
                continue
            combined_text = "\n\n".join(doc.page_content for doc in results)
            try:
                response = llm.chat_model.invoke([
                    HumanMessage(content=(
                        f"Riassumi in 3-5 frasi i punti chiave relativi al tema '{theme_query}' "
                        f"nel seguente testo, riportando cifre, date e soggetti coinvolti. "
                        f"Se il testo non contiene nulla di pertinente al tema, rispondi esattamente "
                        f"'{NO_RELEVANT_CONTENT}'.\n\n{combined_text}"
                    ))
                ])
            except Exception as e:
                print(f"        ! Errore LLM su {fname} (tema '{theme_query[:30]}...'): {e}")
                continue
            content = (response.content or "").strip()
            # Il filtro di pertinenza lo fa il modello, non una soglia di similarità fissa.
            if not content or NO_RELEVANT_CONTENT in content:
                continue
            summaries[fname] = content
        return summaries

    def build_thematic_report(self,llm, embedding_manager: EmbeddingManager,
                              output_path: Optional[Path] = None) -> str:
        sections = []
        total_files = len(self.chunks_per_file)
        for theme_key, theme_query in THEMES.items():
            print(f"      - Tema: {theme_key}")
            summaries = self.summarize_theme(llm, embedding_manager, theme_query)
            self.theme_coverage[theme_key] = list(summaries.keys())            # [MODIFICA 5]
            memo = self.build_final_memo(llm, theme_query, summaries)
            coverage_line = f"_Copertura: {len(summaries)}/{total_files} documenti_"
            sections.append(f"# {theme_key.replace('_', ' ').title()}\n\n{coverage_line}\n\n{memo}")
            # [MODIFICA 2] Salvataggio progressivo: ogni sezione completata è già su disco.
            if output_path is not None:
                _atomic_write(output_path, "\n\n---\n\n".join(sections))
        return "\n\n---\n\n".join(sections)

    def build_final_memo(self,llm , query: str, summaries: Dict[str, str]) -> str:
        if not summaries:
            return "Nessun documento rilevante trovato per la query richiesta."

        per_doc_section = "\n\n".join(f"### {fname}\n{summary}" for fname, summary in summaries.items())

        messages = [
            SystemMessage(content=(
                "Sei un assistente specializzato in report operativi. Ti vengono forniti "
                "riassunti divisi per documento: NON modificarli. "
                "In coda ad essi, aggiungi due sezioni finali:\n"
                "## Sintesi tematica (in comune tra i documenti)\n"
                "## Action item operativi\n"
                "Se non ci sono elementi per una sezione, scrivi 'Nessuno rilevato'."
            )),
            HumanMessage(content=f"Argomento: {query}\n\nRiassunti per documento:\n\n{per_doc_section}"),
        ]
        try:
            response = llm.chat_model.invoke(messages)
            tail = response.content
        except Exception as e:
            tail = f"_Sintesi non generata: {e}_"

        return f"{per_doc_section}\n\n{tail}"


class DocumentAnalyzer:
    """Esegue l'estrazione dei metadati e la classificazione forzando l'LLM a rispondere in formato JSON."""

    # [MODIFICA 3] La query di recupero non serve più: l'analisi usa tutti i chunk del documento.

    def __init__(self,llm , archive: VectorArchive, embedding_manager: EmbeddingManager):
        self._archive = archive
        self._embedding_manager = embedding_manager
        self._llm = llm
        self._parser = JsonOutputParser(pydantic_object=_LLMAnalysisSchema)

        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "Sei un analista di compliance e finanza aziendale. "
                    "Rispondi ESCLUSIVAMENTE con un oggetto JSON valido (mai null) seguendo queste istruzioni:\n"
                    "{format_instructions}",
                ),
                (
                    "human",
                    # [MODIFICA 4] Checklist esplicita delle anomalie da cercare.
                    "Analizza il documento '{file_name}'.\n"
                    "Categorie ammesse per 'category': {categories}.\n\n"
                    "Oltre al riassunto, cerca attivamente e riporta in 'critical_issues':\n"
                    "1. Incongruenze numeriche: somme o totali che non tornano, percentuali incoerenti "
                    "con i valori assoluti, la stessa voce riportata con cifre diverse.\n"
                    "2. Potenziali non conformità: obblighi normativi disattesi, scadenze superate o "
                    "a rischio, controlli mancanti.\n"
                    "3. Decisioni o delibere prese senza responsabile, scadenza o seguito.\n"
                    "4. Rischi strategici accennati anche di sfuggita o in una sola frase.\n"
                    "Ricalcola tu i totali quando il documento riporta più voci e un totale. "
                    "Se non trovi nulla lascia la lista vuota, non inventare.\n\n"
                    "CONTENUTO DEL DOCUMENTO:\n\"\"\"\n{context}\n\"\"\"\n",
                ),
            ]
        )
        self._chain = prompt | llm.chat_model | self._parser

    # [MODIFICA 3] Map step per documenti oltre il budget di contesto: estrae i fatti da ogni
    # blocco di chunk, così nessuna parte del documento resta fuori dall'analisi finale.
    def _condense(self, file_name: str, chunks: List[Document]) -> str:
        groups: List[List[str]] = [[]]
        size = 0
        for c in chunks:
            if size + len(c.page_content) > MAX_CONTEXT_CHARS and groups[-1]:
                groups.append([])
                size = 0
            groups[-1].append(c.page_content)
            size += len(c.page_content)

        notes = []
        for i, group in enumerate(groups, start=1):
            text = "\n\n".join(group)
            response = self._llm.chat_model.invoke([
                HumanMessage(content=(
                    f"Parte {i}/{len(groups)} del documento '{file_name}'. Estrai in elenco puntato, "
                    "senza omettere nulla di rilevante: tutti gli importi con la voce a cui si riferiscono, "
                    "date e scadenze, soggetti, decisioni/delibere, obblighi normativi, rischi e ogni "
                    f"dato che potrebbe risultare incoerente.\n\n{text}"
                ))
            ])
            notes.append(f"[Parte {i}]\n{response.content}")
        return "\n\n".join(notes)

    def analyze(self, file_name: str, format: str) -> DocumentAnalysis:
        chunks = self._archive.get_file_chunks(file_name)
        total = self._archive.chunks_per_file.get(file_name, len(chunks))

        # [MODIFICA 1] Tutto ciò che può fallire (chiamata, parsing, validazione) sta nel try.
        try:
            full_text = "\n\n".join(c.page_content for c in chunks)
            context = full_text if len(full_text) <= MAX_CONTEXT_CHARS else self._condense(file_name, chunks)

            data = self._chain.invoke(
                {
                    "file_name": file_name,
                    "categories": ", ".join(f'"{c}"' for c in CATEGORIES),
                    "context": context,
                    "format_instructions": self._parser.get_format_instructions(),
                }
            )
            # JsonOutputParser restituisce None (non solleva) se il modello emette `null`,
            # e può restituire una lista: entrambi sono parsing "riusciti" ma inutilizzabili.
            if not isinstance(data, dict):
                raise ValueError(f"Output del modello non valido: atteso oggetto JSON, ricevuto {type(data).__name__}")

            category = data.get("category") or "Non classificato"
            if category not in CATEGORIES:
                category = "Revisione manuale richiesta"

            try:
                confidence = round(float(data.get("category_confidence") or 0.0), 2)
            except (TypeError, ValueError):
                confidence = 0.0

            return DocumentAnalysis(
                file_name=file_name,
                format=format,
                category=category,
                category_confidence=confidence,
                summary=str(data.get("summary") or ""),
                key_insights=_as_str_list(data.get("key_insights")),
                detected_dates=_as_str_list(data.get("recorded_dates")),
                detected_amounts=_as_str_list(data.get("detected_amounts")),
                detected_entities=_as_str_list(data.get("detected_entities")),
                critical_issues=_as_str_list(data.get("critical_issues")),
                decisions=_as_str_list(data.get("decisions")),
                recommendation=str(data.get("recommendation") or ""),
                number_of_chunks_analyzed=len(chunks),
                number_of_chunks_total=total,
            )
        except Exception as e:
            # Fallback se il modello LLM non rispetta la struttura JSON richiesta
            return DocumentAnalysis(
                file_name=file_name,
                format=format,
                category="Revisione manuale richiesta",
                number_of_chunks_analyzed=len(chunks),
                number_of_chunks_total=total,
                error=f"{type(e).__name__}: {e}",
            )


# [MODIFICA 6] Audit trasversale: alcune anomalie (cifra diversa per la stessa voce in due file,
# delibera mai ripresa nei documenti successivi) NON sono visibili analizzando un file alla volta.
class CrossDocumentAuditor:
    def __init__(self, llm):
        self._parser = JsonOutputParser(pydantic_object=_CrossDocSchema)
        prompt = ChatPromptTemplate.from_messages([
            ("system",
             "Sei un auditor interno. Rispondi ESCLUSIVAMENTE con un oggetto JSON valido "
             "seguendo queste istruzioni:\n{format_instructions}"),
            ("human",
             "Di seguito le schede di analisi di tutti i documenti aziendali. Confrontale fra loro e "
             "individua le anomalie che emergono solo dal confronto:\n"
             "- stessa voce (ricavi, costi, scadenze, importi contrattuali) riportata con valori diversi;\n"
             "- decisioni o delibere prese in un documento e mai riprese, eseguite o verificate negli altri;\n"
             "- obblighi o scadenze normative citati in un documento e ignorati in quelli operativi;\n"
             "- rischi strategici accennati in un documento e assenti dai piani o dalle azioni.\n"
             "Riporta solo anomalie supportate dai dati delle schede, citando i file.\n\n{digest}"),
        ])
        self._chain = prompt | llm.chat_model | self._parser

    @staticmethod
    def _digest(results: List[DocumentAnalysis]) -> str:
        blocks = []
        for r in results:
            if r.error:
                continue
            blocks.append(
                f"## {r.file_name} ({r.category})\n"
                f"Riassunto: {r.summary}\n"
                f"Importi: {'; '.join(r.detected_amounts) or '-'}\n"
                f"Date: {'; '.join(r.detected_dates) or '-'}\n"
                f"Decisioni: {'; '.join(r.decisions) or '-'}\n"
                f"Insight: {'; '.join(r.key_insights) or '-'}\n"
                f"Criticità: {'; '.join(r.critical_issues) or '-'}"
            )
        return "\n\n".join(blocks)

    def audit(self, results: List[DocumentAnalysis]) -> List[Dict[str, Any]]:
        digest = self._digest(results)
        if not digest:
            return []
        try:
            data = self._chain.invoke({
                "digest": digest,
                "format_instructions": self._parser.get_format_instructions(),
            })
        except Exception as e:
            print(f"      ! Audit cross-documento non riuscito: {e}")
            return []
        if not isinstance(data, dict):
            return []
        anomalies = []
        for a in data.get("anomalies") or []:
            if isinstance(a, dict) and a.get("description"):
                anomalies.append({
                    "type": str(a.get("type") or "altro"),
                    "description": str(a["description"]),
                    "files": _as_str_list(a.get("files")),
                })
        return anomalies


# [MODIFICA 7] Validazione contro la chiave di valutazione: chiude il cerchio fra atteso e prodotto.
class Evaluator:
    """
    Confronta l'output della pipeline con la chiave di valutazione (formato in MODIFICHE.md).
    Per ogni elemento atteso: shortlist dei candidati via similarità di embedding, poi un giudice
    LLM decide se uno dei candidati descrive lo stesso elemento. Se il giudice fallisce si usa
    la soglia di similarità.
    """

    def __init__(self, llm, embedding_manager: EmbeddingManager, key_path: Path = EVALUATION_KEY_PATH):
        self._embedding_manager = embedding_manager
        self.key = json.loads(key_path.read_text(encoding="utf-8"))
        self._parser = JsonOutputParser(pydantic_object=_JudgeSchema)
        prompt = ChatPromptTemplate.from_messages([
            ("system",
             "Sei un valutatore rigoroso. Rispondi ESCLUSIVAMENTE con un oggetto JSON valido "
             "seguendo queste istruzioni:\n{format_instructions}"),
            ("human",
             "Elemento atteso:\n\"{expected}\"\n\nCandidati prodotti dal sistema:\n{candidates}\n\n"
             "Uno dei candidati descrive lo STESSO fatto o la STESSA anomalia (anche con parole diverse)? "
             "Una menzione generica dello stesso argomento non basta: deve essere colto il punto specifico."),
        ])
        self._judge = prompt | llm.chat_model | self._parser

    def _is_covered(self, expected: str, candidates: List[str]) -> Dict[str, Any]:
        candidates = [c for c in candidates if c and c.strip()]
        if not candidates:
            return {"found": False, "match": None, "similarity": 0.0, "method": "nessun candidato"}

        vectors = self._embedding_manager.encode_text([expected] + candidates)
        vectors = vectors / (np.linalg.norm(vectors, axis=1, keepdims=True) + 1e-12)
        sims = vectors[1:] @ vectors[0]
        order = np.argsort(-sims)[:EVAL_CANDIDATES_FOR_JUDGE]
        shortlist = [candidates[i] for i in order]
        best_sim = float(sims[order[0]])

        try:
            verdict = self._judge.invoke({
                "expected": expected,
                "candidates": "\n".join(f"[{i}] {c}" for i, c in enumerate(shortlist)),
                "format_instructions": self._parser.get_format_instructions(),
            })
            if not isinstance(verdict, dict):
                raise ValueError("verdetto non valido")
            found = bool(verdict.get("found"))
            idx = verdict.get("match_index")
            match = shortlist[idx] if found and isinstance(idx, int) and 0 <= idx < len(shortlist) else None
            return {"found": found, "match": match, "similarity": round(best_sim, 3), "method": "llm_judge"}
        except Exception:
            found = best_sim >= EVAL_SIMILARITY_THRESHOLD
            return {"found": found, "match": shortlist[0] if found else None,
                    "similarity": round(best_sim, 3), "method": "embedding_threshold"}

    def evaluate(self, results: List[DocumentAnalysis], cross_doc: List[Dict[str, Any]],
                 theme_coverage: Dict[str, List[str]]) -> Dict[str, Any]:
        by_file = {r.file_name: r for r in results}
        expected_docs: Dict[str, Any] = self.key.get("documents", {})

        # 1. Categoria
        cat_details, correct = [], 0
        for fname, exp in expected_docs.items():
            r = by_file.get(fname)
            predicted = r.category if r else "(non analizzato)"
            ok = predicted == exp.get("expected_category")
            correct += ok
            cat_details.append({"file": fname, "expected": exp.get("expected_category"),
                                "predicted": predicted, "correct": ok})

        # 2. Insight attesi per documento
        ins_details, ins_found, ins_total = [], 0, 0
        for fname, exp in expected_docs.items():
            r = by_file.get(fname)
            candidates = (r.key_insights + r.critical_issues + r.decisions + [r.summary]) if r else []
            for insight in exp.get("expected_insights", []):
                res = self._is_covered(insight, candidates)
                ins_total += 1
                ins_found += res["found"]
                ins_details.append({"file": fname, "expected": insight, **res})

        # 3. Anomalie piantate
        cross_texts = [f"{a['description']} (file: {', '.join(a['files'])})" for a in cross_doc]
        an_details, an_found = [], 0
        anomalies = self.key.get("anomalies", [])
        for anomaly in anomalies:
            files = anomaly.get("files") or list(by_file.keys())
            candidates = [issue for f in files if f in by_file for issue in by_file[f].critical_issues]
            candidates += cross_texts
            res = self._is_covered(anomaly["description"], candidates)
            an_found += res["found"]
            an_details.append({"id": anomaly.get("id"), "type": anomaly.get("type"),
                               "expected": anomaly["description"], **res})

        # 4. Copertura del report tematico
        all_files = list(by_file.keys())
        covered = {f for files in theme_coverage.values() for f in files}

        def ratio(a, b):
            return round(a / b, 3) if b else None

        return {
            "category_accuracy": ratio(correct, len(expected_docs)),
            "insight_recall": ratio(ins_found, ins_total),
            "anomaly_recall": ratio(an_found, len(anomalies)),
            "reported_issues_total": sum(len(r.critical_issues) for r in results) + len(cross_doc),
            "failed_analyses": [r.file_name for r in results if r.error],
            "document_coverage": {r.file_name: f"{r.number_of_chunks_analyzed}/{r.number_of_chunks_total}" for r in results},
            "theme_coverage": {t: f"{len(f)}/{len(all_files)}" for t, f in theme_coverage.items()},
            "files_never_in_thematic_report": sorted(set(all_files) - covered),
            "details": {"categories": cat_details, "insights": ins_details, "anomalies": an_details},
        }


# PIPELINE
class DocumentAnalysisPipeline:
    """Orchestra tutti i componenti ed esegue l'analisi sequenziale sui documenti."""
    def __init__(self):
        self._format_manager = FormatManager()
        self._chunker = DocumentChunker()
        self._embedding_manager = EmbeddingManager()
        collection_name = f"{COLLECTION_NAME}_{uuid.uuid4().hex[:8]}"
        self._archive = VectorArchive(collection_name, VECTOR_FOLDER)
        self._llm = get_llm()
        self._analyzer = DocumentAnalyzer(self._llm,self._archive, self._embedding_manager)
        self._auditor = CrossDocumentAuditor(self._llm)                          # [MODIFICA 6]

    def run(self) -> List[DocumentAnalysis]:
        OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)                       # [MODIFICA 2] subito, non alla fine
        json_path = OUTPUT_FOLDER / "analysis_results.json"
        report_path = OUTPUT_FOLDER / "thematic_report.md"
        cross_path = OUTPUT_FOLDER / "cross_document_anomalies.json"
        eval_path = OUTPUT_FOLDER / "evaluation_report.json"

        print("Recupero dei documenti dalla cartella di destinazione...")
        file_paths = sorted(
            p for p in DATA_FOLDER.iterdir()
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
        )

        print("\nEstrazione, chunking e indicizzazione in ChromaDB...")
        original_documents = []
        for file_path in file_paths:
            # [MODIFICA 2] Un file illeggibile non ferma l'intera pipeline.
            try:
                document = self._format_manager.extract_document(file_path)
            except Exception as e:
                print(f"      - {file_path.name}: estrazione fallita ({e}), file saltato")
                continue
            chunks = self._chunker.chunk_content(document)
            if not chunks:
                print(f"      - {file_path.name}: nessun chunk generato (documento vuoto), indicizzazione saltata")
                continue
            original_documents.append(document)
            text_chunks = [c.text for c in chunks]
            embeddings = self._embedding_manager.encode_text(text_chunks)
            self._archive.add_chunks(chunks, embeddings)
            print(f"      - {file_path.name}: {len(chunks)} chunk indicizzati")

        print("\nAnalisi dei documenti in corso (documento completo + LLM)...")
        results = []
        for document in original_documents:
            file_name = document.metadata["file_name"]
            format = document.metadata["format"]
            print(f"      - Analisi di: {file_name} ...")
            res = self._analyzer.analyze(file_name, format)
            if res.error:
                print(f"        ! Fallback su {file_name}: {res.error}")
            results.append(res)
            # [MODIFICA 2] Salvataggio incrementale dopo ogni documento.
            _write_json(json_path, [asdict(r) for r in results])

        print("\n--- Riepilogo ---")
        for res in results:
            print(f"  - {res.file_name:35s} -> {res.category:28s} (conf. {res.category_confidence}, "
                  f"chunk {res.number_of_chunks_analyzed}/{res.number_of_chunks_total}, "
                  f"criticità {len(res.critical_issues)})")
        print(f"Risultati dell'analisi salvati in: {json_path}")

        # [MODIFICA 6] Audit trasversale fra documenti.
        print("\nAudit cross-documento (incongruenze e delibere senza seguito)...")
        cross_doc = self._auditor.audit(results)
        _write_json(cross_path, cross_doc)
        for a in cross_doc:
            print(f"  - [{a['type']}] {a['description']} ({', '.join(a['files'])})")
        print(f"Anomalie cross-documento salvate in: {cross_path}")

        print("\nGenerazione del report tematico trasversale...")
        thematic_report = self._archive.build_thematic_report(
            self._llm,
            self._embedding_manager,
            output_path=report_path,                                          # [MODIFICA 2]
        )
        if cross_doc:
            thematic_report += "\n\n---\n\n# Anomalie Cross-Documento\n\n" + "\n".join(
                f"- **{a['type']}**: {a['description']} _(file: {', '.join(a['files'])})_" for a in cross_doc
            )
            _atomic_write(report_path, thematic_report)
        print("\n--- Report Tematico ---")
        print(thematic_report)
        print(f"\nReport tematico salvato in: {report_path}")

        # [MODIFICA 7] Validazione contro la chiave di valutazione.
        if EVALUATION_KEY_PATH.exists():
            print("\nValutazione contro la chiave attesa...")
            evaluator = Evaluator(self._llm, self._embedding_manager, EVALUATION_KEY_PATH)
            metrics = evaluator.evaluate(results, cross_doc, self._archive.theme_coverage)
            _write_json(eval_path, metrics)
            print(f"  Accuratezza categoria : {metrics['category_accuracy']}")
            print(f"  Recall insight attesi : {metrics['insight_recall']}")
            print(f"  Recall anomalie       : {metrics['anomaly_recall']}")
            print(f"  Copertura temi        : {metrics['theme_coverage']}")
            print(f"  Mai nel report tematico: {metrics['files_never_in_thematic_report'] or 'nessuno'}")
            for d in metrics["details"]["anomalies"]:
                mark = "OK " if d["found"] else "NO "
                print(f"    {mark}[{d.get('id')}] {d['expected'][:90]}")
            print(f"Valutazione salvata in: {eval_path}")
        else:
            print(f"\nChiave di valutazione non trovata ({EVALUATION_KEY_PATH.name}): validazione saltata.")

        return results


def main() -> None:
    DocumentAnalysisPipeline().run()


if __name__ == "__main__":
    main()