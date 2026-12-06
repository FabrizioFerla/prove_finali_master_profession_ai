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
TOP_K_PER_DOC_THEME = 4   # chunk recuperati per ciascun documento, per ogni tema
NOT_RELEVANT = "NON_PERTINENTE"
MAX_TOKENS = 4096
MAX_CONTEXT_CHARS = 60_000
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
    detected_amounts: List[str] = Field(
        default_factory=list,
        description="Importi e percentuali CON il loro significato, es. 'EBITDA Q2 2026: 1,58 mln €'")
    critical_issues: List[str] = Field(
        default_factory=list,
        description="Non conformità normative, scadenze a rischio, incongruenze numeriche, "
                    "decisioni senza seguito, rischi citati di passaggio ma rilevanti")
    recommendation: str = Field(default="")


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
    recommendation: str = ""
    number_of_chunks_analyzed: int = 0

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

    def add_chunks(self, chunks: List[DocumentChunk], embeddings: np.ndarray):
        if not chunks:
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
            except Exception as e:
                print(f"Errore durante l'aggiunta del batch: {e}")

            print(f"Totale chunk indicizzati nello store: {self.total_chunks}")

    def search(self, query_embedding: np.ndarray, file_name: Optional[str] = None, top_k: int = TOP_K_RETRIEVAL) -> List[Document]:
        """Esegue una ricerca nel vector store, filtrando opzionalmente per singolo file."""
        where_filter = {"file_name": file_name} if file_name else None

        results = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=top_k,
            where=where_filter,
            include=['documents', 'metadatas', 'distances']
        )

        documents: List[Document] = []
        if results['ids'] and len(results['ids'][0]) > 0:
            for i in range(len(results['ids'][0])):
                documents.append(
                    Document(
                        page_content=results['documents'][0][i],
                        metadata=results['metadatas'][0][i]
                    )
                )
        return documents

    def summarize_theme(self, llm, embedding_manager: EmbeddingManager, theme_query: str,
                        file_names: List[str], top_k_per_doc: int = TOP_K_PER_DOC_THEME) -> Dict[str, str]:
        """
        Recupera i chunk più rilevanti per il tema DOCUMENTO PER DOCUMENTO (filtro su file_name),
        così nessun file resta escluso perché altri occupano tutti i posti del top-k globale.
        I documenti non pertinenti al tema vengono scartati dal modello.
        """
        query_embedding = embedding_manager.encode_text([theme_query])[0]

        summaries = {}
        for fname in file_names:
            results = self.search(query_embedding, file_name=fname, top_k=top_k_per_doc)
            if not results:
                continue
            combined_text = "\n\n".join(doc.page_content for doc in results)
            response = llm.chat_model.invoke([
                HumanMessage(content=(
                    f"Riassumi in 3-5 frasi i punti chiave relativi al tema '{theme_query}' "
                    f"nel seguente testo tratto dal documento '{fname}', riportando numeri e date esatti. "
                    f"Se il testo non contiene nulla di pertinente al tema rispondi solo: {NOT_RELEVANT}"
                    f"\n\n{combined_text}"
                ))
            ])
            if NOT_RELEVANT not in response.content:
                summaries[fname] = response.content
        return summaries

    def build_thematic_report(self, llm, embedding_manager: EmbeddingManager, report_path: Path,
                              file_names: List[str]) -> Dict[str, List[str]]:
        """Genera il report una sezione alla volta e la aggiunge al file appena è pronta.
        Restituisce, per ogni tema, i documenti inclusi (serve alla valutazione della copertura)."""
        report_path.write_text("", encoding="utf-8")  # svuoto il file di una run precedente
        coverage: Dict[str, List[str]] = {}

        for i, (theme_key, theme_query) in enumerate(THEMES.items()):
            title = theme_key.replace("_", " ").title()
            print(f"      - Tema: {title} ...")
            try:
                summaries = self.summarize_theme(llm, embedding_manager, theme_query, file_names)
                memo = self.build_final_memo(llm, theme_query, summaries)
                coverage[title] = list(summaries.keys())
            except Exception as e:
                memo = f"_Sezione non generata: {type(e).__name__}: {e}_"
                coverage[title] = []
            print(f"        documenti inclusi: {len(coverage[title])}/{len(file_names)}")

            section = f"# {title}\n\n{memo}"
            separator = "\n\n---\n\n" if i > 0 else ""
            with report_path.open("a", encoding="utf-8") as f:
                f.write(separator + section)
            print(section)
        return coverage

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
        response = llm.chat_model.invoke(messages)

        return f"{per_doc_section}\n\n{response.content}"


class DocumentAnalyzer:
    """Esegue l'estrazione dei metadati e la classificazione forzando l'LLM a rispondere in formato JSON."""

    _RECOVERY_QUERY = (
        "categoria del documento, importi, date, rischi, non conformità, "
        "criticità, decisioni e raccomandazioni"
    )

    def __init__(self,llm , archive: VectorArchive, embedding_manager: EmbeddingManager):
        self._archive = archive
        self._embedding_manager = embedding_manager
        self._parser = JsonOutputParser(pydantic_object=_LLMAnalysisSchema)

        self._window_splitter = RecursiveCharacterTextSplitter(
            chunk_size=MAX_CONTEXT_CHARS,
            chunk_overlap=1000,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "Sei un analista di compliance e finanza aziendale. "
                    "Rispondi ESCLUSIVAMENTE con un oggetto JSON valido (mai null) "
                    "seguendo queste istruzioni:\n{format_instructions}",
                ),
                (
                    "human",
                    "Analizza il documento '{file_name}'.\n"
                    "Categorie ammesse per 'category': {categories}.\n"
                    "In 'critical_issues' riporta: non conformità normative, scadenze a rischio, "
                    "incongruenze numeriche interne al documento, decisioni o azioni senza seguito, "
                    "rischi citati di passaggio ma rilevanti. Cita i numeri esatti.\n\n"
                    "CONTENUTO:\n\"\"\"\n{context}\n\"\"\"\n",
                ),
            ]
        )
        self._chain = prompt | llm.chat_model | self._parser
        self._llm = llm

    # ---------- verifica incrociata ----------
    def cross_check(self, results: List[DocumentAnalysis]) -> List[Dict[str, Any]]:
        """
        Le anomalie più rilevanti (numeri che non coincidono tra documenti, scadenze
        normative contro lo stato reale, delibere mai riprese) si vedono solo confrontando
        i documenti tra loro: l'analisi del singolo file non può trovarle.
        Qui il modello riceve le analisi strutturate di TUTTI i documenti insieme.
        """
        material = "\n\n".join(
            f"===== {r.file_name} (categoria: {r.category}) =====\n"
            f"Riassunto: {r.summary}\n"
            f"Insight: {'; '.join(r.key_insights)}\n"
            f"Date: {'; '.join(r.detected_dates)}\n"
            f"Importi: {'; '.join(r.detected_amounts)}\n"
            f"Criticità: {'; '.join(r.critical_issues)}"
            for r in results
        )
        response = self._llm.chat_model.invoke([
            SystemMessage(content=(
                "Sei un internal auditor. Rispondi ESCLUSIVAMENTE con un array JSON valido di oggetti "
                "con chiavi: type, description, documents (lista di nomi file), evidence, severity "
                "(alta|media|bassa). Se non trovi nulla restituisci []."
            )),
            HumanMessage(content=(
                "Confronta tra loro le analisi dei documenti aziendali e individua:\n"
                "1. incongruenze numeriche: stesso indicatore con valori diversi in documenti diversi, "
                "o calcoli che non tornano;\n"
                "2. non conformità: obblighi o scadenze normative/contrattuali confrontati con lo stato "
                "di avanzamento riportato altrove;\n"
                "3. delibere o azioni assegnate in un documento e mai riprese nei documenti successivi;\n"
                "4. rischi rilevanti citati solo di sfuggita.\n"
                "Riporta solo ciò che è supportato dal materiale.\n\n" + material
            )),
        ])
        findings = JsonOutputParser().parse(response.content)
        if not isinstance(findings, list):
            raise ValueError(f"output della verifica incrociata non è una lista: {findings!r}")
        return findings

    # ---------- supporto ----------
    def _invoke_and_validate(self, file_name: str, context: str) -> _LLMAnalysisSchema:
        """Chiama la catena e valida l'output. Solleva un'eccezione se l'output non è valido."""
        raw = self._chain.invoke(
            {
                "file_name": file_name,
                "categories": ", ".join(f'"{c}"' for c in CATEGORIES),
                "context": context,
                "format_instructions": self._parser.get_format_instructions(),
            }
        )
        if not isinstance(raw, dict):
            # Caso che causava il crash: il modello risponde `null`, il parser restituisce None
            raise ValueError(f"output LLM non è un oggetto JSON: {raw!r}")
        return _LLMAnalysisSchema.model_validate(raw)

    def _analyze_long(self, file_name: str, text: str) -> tuple[_LLMAnalysisSchema, int]:
        """Map-reduce per i documenti che superano MAX_CONTEXT_CHARS."""
        windows = self._window_splitter.split_text(text)
        partials = [
            self._invoke_and_validate(f"{file_name} (parte {i + 1}/{len(windows)})", w)
            for i, w in enumerate(windows)
        ]
        # Reduce: il modello unisce le analisi parziali in un'unica analisi
        merged_context = (
            "Queste sono le analisi parziali delle diverse parti dello STESSO documento. "
            "Uniscile in un'unica analisi coerente, senza perdere insight, importi, date "
            "o criticità ed eliminando i duplicati.\n\n"
            + "\n\n".join(p.model_dump_json() for p in partials)
        )
        return self._invoke_and_validate(file_name, merged_context), len(windows)

    # ---------- metodo principale ----------
    def analyze(self, document: Document) -> DocumentAnalysis:
        file_name = document.metadata["file_name"]
        format = document.metadata["format"]
        text = document.page_content

        try:
            if len(text) <= MAX_CONTEXT_CHARS:
                data = self._invoke_and_validate(file_name, text)
                n_parts = 1
            else:
                data, n_parts = self._analyze_long(file_name, text)
        except Exception as e:
            # Qualsiasi errore (JSON non valido, None, schema non rispettato, errore API)
            # porta al fallback, senza fermare la pipeline
            print(f"      ! {file_name}: {type(e).__name__}: {e} -> revisione manuale")
            return DocumentAnalysis(
                file_name=file_name,
                format=format,
                category="Revisione manuale richiesta",
                number_of_chunks_analyzed=0,
            )

        category = data.category if data.category in CATEGORIES else "Revisione manuale richiesta"
        confidence = round(min(max(data.category_confidence, 0.0), 1.0), 2)

        return DocumentAnalysis(
            file_name=file_name,
            format=format,
            category=category,
            category_confidence=confidence,
            summary=data.summary or "",
            key_insights=data.key_insights or [],
            detected_dates=data.recorded_dates or [],
            detected_amounts=data.detected_amounts or [],
            detected_entities=data.detected_entities or [],
            critical_issues=data.critical_issues or [],
            recommendation=data.recommendation or "",
            number_of_chunks_analyzed=n_parts,  # ora conta le parti analizzate
        )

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

    def run(self) -> List[DocumentAnalysis]:
        print("Recupero dei documenti dalla cartella di destinazione...")
        file_paths = [
            p for p in DATA_FOLDER.iterdir()
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
        ]

        print("\nEstrazione, chunking e indicizzazione in ChromaDB...")
        original_documents = []
        for file_path in file_paths:
            document = self._format_manager.extract_document(file_path)
            chunks = self._chunker.chunk_content(document)
            if not chunks:
                print(f"      - {file_path.name}: nessun chunk generato (documento vuoto), indicizzazione saltata")
                continue
            original_documents.append(document)
            text_chunks = [c.text for c in chunks]
            embeddings = self._embedding_manager.encode_text(text_chunks)
            self._archive.add_chunks(chunks, embeddings)
            print(f"      - {file_path.name}: {len(chunks)} chunk indicizzati")

        OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)
        json_path = OUTPUT_FOLDER / "analysis_results.json"
        report_path = OUTPUT_FOLDER / "thematic_report.md"

        print("\nAnalisi dei documenti in corso...")
        results: List[DocumentAnalysis] = []
        for document in original_documents:
            file_name = document.metadata["file_name"]
            format = document.metadata["format"]
            print(f"      - Analisi di: {file_name} ...")

            try:
                res = self._analyzer.analyze(document)
            except Exception as e:
                # Un errore su un documento non deve fermare gli altri
                print(f"      ! Errore su {file_name}: {type(e).__name__}: {e}")
                res = DocumentAnalysis(file_name=file_name, format=format, category="Errore di elaborazione")

            results.append(res)
            self._save_json(results, json_path)  # salvataggio dopo ogni documento

        print(f"\nRisultati dell'analisi salvati in: {json_path}")

        print("\n--- Riepilogo ---")
        for res in results:
            print(f"  - {res.file_name:35s} -> {res.category:28s} (conf. {res.category_confidence})")

        print("\nVerifica incrociata tra documenti...")
        cross_path = OUTPUT_FOLDER / "cross_document_findings.json"
        try:
            findings = self._analyzer.cross_check(results)
        except Exception as e:
            print(f"! Verifica incrociata non riuscita: {type(e).__name__}: {e}")
            findings = []
        cross_path.write_text(json.dumps(findings, ensure_ascii=False, indent=2), encoding="utf-8")
        for f in findings:
            print(f"      - [{f.get('severity')}] {f.get('type')}: {f.get('description')}")
        print(f"Anomalie trasversali salvate in: {cross_path}")

        print("\nGenerazione del report tematico trasversale...")
        file_names = [d.metadata["file_name"] for d in original_documents]
        coverage: Dict[str, List[str]] = {}
        try:
            coverage = self._archive.build_thematic_report(
                self._llm, self._embedding_manager, report_path, file_names
            )
            print(f"\nReport tematico salvato in: {report_path}")
        except Exception as e:
            # Le sezioni già scritte restano nel file
            print(f"\n! Report tematico interrotto: {type(e).__name__}: {e}")
            print(f"  Sezioni completate disponibili in: {report_path}")
        # Documenti inclusi in ogni tema: usato da evaluate.py per misurare la copertura
        (OUTPUT_FOLDER / "theme_coverage.json").write_text(
            json.dumps(coverage, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        return results

    @staticmethod
    def _save_json(results: List[DocumentAnalysis], path: Path) -> None:
        """Scrive su un file temporaneo e poi lo rinomina, così un'interruzione
        durante la scrittura non lascia un JSON corrotto."""
        tmp = path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps([asdict(r) for r in results], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        tmp.replace(path)


def main() -> None:
    DocumentAnalysisPipeline().run()


if __name__ == "__main__":
    main()
