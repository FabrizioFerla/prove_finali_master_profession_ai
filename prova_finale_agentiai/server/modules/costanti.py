#IMPORT
from pathlib import Path
from typing import Literal
from dotenv import load_dotenv

load_dotenv()

# Percorsi
BASE_FOLDER = Path(__file__).resolve().parents[2]
DOCUMENTS = BASE_FOLDER / "documents"
STORAGE = BASE_FOLDER / "storage"
CHROMA_DIR = str(STORAGE / "chroma")
DOCSTORE_DIR = str(STORAGE / "docstore")
ARCHIVE = STORAGE / "archivio.json"
COLLECTION = "collection"

# Modelli
MODEL_NAME = "openai/gpt-oss-120b"
LLM_API_BASE_URL = "https://api.groq.com/openai/v1"
EMBEDDING_MODEL = "intfloat/multilingual-e5-base"
MODEL_ENCODING = "o200k_base"

MAX_INPUT_TOKENS = 12000
MARGINE_TOKENIZER = 0.15

KPI_STANDARD = Literal["ricavi", "crescita_ricavi", "ebitda",
                       "liquidita", "debiti_lungo", "debiti_breve",
                       "pfn", "pfn_ebitda",
                       "oneri_finanziari", "copertura_oneri", "altro"]
SOGLIA_COVENANT = 3.5
TOLLERANZA_DOCUMENTI = 0.005
TOLLERANZA_CALCOLO = 0.02
TOLLERANZA_INTERNA = 0.02
TOLLERANZA_QUADRATURA = 0.0005

MAX_MESSAGGI = 20

#Formule KPI
FORMULE = {
    "pfn": ([("debiti_lungo", 0), ("debiti_breve", 0), ("liquidita", 0)],
            lambda dl, db, liq: dl + db - liq,
            "debiti_lungo + debiti_breve - liquidita", "{} + {} - {}"),
    "pfn_ebitda": ([("pfn", 0), ("ebitda", 0)],
                   lambda pfn, ebitda: pfn / ebitda,
                   "pfn / ebitda", "{} / {}"),
    "crescita_ricavi": ([("ricavi", 0), ("ricavi", -1)],
                        lambda r, r_prec: (r / r_prec - 1) * 100,
                        "(ricavi / ricavi anno precedente - 1) * 100", "({} / {} - 1) * 100"),
    "copertura_oneri": ([("ebitda", 0), ("oneri_finanziari", 0)],
                        lambda ebitda, oneri: ebitda / abs(oneri),
                        "ebitda / |oneri_finanziari|", "{} / |{}|"),
}

