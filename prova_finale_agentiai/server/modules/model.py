#IMPORT
from typing import Literal, Optional
import modules.costanti as costanti
from pydantic import BaseModel, ConfigDict, Field
from docling_core.types.doc import DocItemLabel

#CLASSI
class TableModel(BaseModel):
    id: str
    rows: list[dict]
    markdown: str
    source: str
    page: int | None = None
    section: str | None = None

class TextModel(BaseModel):
    text: str
    source: str
    label: DocItemLabel
    page: int | None = None
    section: str | None = None

class Metadata(BaseModel):
    source: str
    section: str | None = None
    type: Literal["text", "table"]
    page_start: int | None = None
    page_end: int | None = None
    table_id: str | None = None

class Abbinamento(BaseModel):
    etichetta: str
    kpi: costanti.KPI_STANDARD

class Abbinamenti(BaseModel):
    risultati: list[Abbinamento]

class FattoTesto(BaseModel):
    """Un valore numerico citato nel testo di un documento."""
    etichetta: str
    anno: int
    valore: float
    frase: str

class FattiTesto(BaseModel):
    fatti: list[FattoTesto]

class SegnalazioneLLM(BaseModel):
    tipo: Literal["dichiarazione_non_supportata", "incoerenza_interna",
                  "dato_mancante", "passaggio_ambiguo"]
    frase: str
    motivo: str

class SegnalazioniLLM(BaseModel):
    segnalazioni: list[SegnalazioneLLM]

class Segnalazione(BaseModel):
    """Una criticità, in formato filtrabile da agente e dashboard."""
    tipo: Literal["quadratura", "incoerenza_documenti", "calcolo_errato", "covenant",
                  "dichiarazione_non_supportata", "incoerenza_interna",
                  "dato_mancante", "passaggio_ambiguo"]
    origine: Literal["codice", "llm"]
    documenti: list[str]
    descrizione: str
    anno: int | None = None
    kpi: str | None = None
    pagina: int | None = None
    frase: str | None = None
    verificata: bool = True
    fonti: list[str] = []

class Problem(BaseModel):
    type_: str = Field(description="Problem type: completeness | accuracy | coherence | usefulness")
    description: str = Field(description="Description of the problem found")

class Critique(BaseModel):
    quality_score: int = Field(description="Quality score from 0 to 10")
    is_satisfactory: bool = Field(description="True if the answer is acceptable (score >= 7)")
    problems: list[Problem] = Field(default_factory=list, description="List of problems found")
    suggestions: list[str] = Field(default_factory=list, description="Suggestions for improvement")
    judgment: str = Field(description="Brief motivation for the score")

class ReflexionEntry(BaseModel):
    """A single iteration in the Reflexion journal."""
    iteration: int
    answer: str
    trace: list[dict]
    critique: Critique

class ReflexionResult(BaseModel):
    """Complete result of a Reflexion execution."""
    final_answer: str
    iterations: int
    final_score: int
    history: list[ReflexionEntry]

class CercaDocumentiInput(BaseModel):
    query: str = Field(
            ...,
            min_length=1,
            description=(
                "Domanda o parole chiave da cercare nei documenti. "
                "Deve essere specifica e autosufficiente: includi entità, "
                "metrica e periodo, se noti. Es: 'ricavi netti 2023 Gruppo X'."
            ),
        )

class LeggiKpiInput(BaseModel):
    """leggi_kpi non richiede parametri."""

class LeggiSegnalazioniInput(BaseModel):
    anno: int | None = Field(None, description="Anno, es. 2025. Impostalo sempre se la domanda indica un anno.")
    kpi: str | None = Field(None, description="Nome del KPI, solo se la domanda ne cita uno.")

class SimulaScenarioInput(BaseModel):
    """Voci di bilancio di partenza e variazioni da applicare nello scenario."""

    model_config = ConfigDict(extra="forbid")

    ricavi: float = Field(ge=0, description="Ricavi dell'anno corrente, in euro")
    ricavi_precedenti: float = Field(ge=0, description="Ricavi dell'anno precedente, in euro")
    ebitda: float = Field(description="EBITDA dell'anno corrente, in euro; può essere negativo")
    debiti_lungo: float = Field(ge=0, description="Debiti finanziari a lungo termine, in euro")
    debiti_breve: float = Field(ge=0, description="Debiti finanziari a breve termine, in euro")
    liquidita: float = Field(ge=0, description="Disponibilità liquide, in euro")
    oneri_finanziari: float = Field(description="Oneri finanziari annui, in euro; il segno viene ignorato")

    delta_ricavi: float = Field(
        default=0, ge=-100, description="Variazione percentuale dei ricavi, es. -10 per un calo del 10%"
    )
    delta_costi: float = Field(
        default=0, ge=-100, description="Variazione percentuale dei costi operativi, es. 5 per un aumento del 5%"
    )
    delta_tassi: float = Field(
        default=0, description="Variazione dei tassi in punti percentuali, es. 1.5 per passare dal 3% al 4,5%"
    )

class ChatRequest(BaseModel):
    user_id: str
    session_id: Optional[str] = None
    message: str

class ChatResponse(BaseModel):
    reply: str
    session_id: str

class SegnaletaionResult(BaseModel):
    totale: int
    segnalazioni: list