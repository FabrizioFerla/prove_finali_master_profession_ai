#IMPORT
import uuid
import modules.model as model
import modules.costanti as costanti
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from modules.online import run_online
from modules.tools import leggi_segnalazioni, leggi_kpi

sessioni: dict[str, list[dict]] = {}
risk_reader = FastAPI(title="RiskReader")
store: dict[str, list[dict]] = {}

risk_reader.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

def crea_sessione() -> str:
    sid = str(uuid.uuid4())[:8]
    sessioni[sid] = []
    return sid

def costruisci_prompt(messaggi: list[dict], nuovo: str) -> str:
    if not messaggi:
        return nuovo
    ruoli = {"user": "Utente", "assistant": "Assistente"}
    storia = "\n".join(
        f"{ruoli[m['role']]}: {m['content']}" for m in messaggi[-costanti.MAX_MESSAGGI:]
    )
    return (
        f"Conversazione precedente:\n{storia}\n\n"
        f"Nuovo messaggio dell'utente:\n{nuovo}"
    )

@risk_reader.post("/chat", response_model=model.ChatResponse)
def chat(req: model.ChatRequest):
    sid = req.session_id or str(uuid.uuid4())
    sessione = sessioni.setdefault(sid, {"user_id": req.user_id, "messaggi": []})

    if sessione["user_id"] != req.user_id:
        raise HTTPException(status_code=403, detail="Sessione di un altro utente")

    risultato = run_online(costruisci_prompt(sessione["messaggi"], req.message))
    risposta = risultato.final_answer

    sessione["messaggi"].append({"role": "user", "content": req.message})
    sessione["messaggi"].append({"role": "assistant", "content": risposta})
    return model.ChatResponse(reply=risposta, session_id=sid)

@risk_reader.post("/segnalazioni", response_model=model.SegnaletaionResult)
def segnalazioni(req: model.LeggiSegnalazioniInput):
    return leggi_segnalazioni(req.anno, req.kpi)

@risk_reader.get("/kpi")
def segnalazioni():
    return leggi_kpi()

@risk_reader.get("/session/{session_id}")
async def get_session(session_id: str):
    if session_id not in store:
        raise HTTPException(404, "Sessione non trovata")
    return {"session_id": session_id, "messages": store[session_id]}

@risk_reader.get("/sessions")
async def get_sessions():
    return [
        {"session_id": session_id, "num_messaggi": len(messaggi)}
        for session_id, messaggi in sessioni.items()
    ]