#IMPORT
import re
import tiktoken
import modules.model as model
import modules.costanti as costanti
from langchain_text_splitters import RecursiveCharacterTextSplitter

_enc = tiktoken.get_encoding(costanti.MODEL_ENCODING)

def to_number(text: str) -> float | None:
    """
    Normalizza un numero in formato italiano.
    es. 36.555 -> 36555.0 ; (45.682) -> -45682.0 ; altrimenti None
    """
    text = str(text).replace("*", "").strip().rstrip("xX%").strip()
    negativo = text.startswith("(")
    text = text.strip("()").replace(".", "").replace(",", ".")
    try:
        numero = float(text)
    except ValueError:
        return None
    return -numero if negativo else numero

def _diversi(a: float, b: float, tolleranza: float) -> bool:
    """True se a e b differiscono più della tolleranza relativa (es. 0.02 = 2%)."""
    return abs(a - b) > tolleranza * max(abs(a), abs(b), 1e-9)

def _fonte(fatto: dict) -> str:
    """Da dove viene un fatto (file, pagina, tabella o frase), così l'agente può citarlo."""
    if fatto["table_id"]:
        return f"{fatto['source']}, pag. {fatto['page']}, tabella {fatto['table_id']}"
    pagina = f"pag. {fatto['page']}, " if fatto["page"] else ""
    return f"{fatto['source']}, {pagina}testo: \"{fatto['raw'][:120]}\""

def _verifica_frase(frase: str, testo: str) -> bool:
    """True se la frase citata dall'LLM è presente nel testo (spazi e maiuscole normalizzati)."""
    norm = lambda t: re.sub(r"\s+", " ", t).strip().lower()
    inizio = norm(frase)[:60]
    return bool(inizio) and inizio in norm(testo)

def _trova_pagina(frase: str, source: str, texts: list[model.TextModel],
                  tables: list[model.TableModel] = ()) -> int | None:
    """Pagina del documento in cui compare la frase, None se non si trova."""
    elementi = [(t.page, t.text) for t in texts if t.source == source]
    elementi += [(t.page, t.markdown) for t in tables if t.source == source]
    return next((pagina for pagina, testo in elementi if _verifica_frase(frase, testo)), None)

# Divisione dei documenti in blocchi per l'LLM
def count_tokens(text: str) -> int:
    """Stima dei token del testo (per eccesso)."""
    return int(len(_enc.encode(text)) * (1 + costanti.MARGINE_TOKENIZER))

def _budget(istruzioni: str) -> int:
    """Token disponibili per il documento, tolte le istruzioni del prompt."""
    budget = costanti.MAX_INPUT_TOKENS - count_tokens(istruzioni)
    if budget < 500:
        raise ValueError("Le istruzioni occupano quasi tutto il contesto: aumenta MAX_INPUT_TOKENS")
    return budget

def _split_lungo(testo: str, budget: int) -> list[str]:
    """Spezza un singolo elemento (paragrafo o tabella) troppo lungo."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=budget,
        chunk_overlap=0,
        length_function=count_tokens,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_text(testo)

def blocchi_documento(source: str, texts: list[model.TextModel], tables: list[model.TableModel],
                      budget: int) -> list[str]:
    """
    Divide un documento in blocchi di al massimo `budget` token.
    Paragrafi e tabelle restano interi e in ordine di pagina;
    un elemento viene spezzato solo se da solo supera il budget.
    """
    elementi = [(t.page or 0, t.text) for t in texts if t.source == source]
    elementi += [(t.page or 0, t.markdown) for t in tables if t.source == source]
    elementi.sort(key=lambda e: e[0])

    blocchi, corrente, token_correnti = [], [], 0
    for _, pezzo in elementi:
        parti = _split_lungo(pezzo, budget) if count_tokens(pezzo) > budget else [pezzo]
        for parte in parti:
            n = count_tokens(parte) + 2
            if corrente and token_correnti + n > budget:
                blocchi.append("\n\n".join(corrente))
                corrente, token_correnti = [], 0
            corrente.append(parte)
            token_correnti += n
    if corrente:
        blocchi.append("\n\n".join(corrente))
    return blocchi