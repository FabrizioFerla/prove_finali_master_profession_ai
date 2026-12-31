// COSTANTI
const PROTOCOL = "http://"
const ROOT= "127.0.0.1"
const PORT = "8001"
const CHAT_URL = PROTOCOL + ROOT +":" + PORT + "/chat";
const SEGNALAZIONI_URL = PROTOCOL + ROOT +":" + PORT + "/segnalazioni";
const RISULTATI_URL = PROTOCOL + ROOT +":" + PORT + "/kpi";
const TIMEOUT_MS = 30000;

function ottieniUserId() {
  let id = localStorage.getItem("user_id");
  if (!id) {
    id = crypto.randomUUID();
    localStorage.setItem("user_id", id);
  }
  return id;
}

const userId = ottieniUserId();
let sessionId = null;

// Corrisponde a ChatRequest
function creaRichiesta(testo) {
  return {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      user_id: userId,
      session_id: sessionId,
      message: testo,
    }),
  };
}

// Corrisponde a ChatResponse
function leggiRisposta(dati) {
  sessionId = dati.session_id;
  return dati.reply;
}

function messaggioErrore(err) {
  return err.name === "TimeoutError"
    ? "Il server non ha risposto in tempo."
    : `Errore: ${err.message}`;
}

//Elementi della pagina
const finestra = document.querySelector(".chat-window");
const lista = document.querySelector(".message-list");
const input = document.querySelector(".message-input");
const bottone = document.querySelector(".send-button");

//Chiamata al server
async function chiamaServer(testo) {
  const res = await fetch(CHAT_URL, {
    ...creaRichiesta(testo),
    signal: AbortSignal.timeout(TIMEOUT_MS),
  });

  if (!res.ok) throw new Error(`Il server ha risposto ${res.status}`);

  const risposta = leggiRisposta(await res.json());
  if (typeof risposta !== "string") {
    throw new Error("Formato della risposta non previsto");
  }
  return risposta;
}

function aggiungiMessaggio(testo, tipo) {
  const li = document.createElement("li");
  li.className = `message ${tipo}`;
  li.textContent = testo; // textContent e non innerHTML: evita XSS
  lista.appendChild(li);
  finestra.scrollTop = finestra.scrollHeight;
  return li;
}

let inAttesa = false;

async function invia() {
  const testo = input.value.trim();
  if (!testo || inAttesa) return;

  inAttesa = true;
  bottone.disabled = true;
  input.value = "";
  aggiungiMessaggio(testo, "user");
  const attesa = aggiungiMessaggio("...", "server");

  try {
    attesa.textContent = await chiamaServer(testo);
  } catch (err) {
    console.error(err);
    attesa.className = "message error";
    attesa.textContent = messaggioErrore(err);
  } finally {
    inAttesa = false;
    bottone.disabled = false;
    input.focus();
    finestra.scrollTop = finestra.scrollHeight;
  }
}

bottone.addEventListener("click", invia);
input.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.isComposing) invia();
});

// Colonna sinistra Segnalazioni
const ricercaForm = document.querySelector(".ricerca-form");
const ricercaBottone = ricercaForm.querySelector("button");
const ricercaStato = document.querySelector(".ricerca-stato");
const ricercaLista = document.querySelector(".ricerca-lista");

async function chiediLista(dati) {
  const res = await fetch(SEGNALAZIONI_URL, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(dati),
    signal: AbortSignal.timeout(TIMEOUT_MS),
  });

  if (!res.ok) throw new Error(`Il server ha risposto ${res.status}`);

  const { segnalazioni } = await res.json();
  if (!Array.isArray(segnalazioni)) {
    throw new Error("Il server non ha restituito una lista");
  }
  return segnalazioni;
}

function formattaValore(valore) {
  if (Array.isArray(valore)) return valore.map(formattaValore).join(", ");
  if (typeof valore === "boolean") return valore ? "sì" : "no";
  if (valore !== null && typeof valore === "object") return JSON.stringify(valore);
  return String(valore ?? "-");
}

function creaElemento(elemento) {
  const li = document.createElement("li");

  if (elemento === null || typeof elemento !== "object") {
    li.textContent = String(elemento);
    return li;
  }

  for (const [campo, valore] of Object.entries(elemento)) {
    if (valore === null || (Array.isArray(valore) && !valore.length)) continue;

    const riga = document.createElement("div");
    const nome = document.createElement("strong");
    nome.textContent = `${campo}: `;
    riga.append(nome, formattaValore(valore));
    li.appendChild(riga);
  }
  return li;
}

ricercaForm.addEventListener("submit", async (e) => {
  e.preventDefault();

  const campi = new FormData(ricercaForm);
  const dati = {
    anno: campi.get("anno").trim(),
    kpi: campi.get("kpi").trim(),
  };

  ricercaBottone.disabled = true;
  ricercaStato.classList.remove("errore");
  ricercaStato.textContent = "Caricamento...";
  ricercaLista.replaceChildren(); // svuota i risultati precedenti

  try {
    const elementi = await chiediLista(dati);
    ricercaLista.replaceChildren(...elementi.map(creaElemento));
    ricercaStato.textContent = elementi.length
      ? `Risultati: ${elementi.length}`
      : "Nessun risultato.";
  } catch (err) {
    console.error(err);
    ricercaStato.classList.add("errore");
    ricercaStato.textContent = messaggioErrore(err);
  } finally {
    ricercaBottone.disabled = false;
  }
});

// Colonna destra dei kpi
const risultatiBottone = document.querySelector(".risultati-aggiorna");
const risultatiStato = document.querySelector(".risultati-stato");
const risultatiLista = document.querySelector(".risultati-lista");

async function chiediRisultati() {
  const res = await fetch(RISULTATI_URL, {
    signal: AbortSignal.timeout(TIMEOUT_MS),
  });

  if (!res.ok) throw new Error(`Il server ha risposto ${res.status}`);

  const dati = await res.json();
  const elementi = Array.isArray(dati)
    ? dati
    : Object.values(dati ?? {}).find(Array.isArray);
  if (!elementi) throw new Error("Il server non ha restituito una lista");
  return elementi;
}

async function caricaRisultati() {
  risultatiBottone.disabled = true;
  risultatiStato.classList.remove("errore");
  risultatiStato.textContent = "Caricamento...";
  risultatiLista.replaceChildren();

  try {
    const elementi = await chiediRisultati();
    risultatiLista.replaceChildren(...elementi.map(creaElemento));
    risultatiStato.textContent = elementi.length
      ? `Risultati: ${elementi.length}`
      : "Nessun risultato.";
  } catch (err) {
    console.error(err);
    risultatiStato.classList.add("errore");
    risultatiStato.textContent = messaggioErrore(err);
  } finally {
    risultatiBottone.disabled = false;
  }
}

risultatiBottone.addEventListener("click", caricaRisultati);
caricaRisultati();
