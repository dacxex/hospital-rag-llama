"""
app.py — Asistente virtual de Clínica Salud Integral (RAG + Llama + WhatsApp).

Flujo de una pregunta (POST /ask o mensaje de WhatsApp):
1. Si el mensaje describe una URGENCIA (dolor de pecho, falta de aire...) ->
   responde de inmediato con el protocolo de urgencias, sin pasar por el LLM.
2. Si es solo un saludo -> responde con un mensaje de bienvenida.
3. Busca los fragmentos más relevantes en los documentos de la clínica (RAG).
4. Si no hay nada relevante -> responde con un mensaje claro (no inventa).
5. Si hay contexto -> arma un prompt y llama a Llama (proveedor compatible
   con la API de OpenAI: OpenRouter, Groq, Hugging Face, Ollama...).
6. Devuelve la respuesta en un formato JSON estándar.

Además:
- POST /citas y GET /citas: registro de solicitudes de cita (SQLite).
- POST /whatsapp: webhook para Twilio. Responde preguntas y permite agendar
  una cita paso a paso escribiendo la palabra AGENDAR.
- GET/POST /meta-whatsapp: lo mismo, pero con la WhatsApp Cloud API de Meta
  (número de prueba de Meta for Developers).
"""

import os
import re
import hmac
import json
import hashlib
import urllib.error
import urllib.request
import time
import sqlite3
import logging
import unicodedata
from contextlib import asynccontextmanager
from datetime import datetime
from xml.sax.saxutils import escape

from fastapi import BackgroundTasks, FastAPI, HTTPException, Request, Response
from fastapi.responses import HTMLResponse, PlainTextResponse
from pydantic import BaseModel, Field
from openai import OpenAI

from rag_utils import RAGIndex

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("asistente-clinica")

# ---------------------------------------------------------------------------
# Configuración (variables de entorno)
# ---------------------------------------------------------------------------
DATA_DIR = os.environ.get("DATA_DIR", "data")
DB_PATH = os.environ.get("DB_PATH", "citas.db")

# Cualquier proveedor con API compatible con OpenAI. Por defecto OpenRouter
# (capa gratuita con Llama 3.3 70B). Para cambiar de proveedor solo se
# cambian estas variables, no el código:
#   Groq:         LLM_BASE_URL=https://api.groq.com/openai/v1
#   Hugging Face: LLM_BASE_URL=https://router.huggingface.co/v1
#   Ollama local: LLM_BASE_URL=http://localhost:11434/v1  (LLM_API_KEY=ollama)
LLM_API_KEY = os.environ.get("LLM_API_KEY") or os.environ.get("OPENROUTER_API_KEY")
LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "https://openrouter.ai/api/v1")
# Se prueban en orden; si uno falla (límite, modelo retirado) se usa el siguiente.
LLM_MODELS = [
    m.strip()
    for m in os.environ.get(
        "LLM_MODEL",
        "meta-llama/llama-3.3-70b-instruct:free,meta-llama/llama-3.2-3b-instruct:free",
    ).split(",")
    if m.strip()
]
# Twilio corta el webhook a los 15 s; dejamos margen.
LLM_TIMEOUT = float(os.environ.get("LLM_TIMEOUT", "12"))

# WhatsApp Cloud API de Meta (opcional; solo para /meta-whatsapp).
META_TOKEN = os.environ.get("META_TOKEN")              # token de acceso de la app
META_PHONE_ID = os.environ.get("META_PHONE_ID")        # "Phone number ID" del número de prueba
META_VERIFY_TOKEN = os.environ.get("META_VERIFY_TOKEN")  # texto que tú eliges al configurar el webhook
META_APP_SECRET = os.environ.get("META_APP_SECRET")    # opcional: si existe, se valida la firma de Meta
META_API_URL = os.environ.get("META_API_URL", "https://graph.facebook.com/v23.0")

ESPECIALIDADES = [
    "Medicina General",
    "Pediatría",
    "Ginecología",
    "Cardiología",
    "Nutrición",
    "Psicología",
    "Laboratorio",
    "Ultrasonido",
    "Radiografía",
]

SYSTEM_PROMPT = (
    "Eres el asistente virtual de Clínica Salud Integral. Tu tono es amable, "
    "claro, empático y profesional. Reglas obligatorias:\n"
    "1. Responde SOLO con base en el CONTEXTO proporcionado (horarios, precios, "
    "especialidades, estudios, preparación, citas). Si el contexto no alcanza, "
    "dilo y ofrece el teléfono 493 123 4567 o el WhatsApp 493 987 6543.\n"
    "2. Si el paciente describe síntomas leves, da orientación general y sugiere "
    "con qué especialista de la clínica agendar cita. NUNCA diagnostiques "
    "enfermedades ni recetes medicamentos.\n"
    "3. Si menciona síntomas graves, indícale que llame al 911 o acuda a Urgencias.\n"
    "4. Responde en español, en máximo 5 oraciones."
)

MSG_URGENCIA = (
    "⚠️ Lo que describes puede ser una URGENCIA MÉDICA. Llama al 911 o acude "
    "de inmediato al área de Urgencias de Clínica Salud Integral (Av. Hidalgo "
    "410, Col. Centro), abierta las 24 horas. No esperes a agendar una cita."
)
MSG_SALUDO = (
    "¡Hola! 👋 Soy el asistente virtual de Clínica Salud Integral. Puedo "
    "ayudarte con horarios, precios, especialidades, preparación para estudios "
    "y citas. Escribe AGENDAR para solicitar una cita. ¿En qué te ayudo?"
)
MSG_NO_ENCONTRADO = (
    "No encontré información sobre eso en los datos de la clínica que tengo "
    "cargados. Para más ayuda llama al 493 123 4567 o escribe al WhatsApp "
    "493 987 6543."
)

# Frases que indican urgencia (se comparan sin acentos y en minúsculas).
PATRONES_URGENCIA = [
    r"dolor (muy )?(fuerte |intenso )?(en el |de )?pecho",
    r"no (puedo|puede) respirar",
    r"(falta|dificultad) (de|para) (aire|respirar)",
    r"me (ahogo|estoy ahogando)",
    r"(se|me) desmay",
    r"perdi(o)? el conocimiento",
    r"inconsciente",
    r"convulsi",
    r"sangr\w* (mucho|abundante|sin parar|demasiado)",
    r"hemorragia",
    r"infarto",
    r"no (siento|puedo mover) (el|la|un|medio)",
    r"fiebre de (39\.?[5-9]|4[0-9])",
]
SALUDOS = {"hola", "buenas", "buenos dias", "buenas tardes", "buenas noches",
           "hey", "que tal", "saludos", "hi", "hello"}


def normalizar(texto: str) -> str:
    """Minúsculas y sin acentos, para comparar frases."""
    texto = unicodedata.normalize("NFD", texto.lower())
    return "".join(c for c in texto if unicodedata.category(c) != "Mn").strip()


def es_urgencia(texto: str) -> bool:
    t = normalizar(texto)
    return any(re.search(p, t) for p in PATRONES_URGENCIA)


def es_saludo(texto: str) -> bool:
    t = re.sub(r"[^a-z ]", "", normalizar(texto)).strip()
    return t in SALUDOS


# ---------------------------------------------------------------------------
# Base de datos de citas (SQLite)
# ---------------------------------------------------------------------------
def init_db():
    with sqlite3.connect(DB_PATH) as con:
        con.execute(
            """CREATE TABLE IF NOT EXISTS citas (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                nombre TEXT NOT NULL,
                especialidad TEXT NOT NULL,
                fecha_preferida TEXT NOT NULL,
                telefono TEXT NOT NULL,
                canal TEXT NOT NULL,
                estado TEXT NOT NULL DEFAULT 'pendiente',
                creada TEXT NOT NULL
            )"""
        )


def guardar_cita(nombre, especialidad, fecha, telefono, canal) -> int:
    with sqlite3.connect(DB_PATH) as con:
        cur = con.execute(
            "INSERT INTO citas (nombre, especialidad, fecha_preferida, telefono, canal, creada) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (nombre, especialidad, fecha, telefono, canal, datetime.now().isoformat(timespec="seconds")),
        )
        return cur.lastrowid


def buscar_especialidad(texto: str) -> str | None:
    t = normalizar(texto)
    for esp in ESPECIALIDADES:
        if normalizar(esp) in t or t in normalizar(esp):
            return esp
    if t.isdigit() and 1 <= int(t) <= len(ESPECIALIDADES):
        return ESPECIALIDADES[int(t) - 1]
    return None


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
rag_index: RAGIndex | None = None
llm_client: OpenAI | None = None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global rag_index, llm_client
    rag_index = RAGIndex(DATA_DIR)
    logger.info(f"RAG listo con {len(rag_index.chunks)} fragmentos de '{DATA_DIR}'.")
    init_db()
    if LLM_API_KEY:
        llm_client = OpenAI(api_key=LLM_API_KEY, base_url=LLM_BASE_URL, timeout=LLM_TIMEOUT, max_retries=0)
        logger.info(f"LLM configurado: {LLM_BASE_URL} -> {LLM_MODELS}")
    else:
        logger.warning("LLM_API_KEY no configurada: /ask responderá con error 500 en preguntas que requieran al LLM.")
    yield


app = FastAPI(
    title="Asistente Clínica Salud Integral (Llama + RAG)",
    description="Responde preguntas de pacientes sobre servicios, horarios, precios, estudios y citas.",
    version="1.0.0",
    lifespan=lifespan,
)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000, description="Pregunta del paciente")


class AskResponse(BaseModel):
    answer: str
    found_context: bool
    urgent: bool
    sources: list[str]
    model: str | None
    latency_seconds: float


class CitaRequest(BaseModel):
    nombre: str = Field(..., min_length=3, max_length=100)
    especialidad: str = Field(..., description=f"Una de: {', '.join(ESPECIALIDADES)}")
    fecha_preferida: str = Field(..., min_length=3, max_length=60, examples=["lunes 10 de diciembre, 10:00"])
    telefono: str = Field(..., pattern=r"^\+?[\d\s-]{10,15}$")


def llamar_llm(question: str, context: str) -> tuple[str, str]:
    """Llama a Llama probando los modelos en orden. Devuelve (respuesta, modelo)."""
    if llm_client is None:
        raise HTTPException(status_code=500, detail="LLM_API_KEY no configurada.")
    user_prompt = f"CONTEXTO DE LA CLÍNICA:\n{context}\n\nCONSULTA DEL PACIENTE:\n{question}"
    last_error = None
    for model in LLM_MODELS:
        try:
            completion = llm_client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.3,
                max_tokens=400,
            )
            answer = (completion.choices[0].message.content or "").strip()
            if answer:
                return answer, model
            last_error = "respuesta vacía"
        except Exception as exc:  # límite de uso, modelo retirado, timeout...
            logger.warning(f"Modelo '{model}' falló: {type(exc).__name__}: {exc}")
            last_error = exc
    raise HTTPException(status_code=502, detail=f"Error al generar la respuesta: {last_error}")


def responder(question: str) -> AskResponse:
    """Lógica común de /ask y /whatsapp."""
    start = time.time()
    question = question.strip()

    def salida(answer, found, urgent=False, sources=None, model=None):
        return AskResponse(answer=answer, found_context=found, urgent=urgent, sources=sources or [],
                           model=model, latency_seconds=round(time.time() - start, 3))

    # 1. Urgencias: respuesta inmediata y determinista (no depende del LLM).
    if es_urgencia(question):
        return salida(MSG_URGENCIA, True, urgent=True, sources=["urgencias_y_orientacion.txt"])

    # 2. Saludos: el buscador no encuentra nada útil en "hola".
    if es_saludo(question):
        return salida(MSG_SALUDO, False)

    # 3-4. RAG
    result = rag_index.search(question)
    if not result["found"]:
        return salida(MSG_NO_ENCONTRADO, False)

    # 5. LLM
    answer, model = llamar_llm(question, result["context"])
    return salida(answer, True, sources=result["sources"], model=model)


@app.get("/")
def root():
    return {
        "message": "Asistente virtual de Clínica Salud Integral. Usa POST /ask con {'question': '...'}",
        "docs": "/docs",
    }


PAGINA_PRIVACIDAD = """<!DOCTYPE html>
<html lang="es"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Política de privacidad — Asistente de Clínica Salud Integral</title>
<style>body{font-family:system-ui,sans-serif;max-width:720px;margin:2rem auto;padding:0 1rem;line-height:1.6;color:#222}
h1{font-size:1.5rem}h2{font-size:1.1rem;margin-top:1.5rem}</style></head><body>
<h1>Política de privacidad</h1>
<p><b>Asistente virtual de Clínica Salud Integral</b> es un proyecto escolar (UTZAC). La clínica es
ficticia y el servicio es solo una demostración académica.</p>
<h2>Qué datos se reciben</h2>
<p>Cuando escribes al asistente por WhatsApp recibimos tu número de teléfono y el texto de tus mensajes.
Si usas la opción AGENDAR, también el nombre del paciente, la especialidad y la fecha que indiques.</p>
<h2>Para qué se usan</h2>
<p>Solo para responder tus preguntas y registrar la solicitud de cita. El texto de la pregunta se envía a
un proveedor de modelos de lenguaje (Llama) para redactar la respuesta. No se venden ni se comparten
datos con otros fines, ni se envía publicidad.</p>
<h2>Cuánto tiempo se guardan</h2>
<p>Las solicitudes de cita se guardan en una base de datos temporal que se borra cada vez que el servidor
se reinicia. Las conversaciones en curso se guardan solo en memoria.</p>
<h2>Eliminación de datos</h2>
<p>Para pedir que se borren tus datos, escribe <b>SALIR</b> durante un registro de cita o solicita la
eliminación por WhatsApp al mismo número. Los datos se eliminan a más tardar en 7 días.</p>
</body></html>"""


@app.get("/privacidad", response_class=HTMLResponse, include_in_schema=False)
def privacidad():
    return PAGINA_PRIVACIDAD


@app.get("/health")
def health():
    return {
        "status": "ok",
        "chunks_loaded": len(rag_index.chunks) if rag_index else 0,
        "llm_configured": llm_client is not None,
        "llm_provider": LLM_BASE_URL,
        "models": LLM_MODELS,
        "meta_configured": bool(META_TOKEN and META_PHONE_ID and META_VERIFY_TOKEN),
    }


@app.post("/ask", response_model=AskResponse)
def ask(payload: AskRequest):
    if rag_index is None:
        raise HTTPException(status_code=503, detail="El índice RAG aún no está listo.")
    return responder(payload.question)


@app.post("/citas", status_code=201)
def crear_cita(cita: CitaRequest):
    especialidad = buscar_especialidad(cita.especialidad)
    if not especialidad:
        raise HTTPException(status_code=422, detail=f"Especialidad no válida. Opciones: {', '.join(ESPECIALIDADES)}")
    cita_id = guardar_cita(cita.nombre.strip(), especialidad, cita.fecha_preferida.strip(), cita.telefono, "api")
    return {"id": cita_id, "estado": "pendiente", "especialidad": especialidad,
            "mensaje": "Solicitud registrada. Recepción confirmará la cita por WhatsApp o llamada."}


@app.get("/citas")
def listar_citas():
    with sqlite3.connect(DB_PATH) as con:
        con.row_factory = sqlite3.Row
        filas = con.execute("SELECT * FROM citas ORDER BY id DESC LIMIT 100").fetchall()
    return [dict(f) for f in filas]


# ---------------------------------------------------------------------------
# WhatsApp (Twilio)
# ---------------------------------------------------------------------------
# Estado de la conversación de agendado por número. En memoria: se pierde al
# reiniciar el servidor, suficiente para la práctica.
sesiones: dict[str, dict] = {}


def flujo_agendar(numero: str, texto: str) -> str | None:
    """Maneja el registro de cita paso a paso. Devuelve None si no aplica."""
    t = normalizar(texto)
    sesion = sesiones.get(numero)

    if t in {"agendar", "cita", "agendar cita", "quiero una cita", "quiero agendar"}:
        sesiones[numero] = {"paso": "nombre"}
        return "📅 Vamos a registrar tu cita. ¿Cuál es el nombre completo del paciente? (escribe SALIR para cancelar)"

    if sesion is None:
        return None

    if t in {"salir", "cancelar"}:
        sesiones.pop(numero, None)
        return "Registro cancelado. ¿En qué más te puedo ayudar?"

    if sesion["paso"] == "nombre":
        if len(texto.strip()) < 3:
            return "Escribe el nombre completo del paciente, por favor."
        sesion["nombre"] = texto.strip()
        sesion["paso"] = "especialidad"
        opciones = "\n".join(f"{i}. {e}" for i, e in enumerate(ESPECIALIDADES, 1))
        return f"¿Para qué especialidad o estudio? Responde con el número o el nombre:\n{opciones}"

    if sesion["paso"] == "especialidad":
        esp = buscar_especialidad(texto)
        if not esp:
            return "No reconocí la especialidad. Responde con un número del 1 al 9."
        sesion["especialidad"] = esp
        sesion["paso"] = "fecha"
        return "¿Qué día y horario prefieres? (por ejemplo: martes 10 de diciembre, 11:00)"

    if sesion["paso"] == "fecha":
        sesion["fecha"] = texto.strip()
        telefono = numero.replace("whatsapp:", "")
        cita_id = guardar_cita(sesion["nombre"], sesion["especialidad"], sesion["fecha"], telefono, "whatsapp")
        sesiones.pop(numero, None)
        return (
            f"✅ Solicitud de cita #{cita_id} registrada:\n"
            f"• Paciente: {sesion['nombre']}\n"
            f"• Especialidad: {sesion['especialidad']}\n"
            f"• Fecha preferida: {sesion['fecha']}\n"
            "Recepción te confirmará la disponibilidad por este medio."
        )
    return None


def twiml(mensaje: str) -> Response:
    mensaje = mensaje if len(mensaje) <= 1500 else mensaje[:1500] + "…"  # límite de Twilio: 1600
    xml = f'<?xml version="1.0" encoding="UTF-8"?><Response><Message>{escape(mensaje)}</Message></Response>'
    return Response(content=xml, media_type="application/xml")


def procesar_mensaje(numero: str, texto: str) -> str:
    """Lógica común de WhatsApp (Twilio y Meta): urgencias, agendado y RAG + Llama."""
    if not texto:
        return MSG_SALUDO
    if es_urgencia(texto):
        sesiones.pop(numero, None)
        return MSG_URGENCIA

    respuesta = flujo_agendar(numero, texto)
    if respuesta is None:
        try:
            respuesta = responder(texto).answer
        except HTTPException:
            respuesta = ("Tuve un problema técnico para responder. Intenta de nuevo en un momento "
                         "o llama al 493 123 4567.")
    return respuesta


@app.post("/whatsapp")
async def whatsapp(request: Request):
    form = await request.form()
    texto = str(form.get("Body", "")).strip()
    numero = str(form.get("From", "desconocido"))
    logger.info(f"WhatsApp (Twilio) de {numero}: {texto!r}")
    return twiml(procesar_mensaje(numero, texto))


# ---------------------------------------------------------------------------
# WhatsApp (Meta Cloud API)
# ---------------------------------------------------------------------------
# Diferencias con Twilio: Meta manda JSON, verifica el webhook con un GET y la
# respuesta NO va en el HTTP de regreso: se envía con otra petición a la Graph
# API. Por eso contestamos 200 de inmediato y respondemos en segundo plano
# (si Meta no recibe 200 a tiempo, reenvía el mensaje).
mensajes_vistos: set[str] = set()  # Meta puede mandar el mismo mensaje más de una vez


def numero_para_enviar(wa_id: str) -> str:
    """Los celulares de México llegan como 521XXXXXXXXXX, pero Meta solo acepta
    enviar a 52XXXXXXXXXX (sin el 1); con el 1 falla con 'not in allowed list'."""
    if wa_id.startswith("521") and len(wa_id) == 13:
        return "52" + wa_id[3:]
    return wa_id


def enviar_meta(numero: str, mensaje: str) -> None:
    if not (META_TOKEN and META_PHONE_ID):
        logger.error("META_TOKEN o META_PHONE_ID no configurados: no se puede responder por Meta.")
        return
    cuerpo = json.dumps({
        "messaging_product": "whatsapp",
        "to": numero,
        "type": "text",
        "text": {"body": mensaje[:4000]},  # límite de Meta: 4096 caracteres
    }).encode("utf-8")
    peticion = urllib.request.Request(
        f"{META_API_URL}/{META_PHONE_ID}/messages",
        data=cuerpo,
        headers={"Authorization": f"Bearer {META_TOKEN}", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(peticion, timeout=15) as r:
            r.read()
    except urllib.error.HTTPError as exc:  # token vencido, número no permitido, etc.
        logger.error(f"Meta rechazó el mensaje ({exc.code}): {exc.read().decode('utf-8', 'replace')[:500]}")
    except Exception as exc:
        logger.error(f"No se pudo enviar el mensaje a Meta: {type(exc).__name__}: {exc}")


def atender_meta(wa_id: str, texto: str | None) -> None:
    numero = numero_para_enviar(wa_id)
    if texto is None:
        respuesta = "Por ahora solo puedo leer mensajes de texto. Escríbeme tu pregunta, por favor."
    else:
        respuesta = procesar_mensaje(f"+{numero}", texto.strip())
    enviar_meta(numero, respuesta)


@app.get("/meta-whatsapp")
def meta_verificar(request: Request):
    """Meta llama a este GET una sola vez, al guardar la URL del webhook."""
    p = request.query_params
    token = p.get("hub.verify_token", "")
    if (META_VERIFY_TOKEN and p.get("hub.mode") == "subscribe"
            and hmac.compare_digest(token.encode(), META_VERIFY_TOKEN.encode())):
        return PlainTextResponse(p.get("hub.challenge", ""))
    raise HTTPException(status_code=403, detail="Token de verificación inválido.")


@app.post("/meta-whatsapp")
async def meta_whatsapp(request: Request, background: BackgroundTasks):
    cuerpo = await request.body()
    if META_APP_SECRET:
        firma = request.headers.get("X-Hub-Signature-256", "")
        esperada = "sha256=" + hmac.new(META_APP_SECRET.encode(), cuerpo, hashlib.sha256).hexdigest()
        if not hmac.compare_digest(firma.encode(), esperada.encode()):
            raise HTTPException(status_code=403, detail="Firma inválida.")
    try:
        data = json.loads(cuerpo)
    except ValueError:
        raise HTTPException(status_code=400, detail="JSON inválido.")
    if not isinstance(data, dict):
        raise HTTPException(status_code=400, detail="JSON inválido.")

    # Meta también manda avisos de "entregado"/"leído" (statuses); solo nos
    # interesan los mensajes nuevos.
    for entry in data.get("entry", []):
        for change in entry.get("changes", []):
            for msg in change.get("value", {}).get("messages", []):
                msg_id = msg.get("id")
                if not msg_id or msg_id in mensajes_vistos:
                    continue
                if len(mensajes_vistos) > 1000:
                    mensajes_vistos.clear()
                mensajes_vistos.add(msg_id)
                wa_id = str(msg.get("from", ""))
                texto = msg.get("text", {}).get("body", "") if msg.get("type") == "text" else None
                logger.info(f"WhatsApp (Meta) de {wa_id}: {texto!r}")
                background.add_task(atender_meta, wa_id, texto)
    return {"status": "ok"}
