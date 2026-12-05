# Asistente virtual de Clínica Salud Integral (Llama + RAG + LoRA + WhatsApp)

Asistente que responde preguntas de pacientes de una clínica (horarios,
precios, especialidades, preparación para estudios, seguros y citas)
usando los documentos de la clínica (RAG) y Llama como modelo generativo.
También detecta urgencias, registra solicitudes de cita y funciona por
WhatsApp mediante la WhatsApp Cloud API de Meta (o Twilio como alternativa).

> Clínica Salud Integral es un caso ficticio creado para el proyecto
> escolar. Los precios y datos de contacto son de ejemplo.

## Etapas del pipeline y dónde vive cada una

| Etapa | Dónde | Archivo |
|---|---|---|
| Preparación de datos | Colab | `colab_finetune_lora.ipynb` (sección 3), `data/*.txt` |
| Fine-tuning (LoRA) | Colab (GPU T4 gratis) | `colab_finetune_lora.ipynb` (secciones 4-6) |
| Evaluación de salidas | Colab | `colab_finetune_lora.ipynb` (sección 7) |
| RAG (búsqueda TF-IDF) | Servidor | `rag_utils.py` |
| Endpoint (API) | Servidor | `app.py` |
| Canal WhatsApp | Servidor + Meta (o Twilio) | `app.py` (`/meta-whatsapp`, `/whatsapp`) |
| Despliegue | Render (Docker) | `Dockerfile` |
| Testing end-to-end | Local | `test_e2e.py` |

## Decisiones de arquitectura

**Urgencias antes que el LLM.** Si el mensaje contiene frases como "dolor
fuerte en el pecho", "no puedo respirar", "me desmayé" o "sangra mucho", la
API responde de inmediato con el protocolo de urgencias (911 / Urgencias 24
h) sin consultar al modelo. Así la respuesta más crítica no depende de que
el proveedor del LLM esté disponible ni de lo que el modelo decida.

**El asistente no diagnostica ni receta.** El prompt del sistema lo prohíbe
y el dataset de fine-tuning incluye ejemplos de cómo negarse con amabilidad
y canalizar con el especialista adecuado.

**Fine-tuning vs. modelo servido en producción.** El LoRA (notebook de
Colab) ajusta a `meta-llama/Llama-3.1-8B-Instruct` al tono y formato del
asistente con 42 pares pregunta-respuesta. El endpoint de producción usa
Llama servido por un proveedor externo, sin el adaptador, porque no hay GPU
propia disponible 24/7. El conocimiento de la clínica lo aporta el RAG: si
cambia un precio, basta con editar el `.txt`, sin reentrenar.

**Proveedor de inferencia intercambiable.** `app.py` usa el cliente de
OpenAI, que es compatible con casi todos los proveedores. Se cambia de
proveedor solo con variables de entorno:

| Proveedor | `LLM_BASE_URL` | `LLM_MODEL` (ejemplo) |
|---|---|---|
| OpenRouter (por defecto) | `https://openrouter.ai/api/v1` | `meta-llama/llama-3.3-70b-instruct:free` |
| Groq | `https://api.groq.com/openai/v1` | `llama-3.3-70b-versatile` |
| Hugging Face | `https://router.huggingface.co/v1` | `meta-llama/Llama-3.1-8B-Instruct` |
| Ollama (local) | `http://localhost:11434/v1` | `llama3.2` |

`LLM_MODEL` acepta varios modelos separados por coma: si el primero falla
(límite de uso o modelo retirado), se intenta el siguiente.

**Por qué TF-IDF y no embeddings neuronales.** `sentence-transformers`
carga PyTorch, que excede los 512 MB del plan gratis de Render. TF-IDF
(palabras + n-gramas de caracteres) cumple el mismo propósito con ~160 MB y
tolera errores ortográficos.

**Citas en SQLite.** Las solicitudes se guardan en `citas.db`. En el plan
gratis de Render el disco se borra al reiniciar el servicio, lo cual es
aceptable para la demostración. En producción real se usaría una base de
datos externa (por ejemplo PostgreSQL).

## Estructura del proyecto

```
hospital-rag-llama/
├── app.py                       # API FastAPI: /ask, /citas, /whatsapp, /health
├── rag_utils.py                 # Carga de documentos, chunking, TF-IDF
├── colab_finetune_lora.ipynb    # Fine-tuning con LoRA (42 ejemplos)
├── test_e2e.py                  # 18 pruebas end-to-end
├── requirements.txt
├── Dockerfile
└── data/
    ├── informacion_general.txt      # Ubicación, horarios, pagos, seguros, visitas
    ├── especialidades_y_precios.txt # Consultas, laboratorio, imagen, paquetes
    ├── citas_y_preparacion.txt      # Agendar/cancelar, preparación de estudios
    └── urgencias_y_orientacion.txt  # Protocolo de urgencias, qué especialista
```

## Endpoints

| Método | Ruta | Para qué |
|---|---|---|
| POST | `/ask` | Pregunta del paciente → respuesta JSON |
| POST | `/citas` | Registrar solicitud de cita |
| GET | `/citas` | Ver solicitudes registradas |
| GET | `/meta-whatsapp` | Verificación del webhook de Meta |
| POST | `/meta-whatsapp` | Webhook de Meta (mensajes de WhatsApp) |
| POST | `/whatsapp` | Webhook de Twilio (mensajes de WhatsApp) |
| GET | `/health` | Estado del servicio |
| GET | `/docs` | Documentación interactiva |

Ejemplo:

```bash
curl -X POST "http://localhost:7860/ask" \
  -H "Content-Type: application/json" \
  -d '{"question": "¿Necesito ayuno para la química sanguínea?"}'
```

```json
{
  "answer": "Sí, la química sanguínea requiere ayuno estricto de 8 a 12 horas...",
  "found_context": true,
  "urgent": false,
  "sources": ["citas_y_preparacion.txt", "especialidades_y_precios.txt"],
  "model": "meta-llama/llama-3.3-70b-instruct:free",
  "latency_seconds": 1.9
}
```

## Cómo correrlo en local

```bash
pip install -r requirements.txt
export LLM_API_KEY="tu-clave"            # de openrouter.ai/keys (gratis)
uvicorn app:app --reload --port 7860
```

Abre `http://localhost:7860/docs`.

## Cómo desplegarlo en Render

1. Sube la carpeta a un repositorio público de GitHub.
2. En render.com → New + → Web Service → elige el repositorio. Render
   detecta el `Dockerfile`.
3. Instance Type: **Free**.
4. Environment Variables: `LLM_API_KEY` (y `LLM_BASE_URL` / `LLM_MODEL` si
   no usas OpenRouter).
5. Espera 3-5 minutos. Tu URL será `https://tu-servicio.onrender.com`.

En el plan gratis el servicio "duerme" tras 15 minutos sin uso; la primera
petición después puede tardar 30-50 segundos.

## Cómo conectarlo a WhatsApp (Meta Cloud API)

Usa el número de prueba de Meta for Developers. La lógica del bot (urgencias,
`AGENDAR`, RAG + Llama) es la misma que con Twilio.

1. En developers.facebook.com → tu app → WhatsApp → **API Setup**:
   - Copia el **Phone number ID** y genera un **access token**.
   - En **To**, agrega y verifica tu celular (el número de prueba solo
     puede escribir a hasta 5 números registrados).
2. En Render agrega estas variables de entorno:

   | Variable | Valor |
   |---|---|
   | `META_TOKEN` | El access token |
   | `META_PHONE_ID` | El Phone number ID |
   | `META_VERIFY_TOKEN` | Un texto que tú inventes, por ejemplo `clinica2026` |
   | `META_APP_SECRET` | Opcional: App settings → Basic → App secret. Si existe, se valida la firma de cada mensaje. |

3. En WhatsApp → **Configuration** → Webhook:
   - **Callback URL**: `https://tu-servicio.onrender.com/meta-whatsapp`
   - **Verify token**: el mismo texto de `META_VERIFY_TOKEN`.
   - Clic en **Verify and save** y luego suscríbete al campo **messages**.
4. Escribe desde tu celular al número de prueba: `hola`, `¿cuánto cuesta la
   consulta de pediatría?`, `AGENDAR`.

Notas:
- El token temporal de API Setup caduca en 24 horas. Para la demostración
  genera uno nuevo y actualiza `META_TOKEN` en Render, o crea un token
  permanente con un *System User* en Business Settings.
- Los celulares de México llegan a la API como `521XXXXXXXXXX`; el código
  quita el `1` al contestar, porque Meta solo acepta `52XXXXXXXXXX`.
- Si el bot no contesta, revisa los logs de Render: ahí aparece el error que
  devuelve Meta (token vencido, número no registrado, etc.).

## Alternativa: conectarlo con Twilio Sandbox

1. Crea una cuenta gratis en twilio.com → Messaging → Try it out → Send a
   WhatsApp message.
2. Desde tu WhatsApp envía `join <palabra-clave>` al número del Sandbox.
3. En Sandbox settings → **When a message comes in** pega
   `https://tu-servicio.onrender.com/whatsapp`, método **POST**, y guarda.
4. Escribe al número del Sandbox. Prueba: `hola`, `¿cuánto cuesta la
   consulta de pediatría?`, `AGENDAR`.

Para probar sin Render, corre el servidor en local y exponlo con
`ngrok http 7860`; usa la URL de ngrok + `/whatsapp` en Twilio.

Nota: el bot responde desde el número de Twilio. Para usar un número propio
se necesita la API de WhatsApp Business de Meta.

## Cómo correr las pruebas end-to-end

```bash
export API_URL="https://tu-servicio.onrender.com"   # o http://localhost:7860
python test_e2e.py
```

18 casos: preguntas con respuesta en los documentos, preguntas
reformuladas, orientación por síntoma, detección de urgencias, temas fuera
de los documentos (para verificar que no alucina), entradas raras (saludo,
errores ortográficos, texto muy largo, texto vacío), registro de citas y
health check.

## Cómo actualizar la información

Edita o agrega archivos `.txt`/`.md` en `data/`. Usa encabezados `##` para
separar temas. No requiere cambios de código; solo reinicia el servicio.
