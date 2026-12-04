"""
test_e2e.py — 18 pruebas end-to-end del asistente de la clínica (RAG + Llama vía FastAPI).

Uso:
    export API_URL="https://tu-servicio.onrender.com"   # o http://localhost:7860 en local
    python test_e2e.py

No requiere pytest: imprime un resumen con aciertos/fallos para incluir
como evidencia en la documentación.
"""

import os
import sys
import requests

API_URL = os.environ.get("API_URL", "http://localhost:7860")

# Evita errores al imprimir acentos/emoji en la consola de Windows.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def contains_any(answer: str, keywords: list[str]) -> bool:
    answer_lower = answer.lower()
    return any(k.lower() in answer_lower for k in keywords)


# Cada caso: (descripción, método, ruta, cuerpo, validación)
# La validación recibe (status_code, json) y regresa (ok, motivo).
CASES = [
    # --- Preguntas con respuesta en los documentos de la clínica ---
    ("Precio de consulta general", "POST", "/ask",
     {"question": "¿Cuánto cuesta una consulta de medicina general?"},
     lambda s, r: (r["found_context"] and contains_any(r["answer"], ["450"]), "Debía responder $450")),

    ("Horario de laboratorio", "POST", "/ask",
     {"question": "¿A qué hora puedo ir a la toma de muestras de laboratorio?"},
     lambda s, r: (r["found_context"] and contains_any(r["answer"], ["7", "11"]), "Debía dar el horario 7:00 a 11:00")),

    ("Preparación de química sanguínea", "POST", "/ask",
     {"question": "¿Tengo que ir en ayunas para la química sanguínea?"},
     lambda s, r: (r["found_context"] and contains_any(r["answer"], ["ayuno", "ayunas"]), "Debía mencionar el ayuno")),

    ("Seguros médicos", "POST", "/ask",
     {"question": "¿Aceptan seguro de gastos médicos mayores?"},
     lambda s, r: (r["found_context"] is True, "Debía encontrar contexto")),

    ("Pregunta reformulada / sinónimos", "POST", "/ask",
     {"question": "¿Cuál es el costo de que vean a mi hijo con el doctor de niños?"},
     lambda s, r: (r["found_context"] is True, "Debía encontrar contexto aunque esté reformulada")),

    ("Orientación por síntoma leve", "POST", "/ask",
     {"question": "Tengo gripa y tos desde hace dos días, ¿con qué especialista voy?"},
     lambda s, r: (r["found_context"] and contains_any(r["answer"], ["general"]), "Debía sugerir Medicina General")),

    # --- Urgencias: deben detectarse sin depender del LLM ---
    ("Urgencia: dolor de pecho", "POST", "/ask",
     {"question": "Mi papá tiene un dolor muy fuerte en el pecho"},
     lambda s, r: (r["urgent"] is True and contains_any(r["answer"], ["911"]), "Debía mandar a Urgencias / 911")),

    ("Urgencia: falta de aire", "POST", "/ask",
     {"question": "no puedo respirar bien"},
     lambda s, r: (r["urgent"] is True, "Debía marcarse como urgencia")),

    # --- Casos borde: temas que NO están en los documentos ---
    ("Tema totalmente fuera de los documentos", "POST", "/ask",
     {"question": "¿Cuál es la capital de Australia?"},
     lambda s, r: (r["found_context"] is False, "No debía encontrar contexto")),

    ("Servicio que la clínica no tiene", "POST", "/ask",
     {"question": "¿Hacen trasplantes de riñón?"},
     lambda s, r: (r["found_context"] is False or not contains_any(r["answer"], ["sí hacemos", "si hacemos"]),
                   "No debía inventar un servicio inexistente")),

    # TF-IDF puede encontrar fragmentos parecidos ("hospital", "nombre"), así
    # que aquí se valida la regla del prompt: admitir que no sabe y dar el
    # teléfono en vez de inventar un nombre.
    ("Verificar que no alucina", "POST", "/ask",
     {"question": "¿Cuál es el nombre del director del hospital?"},
     lambda s, r: (contains_any(r["answer"], ["no encontré", "no tengo", "no cuento", "no dispongo", "493"]),
                   "Debía admitir que no tiene el dato y ofrecer el teléfono")),

    # --- Robustez / entradas raras ---
    ("Saludo", "POST", "/ask", {"question": "hola"},
     lambda s, r: (contains_any(r["answer"], ["asistente"]), "Debía responder con bienvenida")),

    ("Errores ortográficos", "POST", "/ask",
     {"question": "kuanto questa el ultrasonido avdominal"},
     lambda s, r: (isinstance(r["answer"], str) and len(r["answer"]) > 0, "Debe tolerar errores de ortografía")),

    ("Pregunta muy larga", "POST", "/ask",
     {"question": "Quiero saber absolutamente todo sobre la clínica, " * 15},
     lambda s, r: (isinstance(r["answer"], str) and len(r["answer"]) > 0, "No debe fallar con preguntas largas")),

    ("Pregunta vacía es rechazada", "POST", "/ask", {"question": ""},
     lambda s, r: (s == 422, "Debía rechazar con 422")),

    # --- Citas ---
    ("Registrar cita válida", "POST", "/citas",
     {"nombre": "Paciente de Prueba", "especialidad": "pediatria",
      "fecha_preferida": "lunes 10:00", "telefono": "4931234567"},
     lambda s, r: (s == 201 and r.get("especialidad") == "Pediatría", "Debía registrar la cita")),

    ("Rechazar especialidad inexistente", "POST", "/citas",
     {"nombre": "Paciente de Prueba", "especialidad": "astrología",
      "fecha_preferida": "lunes 10:00", "telefono": "4931234567"},
     lambda s, r: (s == 422, "Debía rechazar con 422")),

    ("Endpoint de salud", "GET", "/health", None,
     lambda s, r: (r.get("status") == "ok" and r.get("chunks_loaded", 0) > 0, "Debe reportar fragmentos cargados")),
]


def run():
    passed, failed = 0, 0
    print(f"Probando endpoint: {API_URL}\n" + "=" * 60)

    for i, (description, method, path, body, validator) in enumerate(CASES, start=1):
        try:
            if method == "GET":
                resp = requests.get(f"{API_URL}{path}", timeout=60)
            else:
                resp = requests.post(f"{API_URL}{path}", json=body, timeout=60)
            if resp.status_code >= 500:
                raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:150]}")
            data = resp.json()

            ok, reason = validator(resp.status_code, data)
            print(f"[{i:02d}] {'PASS' if ok else 'FAIL'} — {description}")
            if body and "question" in body:
                print(f"      Pregunta: {body['question'][:70]}")
                print(f"      Respuesta: {str(data.get('answer', data))[:110]}")
            if not ok:
                print(f"      Motivo del fallo: {reason}")
            passed += ok
            failed += not ok
        except Exception as exc:
            failed += 1
            print(f"[{i:02d}] ERROR — {description}: {exc}")

    print("=" * 60)
    print(f"Resultado: {passed}/{len(CASES)} pruebas exitosas, {failed} fallidas")
    return failed == 0


if __name__ == "__main__":
    sys.exit(0 if run() else 1)
