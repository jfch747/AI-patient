#!/usr/bin/env python3
"""
Servidor Flask - Paciente Virtual
Recibe audio WAV desde Unity, transcribe con VOSK,
genera respuesta con Phi-3 + RAG, sintetiza con Piper TTS,
devuelve JSON {reply, emotion, audio_base64}.
"""
import os
import re
import json
import wave
import base64
import tempfile
import subprocess
import torch
import numpy as np
from flask import Flask, request, jsonify
from vosk import Model as VoskModel, KaldiRecognizer
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from sentence_transformers import SentenceTransformer
import faiss

# ---------------------------------------------------------------------------
# Rutas
# ---------------------------------------------------------------------------
BASE_DIR              = "/home/javier/Descargas/extracted_2/Server_stuff"
PATIENT_PROFILE_PATH  = os.path.join(BASE_DIR, "patient_profile.txt")
MODEL_PATH            = os.path.join(BASE_DIR, "phi3_spa")
RAG_SOURCE            = os.path.join(BASE_DIR, "raf_spa.txt")
VOSK_MODEL_PATH       = "/home/javier/Descargas/extracted_2/Server_stuff/vosk-model-small-es-0.42"
PIPER_BIN             = "/home/javier/patient-sim-env/bin/python"
TMP_WAV                = os.path.join(BASE_DIR, "patient_reply.wav")
TMP_TXT                = os.path.join(BASE_DIR, "input.txt")

PIPER_VOICES = {
    "!anxious!": {
        "model":  os.path.join(BASE_DIR, "voz_ansiosa", "model.onnx"),
        "config": os.path.join(BASE_DIR, "voz_ansiosa", "model.onnx.json"),
    },
    "!fear!": {
        "model":  os.path.join(BASE_DIR, "voz_miedo", "model.onnx"),
        "config": os.path.join(BASE_DIR, "voz_miedo", "model.onnx.json"),
    },
    "!anger!": {
        "model":  os.path.join(BASE_DIR, "voz_enojo_esp", "model.onnx"),
        "config": os.path.join(BASE_DIR, "voz_enojo_esp", "model.onnx.json"),
    },
    "!calm!": {
        "model":  os.path.join(BASE_DIR, "voz_tranqui", "model.onnx"),
        "config": os.path.join(BASE_DIR, "voz_tranqui", "model.onnx.json"),
    },
}

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("Dispositivo en uso:", DEVICE)

# ---------------------------------------------------------------------------
# Estado de sesión (en memoria — una sesión a la vez)
# ---------------------------------------------------------------------------
def new_session():
    """Crea un diccionario de sesión limpio (usado en /reset y en el
    reinicio automático tras finalizar una conversación)."""
    return {
        "emotions":      ["!anxious!", "!fear!"],
        "emotion_index": 0,
        "turn_count":    0,
        "all_replies":   [],
        "finished":      False,
    }

session = new_session()

# ---------------------------------------------------------------------------
# Perfil del paciente
# ---------------------------------------------------------------------------
def load_patient_profile(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return f.read().strip()
    except Exception as e:
        print(f"No se pudo cargar el perfil del paciente: {e}")
        return "Perfil del paciente no disponible."

# ---------------------------------------------------------------------------
# Carga del modelo LLM (cascada de 3 intentos)
# ---------------------------------------------------------------------------
def _load_model():
    try:
        m = AutoModelForCausalLM.from_pretrained(
            MODEL_PATH, device_map="auto", torch_dtype=torch.float16)
        print("Modelo cargado con cuantización propia (intento 1)")
        return m
    except (ValueError, RuntimeError) as e1:
        print(f"Intento 1 falló: {e1}")

    try:
        bnb_offload = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True,
            llm_int8_enable_fp32_cpu_offload=True,
        )
        device_map = {"model.embed_tokens": "cpu", "model.norm": "cpu", "lm_head": "cpu"}
        m = AutoModelForCausalLM.from_pretrained(
            MODEL_PATH, quantization_config=bnb_offload, device_map=device_map)
        print("Modelo cargado con CPU offload (intento 2)")
        return m
    except (ValueError, RuntimeError) as e2:
        print(f"Intento 2 falló: {e2}")

    m = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH, device_map="cpu", torch_dtype=torch.float32)
    print("Modelo cargado en CPU (intento 3 — puede ser lento)")
    return m

print("Cargando tokenizador...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

print("Cargando modelo LLM...")
model = _load_model()
model.config.use_cache = False
model.eval()

# ---------------------------------------------------------------------------
# RAG — FAISS
# ---------------------------------------------------------------------------
print("Construyendo índice RAG...")
embedder = SentenceTransformer("all-MiniLM-L6-v2")

if os.path.exists(RAG_SOURCE):
    with open(RAG_SOURCE, "r", encoding="utf-8") as f:
        documents = [line.strip() for line in f if line.strip()]
    print(f"  {len(documents)} documentos cargados")
else:
    documents = ["La paciente se siente ansiosa por su procedimiento y necesita tranquilización."]
    print("  RAG source no encontrado, usando contexto de respaldo")

doc_embeddings = embedder.encode(documents, convert_to_numpy=True)
faiss_index = faiss.IndexFlatL2(doc_embeddings.shape[1])
faiss_index.add(doc_embeddings)

def retrieve(query, k=3):
    if not query:
        return []
    try:
        q_emb = embedder.encode([query], convert_to_numpy=True)
        _, I = faiss_index.search(q_emb, k)
        return [documents[i] for i in I[0] if i < len(documents)]
    except Exception as e:
        print(f"Error en recuperación RAG: {e}")
        return []

# ---------------------------------------------------------------------------
# VOSK — reconocimiento de voz
# ---------------------------------------------------------------------------
print("Cargando modelo VOSK...")
vosk_model = VoskModel(VOSK_MODEL_PATH)
print("  VOSK listo")

def transcribe_wav(wav_bytes: bytes) -> str:
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp.write(wav_bytes)
    import shutil
    shutil.copy(tmp.name, "/home/javier/Descargas/extracted_2/Server_stuff/debug_audio.wav")
    tmp_path = tmp.name
    try:
        with wave.open(tmp_path, "rb") as wf:
            print(f"WAV info — canales: {wf.getnchannels()}, rate: {wf.getframerate()}, frames: {wf.getnframes()}")
            sample_rate = wf.getframerate()
            rec = KaldiRecognizer(vosk_model, sample_rate)
            rec.SetWords(True)
            result_text = []
            while True:
                data = wf.readframes(4000)
                if not data:
                    break
                if rec.AcceptWaveform(data):
                    print(f"Parcial: {rec.Result()}")
                    r = json.loads(rec.Result())
                    result_text.append(r.get("text", ""))
            r = json.loads(rec.FinalResult())
            result_text.append(r.get("text", ""))
        return " ".join(result_text).strip()
    except Exception as e:
        print(f"Error en transcripción VOSK: {e}")
        return ""
    finally:
        os.unlink(tmp_path)

# ---------------------------------------------------------------------------
# Piper TTS — síntesis de voz → base64
# ---------------------------------------------------------------------------
def synthesize_to_base64(text: str, emotion_tag: str) -> str:
    """Genera audio WAV con Piper y lo devuelve como string base64."""
    voice = PIPER_VOICES.get(emotion_tag, PIPER_VOICES["!calm!"])

    with open(TMP_TXT, "w", encoding="utf-8") as f:
        f.write(text)

    cmd = [
        PIPER_BIN, "-m", "piper",
        "--model",       voice["model"],
        "--config",      voice["config"],
        "--output_file", TMP_WAV,
        "--input_file",  TMP_TXT,
    ]

    try:
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            print(f"Error Piper TTS: {result.stderr}")
            return ""
        with open(TMP_WAV, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")
    except Exception as e:
        print(f"Error en síntesis Piper: {e}")
        return ""

# ---------------------------------------------------------------------------
# Generación de respuesta LLM
# ---------------------------------------------------------------------------
def build_prompt(user_text, emotion_tag, context_chunks):
    profile_text = load_patient_profile(PATIENT_PROFILE_PATH)
    notes = " ".join(context_chunks)
    if len(notes) > 500:
        notes = notes[:500] + "..."
    return (
        f"<|system|>\n"
        f"Eres un paciente simulado. Responde SOLO con lo que el paciente diría en voz alta.\n"
        f"REGLAS ESTRICTAS:\n"
        f"- Eres el PACIENTE, no el médico. Nunca des explicaciones médicas, tranquilices al médico ni hables como si tú fueras el profesional.\n"
        f"- Eres un HOMBRE. Usa siempre concordancia de género masculina (ej. 'nervioso', 'listo', 'atrapado', 'preocupado'), NUNCA femenina, sin importar lo que digan otras notas o el contexto.\n"
        f"- Reacciona solo desde tus propios sentimientos, dudas o miedos como paciente (ej. preguntar qué te van a hacer, pedir que te expliquen, decir que tienes miedo).\n"
        f"- No digas frases como 'esto lo hacen profesionales', 'va a mejorar tu calidad de vida' ni nada que suene a que TÚ estás explicando o tranquilizando al médico.\n"
        f"- Máximo 2 oraciones cortas (menos de 20 palabras en total).\n"
        f"- Habla en primera persona, como si estuvieras hablando de verdad. No narres acciones ni gestos (nada de \"sonríe\", \"hace una pausa\", etc.).\n"
        f"- No uses comillas alrededor de lo que dices.\n"
        f"- No repitas, cites ni copies literalmente la historia clínica ni la información relevante: úsalas solo como contexto interno.\n"
        f"- No escribas resultados de laboratorio, símbolos como '>>>' o '<<<', ni texto en mayúsculas tipo reporte.\n"
        f"- No escribas 'Médico:', 'Doctor:', 'Paciente:' ni ningún marcador.\n"
        f"- No escribas guiones (---) ni encabezados.\n"
        f"Historia del paciente: {profile_text}\n"
        f"Información relevante (NO la repitas, solo úsala para orientar tu respuesta): {notes}\n"
        f"Emoción actual: {emotion_tag}<|end|>\n"
        f"<|user|>\n"
        f"El médico dice: ¿Cómo se siente con el procedimiento?<|end|>\n"
        f"<|assistant|>\n"
        f"Tengo miedo, no sé qué me van a hacer. ¿Puede explicarme antes de empezar?<|end|>\n"
        f"<|user|>\n"
        f"El médico dice: {user_text}<|end|>\n"
        f"<|assistant|>\n"
    )

def clean_patient_reply(reply: str, max_sentences=2, max_words=25) -> str:
    cutoff_patterns = [
        r"---\s*(CONTEXTO|HISTORIA|PATIENT|CONTEXT|BACKGROUND)",
        r"El médico dice:", r"El doctor dice:", r"The doctor says:",
        r"Médico:", r"Doctor:", r"<\|",
        r"###\s*(Your task|Instruction|System)", r"^###",
        r">>>.*?<<<",
        r"RESULTADO\s*FINAL",
        r"<\|im_start\|>", r"<\|im_end\|>", r"</\|im_start\|>", r"</\|im_end\|>",
        r"To ensure",  # arranque típico de texto en inglés filtrado
        r"(esto (está|lo) hecho por profesionales)",
        r"(mejorar(á|an)? (nuestra|tu|su) calidad de vida)",
    ]
    for pat in cutoff_patterns:
        match = re.search(pat, reply, re.IGNORECASE)
        if match:
            reply = reply[:match.start()]

    reply = re.sub(r"(?i)(paciente|médico|doctor|patient)\s*:\s*", "", reply)
    reply = re.sub(r"<\|.*?\|>", "", reply)
    # Quita comillas en cualquier parte de la respuesta (el modelo a veces solo
    # entrecomilla fragmentos, no toda la frase).
    reply = re.sub(r'["\'""'']', "", reply)
    # Quita acotaciones escénicas / narración en tercera persona
    reply = re.sub(r"\b(hace|sonríe|sonriendo|sigue sonriendo|aludiendo|gesticulando|suspita|apoya su decisión)\b.*", "", reply, flags=re.IGNORECASE).strip()
    reply = re.sub(r"\s+", " ", reply).strip()

    # Corrección de respaldo: el RAG a veces filtra concordancia femenina aunque
    # el paciente (David) es hombre. Corrige los casos más comunes.
    gender_fixes = {
        r"\bnerviosa\b": "nervioso", r"\bpreocupada\b": "preocupado",
        r"\batrapada\b": "atrapado", r"\bconfundida\b": "confundido",
        r"\bdesconcertada\b": "desconcertado", r"\bcansada\b": "cansado",
        r"\bsegura\b": "seguro", r"\blista\b": "listo",
        r"\bagotada\b": "agotado", r"\basustada\b": "asustado",
        r"\bsola\b": "solo", r"\bdébil\b": "débil",
    }
    for fem, masc in gender_fixes.items():
        reply = re.sub(fem, masc, reply, flags=re.IGNORECASE)

    if not reply:
        return "..."

    # -------------------------------------------------------------------
    # NUEVO: recorte por límite de palabras que no corta a mitad de frase.
    # Antes: se quedaba con las primeras `max_sentences` oraciones y, si
    # eso pasaba de 25 palabras, cortaba en seco en la palabra 25 con
    # "..." (podía partir la idea a la mitad). Ahora:
    #   1. Intenta quedarse con oraciones COMPLETAS que ya quepan en
    #      max_words.
    #   2. Si al agregar la primera oración ya se pasa del límite, la deja
    #      completa igual (mejor una oración entera un poco larga que una
    #      idea cortada), siempre que no sea absurdamente larga.
    #   3. Solo si ninguna oración completa entra ni siquiera de forma
    #      razonable, recorta por palabras completas (nunca a mitad de
    #      palabra) y cierra con "..." como último recurso.
    # -------------------------------------------------------------------
    sentences = re.split(r'(?<=[.!?])\s+', reply)
    short_reply = " ".join(sentences[:max_sentences]).strip()

    words = short_reply.split()
    if len(words) <= max_words:
        return short_reply

    running = []
    for sent in sentences[:max_sentences]:
        candidate_words = " ".join(running + [sent]).split()
        if len(candidate_words) > max_words and running:
            break
        running.append(sent)
        if len(candidate_words) >= max_words:
            break

    if running:
        trimmed = " ".join(running).strip()
        trimmed_words = trimmed.split()
        # Se acepta hasta ~1.4x el límite si así se conserva una oración
        # completa en vez de partirla; evita cortes bruscos en frases un
        # poco largas.
        if re.search(r"[.!?]$", trimmed) and len(trimmed_words) <= int(max_words * 1.4):
            return trimmed

    # Última salida: recorte por palabras completas + "..."
    return " ".join(words[:max_words]) + "..."

def rag_generate(user_text, emotion_tag="!anxious!", max_new_tokens=100) -> str:
    context = retrieve(user_text)
    prompt = build_prompt(user_text, emotion_tag, context)
    inputs = tokenizer(prompt, return_tensors="pt")
    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}

    # Phi-3 chat turns end with <|end|>; stop generation there in addition to the
    # tokenizer's own eos_token_id, otherwise the model keeps talking past its turn.
    end_token_id = tokenizer.convert_tokens_to_ids("<|end|>")
    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    eos_ids = [tokenizer.eos_token_id]
    if end_token_id is not None and end_token_id != tokenizer.unk_token_id:
        eos_ids.append(end_token_id)
    if im_end_id is not None and im_end_id != tokenizer.unk_token_id:
        eos_ids.append(im_end_id)

    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            repetition_penalty=1.15,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=eos_ids,
        )
    reply = tokenizer.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    reply = re.split(r"<\|end\|>|<\|user\|>|<\|system\|>|<\|assistant\|>", reply)[0].strip()
    if re.search(r"Médico:|Doctor:", reply):
        reply = re.split(r"Médico:|Doctor:", reply)[0].strip()
    return clean_patient_reply(reply)

# ---------------------------------------------------------------------------
# Lógica de sesión — turno a turno
# ---------------------------------------------------------------------------
def process_turn(doctor_text: str) -> dict:
    global session

    # En vez de cerrar la conversación cuando ya terminó, reiniciamos la
    # sesión automáticamente y tratamos este turno como el primero de una
    # simulación nueva. Así el paciente virtual puede volver a empezar desde
    # cero sin necesidad de que Unity llame explícitamente a /reset.
    auto_restarted = False
    if session["finished"]:
        session = new_session()
        auto_restarted = True
        print("  [Sesión anterior finalizada → reinicio automático]")

    emo = session["emotions"][session["emotion_index"]]
    reply = rag_generate(doctor_text, emo)
    print(f"  Médico:         {doctor_text}")
    print(f"  Paciente [{emo}]: {reply}")

    session["all_replies"].append(reply)
    session["turn_count"] += 1

    # Rama final: después de !fear! × 3 turnos
    if session["emotion_index"] == 1 and session["turn_count"] >= 3:
        positivos = ["gracias", "bien", "mejor", "entiendo", "acepto",
                     "tranquil", "acuerdo", "firmar", "de acuerdo"]
        negativos = ["no", "enojad", "mal", "equivocad", "ignorar",
                     "salir", "rechaz", "me voy", "no quiero"]

        pos = sum(any(p in r.lower() for p in positivos) for r in session["all_replies"])
        neg = sum(any(n in r.lower() for n in negativos) for r in session["all_replies"])

        if pos >= neg:
            final_emo    = "!calm!"
            final_reply  = "Me siento más tranquilo ahora... Entiendo la situación y estoy dispuesto a firmar el consentimiento."
            final_result = "positivo"
        else:
            final_emo    = "!anger!"
            final_reply  = "Ya no puedo más con esto. Me quiero ir voluntariamente, ya no quiero este procedimiento."
            final_result = "negativo"

        # Marcamos la sesión como terminada para que, en la SIGUIENTE llamada
        # a /chat, process_turn() detecte esto arriba y reinicie todo
        # automáticamente antes de generar la respuesta.
        session["finished"] = True
        print(f"  >>> RESULTADO FINAL: {final_result.upper()} <<<")
        return {"reply": final_reply, "emotion": final_emo,
                "finished": True, "final_result": final_result,
                "auto_restarted": auto_restarted}

    # Cambio de emoción después de 3 turnos
    if session["turn_count"] >= 3:
        session["turn_count"] = 0
        session["emotion_index"] = min(
            session["emotion_index"] + 1, len(session["emotions"]) - 1)
        print(f"  [Cambio de emoción → {session['emotions'][session['emotion_index']]}]")

    return {"reply": reply, "emotion": emo, "finished": False,
            "auto_restarted": auto_restarted}

# ---------------------------------------------------------------------------
# Warmup
# ---------------------------------------------------------------------------
def warmup_model():
    print("\n===== CALENTANDO EL MODELO =====")
    try:
        prompt = build_prompt("Hola", "!calm!", [])
        enc = tokenizer(prompt, return_tensors="pt")
        enc = {k: v.to(DEVICE) for k, v in enc.items()}
        with torch.no_grad():
            model.generate(**enc, max_new_tokens=20, do_sample=False,
                           pad_token_id=tokenizer.eos_token_id)
        print("Modelo listo")
    except Exception as e:
        print("Error en calentamiento:", e)
    print("===== CALENTAMIENTO COMPLETO =====\n")

# ---------------------------------------------------------------------------
# Flask app
# ---------------------------------------------------------------------------
app = Flask(__name__)

@app.route("/chat", methods=["POST"])
def chat():
    # 1. Obtener audio WAV
    if "file" not in request.files:
        return jsonify({"error": "No se recibió archivo de audio (campo 'file')"}), 400

    wav_bytes = request.files["file"].read()

    # 2. Transcribir con VOSK
    doctor_text = transcribe_wav(wav_bytes)
    if not doctor_text:
        return jsonify({"error": "No se pudo transcribir el audio"}), 422

    print(f"\n[/chat] Transcripción: {doctor_text}")

    # 3. Generar respuesta con LLM + RAG (reinicia sola si la sesión anterior
    #    ya había terminado)
    result = process_turn(doctor_text)

    # 4. Sintetizar audio con Piper → base64
    audio_b64 = synthesize_to_base64(result["reply"], result["emotion"])
    if not audio_b64:
        print("  ⚠️ Piper TTS falló — se devuelve respuesta sin audio")

    # 5. Responder a Unity (mismo formato que espera SendWavToServer.cs)
    return jsonify({
        "reply":          result["reply"],
        "emotion":        result["emotion"],
        "audio_base64":   audio_b64,
        "finished":       result.get("finished", False),
        "final_result":   result.get("final_result", None),
        "auto_restarted": result.get("auto_restarted", False),
    })

@app.route("/reset", methods=["POST"])
def reset():
    """Reinicia la sesión manualmente para una nueva simulación."""
    global session
    session = new_session()
    print("[/reset] Sesión reiniciada")
    return jsonify({"status": "ok"})

@app.route("/status", methods=["GET"])
def status():
    """Endpoint de salud — útil para verificar que el servidor está activo."""
    return jsonify({"status": "running", "device": DEVICE})

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    warmup_model()
    print("Servidor escuchando en 0.0.0.0:5000 ...")
    app.run(host="0.0.0.0", port=5000, debug=False)