"""Audio telefónico de Twilio. CUDA y los sintetizadores se cargan bajo demanda."""
import asyncio
import audioop
import base64
from functools import lru_cache
import inspect
import io
import json
import logging
import os
from pathlib import Path
import re
from threading import Lock
import time
import uuid
import wave

from cerebro_ia import normalizar

log = logging.getLogger("uvicorn.error")
RAIZ = Path(__file__).resolve().parent
REPETIR = "No alcancé a distinguir lo que dijiste. ¿Me lo repites?"
SIN_VOZ = "Disculpa, no logré escucharte. ¿Sigues ahí?"
PIDE_PRIMER_PEDIDO = "¿Qué pizza o bebida te gustaría pedir?"
FIN_REINTENTOS = "No logré entenderte. Finalizaré la llamada. Gracias por llamar."
AVISO_IDIOMA = "Te atiendo en español. ¿Puedes repetirlo en español, por favor?"
REPITE_PEDIDO = "Dime un producto a la vez, con su cantidad."
FRASES_FRECUENTES = (
    REPETIR, SIN_VOZ, FIN_REINTENTOS, AVISO_IDIOMA,
    "Perfecto. ¿A nombre de quién registramos el pedido?",
    "Claro, dime qué otra pizza o bebida deseas agregar.",
)
ALUCINACIONES = {
    "suscribete", "subtitulos", "gracias por ver", "gracias por ver el video",
    "like y suscribete", "suscribanse", "subtitulos por la comunidad de amara org",
}

_modelo = None
_hotwords = None
_carga = Lock()
_tts_local = Lock()
_reintentar_tts_en = 0.0


class IdiomaNoAdmitido(ValueError):
    """Se reconoció una intervención hablada en otro idioma."""


def estado_voz():
    return {"modelo": "turbo", "dispositivo": "cuda", "precision": "int8",
            "cargado": _modelo is not None, "hotwords": _hotwords}


def _obtener_modelo():
    global _modelo, _hotwords
    with _carga:
        if _modelo is None:
            from faster_whisper import WhisperModel

            modelo = WhisperModel("turbo", device="cuda", compute_type="int8")
            _hotwords = "hotwords" in inspect.signature(modelo.transcribe).parameters
            _modelo = modelo
    return _modelo


def vocabulario_de_respuesta(sesion):
    if not sesion or sesion.get("estado") not in {"TOMANDO_ORDEN", "CONFIRMANDO"} or any(
        campo in sesion for campo in ("soda_pendiente", "oferta_pendiente", "correccion_pendiente",
                                     "productos_pendientes", "cantidad_pendiente")
    ):
        return ()
    from dialogo import cerebro

    return cerebro.vocabulario_voz.get(sesion.get("pregunta_pendiente"), ())


def vocabulario_para_turno(sesion, productos_menu):
    pendiente = sesion.get("soda_pendiente")
    if pendiente:
        return ", ".join(pendiente["opciones"])
    pistas = vocabulario_de_respuesta(sesion)
    if sesion["estado"] != "TOMANDO_ORDEN":
        return ", ".join(pistas) or None
    palabras = [*pistas, "pizza", "soda", "refresco",
                *(p["nombre"] for p in productos_menu)]
    return ", ".join(dict.fromkeys(palabras))


def _clave(texto):
    return " ".join(re.findall(r"\w+", normalizar(texto)))


def crear_wav(pcm):
    """Envuelve audio PCM16 mono de 8 kHz en un WAV en memoria."""
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as archivo:
        archivo.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
        archivo.writeframes(pcm)
    buffer.seek(0)
    return buffer


def transcribir_local(pcm_bytes, vocabulario=None, sesion=None, *, espanol_fijo=False, beam_size=5):
    """Acepta PCM16 mono a 8 kHz. Un resultado vacío pide repetir sin tocar la orden."""
    # Estimar tiempo de voz sin los silencios conservados para la transcripción.
    marcos = [i for i in range(0, len(pcm_bytes), 320)
              if audioop.rms(pcm_bytes[i:i + 320], 2) >= 240]
    if not marcos:
        return ""
    duracion_hablada = (marcos[-1] - marcos[0] + 320) / 16000
    pico = audioop.max(pcm_bytes, 2)
    ganancia = max(1.0, min(4.0, 23000 / max(1, pico)))
    buffer = crear_wav(audioop.mul(pcm_bytes, 2, ganancia))
    if os.getenv("PIZZERIA_DEBUG_AUDIO") == "1":
        (RAIZ / "ultimo_audio.wav").write_bytes(buffer.getvalue())

    inicio = time.monotonic()
    modelo = _obtener_modelo()
    # Las respuestas breves y las preguntas con vocabulario propio se transcriben en español.
    estado = (sesion or {}).get("estado")
    forzar_es = bool(vocabulario_de_respuesta(sesion)) or (
        espanol_fijo and estado in {"TOMANDO_ORDEN", "CONFIRMANDO"}
    )
    opciones = dict(task="transcribe", language="es" if forzar_es or duracion_hablada < .75 else None,
                    beam_size=beam_size, temperature=0.0, condition_on_previous_text=False,
                    repetition_penalty=1.2, no_repeat_ngram_size=3, no_speech_threshold=.6,
                    vad_filter=True, vad_parameters=dict(threshold=.40, min_speech_duration_ms=80,
                                                        min_silence_duration_ms=400, speech_pad_ms=200))
    if _hotwords and vocabulario:
        opciones["hotwords"] = vocabulario
    segmentos, info = modelo.transcribe(buffer, **opciones)
    confirmando = estado == "CONFIRMANDO"
    partes = []
    descartado = False
    for segmento in segmentos:
        clave = _clave(segmento.text)
        if not clave:
            continue
        if segmento.no_speech_prob <= .65 and segmento.avg_logprob >= -1.1 and clave not in ALUCINACIONES:
            partes.append(segmento.text.strip())
        else:
            descartado = True
    # Una frase incompleta podría haber perdido una condición o una negación.
    texto = "" if confirmando and descartado else " ".join(partes)
    log.info("STT %.2f s | voz %.2f s | idioma %s (%.0f%%)", time.monotonic() - inicio,
             duracion_hablada, info.language, info.language_probability * 100)
    if not texto or info.language == "es":
        return texto

    # Nombres propios y marcas pueden tener pronunciación extranjera legítima.
    clave = _clave(texto)
    opciones_cortas = {_clave(opcion) for opcion in (vocabulario or "").split(",")}
    if clave in opciones_cortas or clave in {"si", "no", "si confirmo"}:
        return texto
    if (sesion or {}).get("estado") == "PIDIENDO_NOMBRE":
        from dialogo import limpiar_nombre
        nombre = limpiar_nombre(texto)
        if nombre and len(nombre.split()) <= 2:
            return texto
    if info.language_probability >= .78:
        raise IdiomaNoAdmitido(info.language)
    return ""


@lru_cache(maxsize=1)
def _motor_local():
    import ctypes as c
    from ctypes.util import find_library

    biblioteca = find_library("espeak-ng")
    if not biblioteca:
        raise RuntimeError("Falta la biblioteca local libespeak-ng")
    motor = c.CDLL(biblioteca)
    frecuencia = motor.espeak_Initialize(2, 0, None, 0x8000)  # síncrono, sin salida de sonido
    if frecuencia <= 0:
        raise RuntimeError("No se pudo abrir la voz local")
    if motor.espeak_SetVoiceByName(b"es-la") and motor.espeak_SetVoiceByName(b"es"):
        raise RuntimeError("Falta la voz en español de eSpeak NG")
    return motor, frecuencia


def _sintetizar_local(texto):
    """Usa la biblioteca instalada de eSpeak NG, sin micrófono, red ni archivos."""
    import ctypes as c

    # eSpeak usa un único motor y callback por proceso, incluso con llamadas concurrentes.
    with _tts_local:
        motor, frecuencia = _motor_local()
        pcm = bytearray()

        @c.CFUNCTYPE(c.c_int, c.c_void_p, c.c_int, c.c_void_p)
        def recibir(muestras, numero, eventos):
            if muestras and numero:
                pcm.extend(c.string_at(muestras, numero * 2))
            return 0

        motor.espeak_SetSynthCallback(recibir)
        try:
            datos = texto.encode("utf-8")
            resultado = motor.espeak_Synth(datos, c.c_size_t(len(datos) + 1), 0, 1, 0, 1, None, None)
            if resultado or not pcm:
                raise RuntimeError("Falló la síntesis local")
        finally:
            motor.espeak_SetSynthCallback(None)
        convertido, _ = audioop.ratecv(bytes(pcm), 2, 1, frecuencia, 8000, None)
        return audioop.lin2ulaw(convertido, 2)


@lru_cache(maxsize=48)
def generar_audio_ulaw(texto):
    """Devuelve μ-law crudo; la caché de proceso se vacía al cerrar el servidor."""
    global _reintentar_tts_en
    if os.getenv("PIZZERIA_VOZ_LOCAL") != "1" and time.monotonic() >= _reintentar_tts_en:
        try:
            from gtts import gTTS
            from pydub import AudioSegment

            mp3 = io.BytesIO()
            gTTS(text=texto, lang="es", tld="com.mx", lang_check=False,
                 timeout=(1.5, 2.5)).write_to_fp(mp3)
            mp3.seek(0)
            audio = AudioSegment.from_file(mp3, format="mp3")
            pcm = audio.set_frame_rate(8000).set_channels(1).set_sample_width(2).raw_data
            if not pcm:
                raise ValueError("La síntesis devolvió audio vacío")
            return audioop.lin2ulaw(pcm, 2)
        except Exception as error:
            _reintentar_tts_en = time.monotonic() + 60
            log.warning("TTS en línea no disponible (%s). Se usará la voz local.", type(error).__name__)
    return _sintetizar_local(texto)


def preparar_voz(*frases_adicionales):
    """Precalienta CUDA, el detector de voz y las respuestas frecuentes en este proceso."""
    muestra = (RAIZ / "audio_respaldo" / "pedido_guardado.ulaw").read_bytes()
    transcribir_local(audioop.ulaw2lin(muestra, 2))
    for frase in (*FRASES_FRECUENTES, *frases_adicionales):
        generar_audio_ulaw(frase)
    return estado_voz()


async def esperar_inicio_stream(websocket):
    from starlette.websockets import WebSocketDisconnect

    limite = time.monotonic() + 8
    while (restante := limite - time.monotonic()) > 0:
        try:
            evento = json.loads(await asyncio.wait_for(websocket.receive_text(), restante))
        except (TimeoutError, WebSocketDisconnect):
            return None
        tipo = evento.get("event")
        if tipo == "stop":
            return None
        if tipo == "start":
            datos = evento["start"]
            return {
                "stream_sid": datos["streamSid"],
                "telefono": (datos.get("customParameters") or {}).get("telefono") or "Desconocido",
            }
    return None


async def enviar_media(websocket, stream_sid, ulaw):
    await websocket.send_json({"event": "media", "streamSid": stream_sid,
                               "media": {"payload": base64.b64encode(ulaw).decode("ascii")}})


async def enviar_audio_y_esperar(
    websocket, stream_sid, texto, pedido_guardado=False, *, tiempos=None, prerroll=None,
):
    from starlette.websockets import WebSocketDisconnect

    inicio = time.monotonic()
    cerrar = False
    try:
        ulaw = await asyncio.to_thread(generar_audio_ulaw, texto)
    except Exception as error:
        log.error("No hay síntesis disponible (%s). Se reproducirá el aviso grabado.", type(error).__name__)
        archivo = "pedido_guardado.ulaw" if pedido_guardado else "servicio_no_disponible.ulaw"
        ulaw = (RAIZ / "audio_respaldo" / archivo).read_bytes()
        cerrar = True
    marca = uuid.uuid4().hex
    await enviar_media(websocket, stream_sid, ulaw)
    if tiempos is not None:
        tiempos["envio"] = time.monotonic()
    await websocket.send_json({"event": "mark", "streamSid": stream_sid, "mark": {"name": marca}})
    log.info("TTS listo y enviado en %.2f s | locución %.2f s", time.monotonic() - inicio, len(ulaw) / 8000)
    limite = time.monotonic() + len(ulaw) / 8000 + 3
    ultimas_tramas = bytearray()
    while (restante := limite - time.monotonic()) > 0:
        try:
            evento = json.loads(await asyncio.wait_for(websocket.receive_text(), restante))
        except TimeoutError:
            break
        except WebSocketDisconnect:
            return False
        if evento.get("event") == "stop":
            return False
        if evento.get("event") == "mark" and evento.get("mark", {}).get("name") == marca:
            if tiempos is not None:
                tiempos["marca"] = time.monotonic()
            if prerroll is not None and not cerrar:
                prerroll.extend(ultimas_tramas)
            break
        if prerroll is not None and evento.get("event") == "media":
            ultimas_tramas.extend(base64.b64decode(evento["media"]["payload"]))
            del ultimas_tramas[:-2000]  # 250 ms de μ-law a 8 kHz
    return not cerrar


async def capturar_turno_voz(websocket, estado_stream, *, espera_segundos=7):
    from starlette.websockets import WebSocketDisconnect

    # Los límites se calculan por muestras, incluso si el paquete no dura 20 ms.
    pre_buffer = bytearray(audioop.ulaw2lin(estado_stream.pop("prerroll", b""), 2))
    grabado = bytearray()
    voz = pausa = espera = 0
    minimo_voz = 1280  # 80 ms de PCM16 a 8 kHz
    ruido = 80
    maximo_espera = espera_segundos * 16000
    limite_escucha = time.monotonic() + espera_segundos + 1
    limite_frase = limite_escucha
    while (restante := (limite_frase if voz >= minimo_voz else limite_escucha) - time.monotonic()) > 0:
        try:
            evento = json.loads(await asyncio.wait_for(websocket.receive_text(), restante))
        except TimeoutError:
            break
        except WebSocketDisconnect:
            return None, False
        tipo = evento.get("event")
        if tipo == "stop":
            return None, False
        if tipo != "media":
            continue
        pcm = audioop.ulaw2lin(base64.b64decode(evento["media"]["payload"]), 2)
        if not pcm:
            continue
        rms = audioop.rms(pcm, 2)
        hay_voz = rms >= max(260, min(750, ruido * 2.2))
        if not grabado:
            if not hay_voz:
                ruido = .90 * ruido + .10 * rms
                pre_buffer.extend(pcm)
                del pre_buffer[:-4000]  # 250 ms de PCM mono de 16 bits a 8 kHz
                espera += len(pcm)
                if espera >= maximo_espera:
                    break
                continue
            grabado.extend(pre_buffer)
            limite_frase = time.monotonic() + 10

        grabado.extend(pcm)
        if hay_voz:
            ultima_voz = time.monotonic()
            voz += len(pcm)
            pausa = 0
        else:
            pausa += len(pcm)
        if pausa >= 9600 or len(grabado) >= 9 * 16000:
            if voz >= minimo_voz:
                break
            # Un clic o un soplido puede superar el umbral sin constituir un turno.
            # Descarta ese fragmento y conserva el tiempo que aún queda para hablar.
            espera += len(grabado) - len(pre_buffer)
            pre_buffer = grabado[-4000:]
            grabado.clear()
            voz = pausa = 0
            if espera >= maximo_espera:
                break
    if voz < minimo_voz:
        return None, True
    if "tiempos" in estado_stream:
        estado_stream["tiempos"]["fin_voz"] = ultima_voz
    return bytes(grabado), True
