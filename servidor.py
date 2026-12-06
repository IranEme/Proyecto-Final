"""Servidor del asistente telefónico y del panel de la cocina."""
import asyncio
from contextlib import asynccontextmanager
from html import escape
import json
import logging
import os
from pathlib import Path
import time
from urllib.parse import parse_qs

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, Response
from starlette.websockets import WebSocketState

import database
import dialogo
import voz


log = logging.getLogger("uvicorn.error")
PANEL = Path(__file__).with_name("panel.html")


@asynccontextmanager
async def ciclo_de_vida(app):
    database.inicializar_db()
    if os.getenv("PIZZERIA_PRECALENTAR") == "1":
        try:
            await asyncio.to_thread(voz.preparar_voz, dialogo.SALUDO_INICIAL)
        except Exception:
            log.exception("Falló la preparación de voz. El panel sigue disponible.")
    yield


app = FastAPI(title="Asistente Telefónico Pizzería IA", lifespan=ciclo_de_vida)


@app.get("/")
def raiz():
    info = voz.estado_voz()
    return {
        "estado": "Servidor de pizzería activo",
        "whisper_hotwords": info["hotwords"],
        "voz": info,
    }


@app.get("/ordenes")
def listar_ordenes():
    ordenes = database.obtener_ultimas_ordenes(100, incluir_activas=True)
    for orden in ordenes:
        digitos = "".join(c for c in (orden["telefono"] or "") if c in "0123456789")
        orden["telefono"] = digitos[-4:] if len(digitos) >= 4 else None
    return {"ordenes": ordenes}


@app.patch("/ordenes/{orden_id}/estado")
async def cambiar_estado_orden(orden_id: int, request: Request):
    try:
        datos = await request.json()
    except (json.JSONDecodeError, UnicodeDecodeError):
        raise HTTPException(400, "El cuerpo de la solicitud no es válido.")

    nuevo_estado = datos.get("estado") if isinstance(datos, dict) else None

    try:
        estado = database.actualizar_estado_orden(orden_id, nuevo_estado)
    except LookupError as error:
        raise HTTPException(404, str(error))
    except ValueError as error:
        raise HTTPException(409, str(error))

    return {"ok": True, "orden_id": orden_id, "estado": estado}


@app.get("/panel", response_class=HTMLResponse)
def panel_cocina():
    return FileResponse(PANEL, media_type="text/html")


@app.post("/twiml")
async def responder_llamada(request: Request):
    cuerpo = (await request.body()).decode("utf-8", errors="ignore")
    parametros = parse_qs(cuerpo, keep_blank_values=True)
    host = escape(request.headers.get("host") or request.url.netloc, quote=True)
    telefono = parametros.get("From", ["Desconocido"])[0]

    xml = f"""<Response>
        <Connect>
            <Stream url="wss://{host}/stream">
                <Parameter name="telefono" value="{escape(telefono, quote=True)}" />
            </Stream>
        </Connect>
        <Hangup/>
    </Response>"""

    return Response(content=xml, media_type="application/xml")


def registrar_tiempos_turno(numero, tiempos, resultado):
    tramos = (
        ("captura", "fin_voz", "captura"),
        ("STT", "captura", "stt"),
        ("diálogo", "stt", "dialogo"),
        ("TTS y envío", "dialogo", "envio"),
        ("fin de voz a envío", "fin_voz", "envio"),
        ("envío a marca", "envio", "marca"),
    )
    partes = [
        f"{nombre}={tiempos[fin] - tiempos[inicio]:.3f}s"
        for nombre, inicio, fin in tramos if inicio in tiempos and fin in tiempos
    ]
    log.info("Turno %d | %s | %s", numero, resultado, " | ".join(partes))


@app.websocket("/stream")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    sesion = dialogo.nueva_sesion(por_voz=True)
    registrar_ensayo = websocket.scope.get("registrar_turno_ensayo")
    reintentos_audio = reintentos_dialogo = numero = 0

    try:
        stream = await voz.esperar_inicio_stream(websocket)
        if stream is None:
            return
        inicio_pedido = bytearray()
        if not await voz.enviar_audio_y_esperar(
            websocket, stream["stream_sid"], dialogo.SALUDO_INICIAL, prerroll=inicio_pedido,
        ):
            return
        stream["prerroll"] = inicio_pedido
        sesion["telefono"] = stream["telefono"]
        mapa, productos = database.obtener_menu_activo()
        while True:
            numero += 1
            tiempos = {}
            stream["tiempos"] = tiempos
            pcm, activo = await voz.capturar_turno_voz(
                websocket, stream, espera_segundos=10 if numero == 1 else 7,
            )
            if not activo:
                break
            tiempos["captura"] = time.monotonic()

            terminar = False
            texto = ""
            respuesta = voz.SIN_VOZ
            resultado = "sin voz detectada"
            if pcm:
                resultado = "audio sin transcripción utilizable"
                try:
                    texto = await asyncio.to_thread(
                        voz.transcribir_local, pcm,
                        voz.vocabulario_para_turno(sesion, productos), sesion,
                    )
                    respuesta = voz.REPETIR
                except voz.IdiomaNoAdmitido:
                    respuesta = voz.AVISO_IDIOMA
                    resultado = "idioma no admitido"
                except Exception:
                    log.exception("No se pudo transcribir la llamada.")
                    respuesta = "El servicio de voz no está disponible en este momento. Gracias por llamar."
                    resultado = "error de transcripción"
                    terminar = True
                tiempos["stt"] = time.monotonic()

            if texto:
                reintentos_audio = 0
                respuesta, terminar = dialogo.procesar_intervencion(texto, sesion, mapa, productos)
                if sesion["turno_comprendido"]:
                    resultado = "texto interpretado"
                    reintentos_dialogo = 0
                else:
                    resultado = "texto sin comprender"
                    reintentos_dialogo += 1
                    if reintentos_dialogo == 2 and sesion["estado"] == "TOMANDO_ORDEN":
                        respuesta = f"{respuesta} {voz.REPITE_PEDIDO}"
                    if reintentos_dialogo >= 3:
                        respuesta = voz.FIN_REINTENTOS
                        terminar = True
            elif not terminar:
                reintentos_audio += 1
                if reintentos_audio >= 3:
                    respuesta = voz.FIN_REINTENTOS
                    terminar = True
                elif numero == 1 and respuesta in {voz.SIN_VOZ, voz.REPETIR}:
                    respuesta = voz.PIDE_PRIMER_PEDIDO

            tiempos["dialogo"] = time.monotonic()
            if registrar_ensayo is not None:
                await asyncio.to_thread(registrar_ensayo, numero, pcm, {
                    "transcripcion": texto,
                    "respuesta_prevista": respuesta,
                    "resultado": resultado,
                    "estado": sesion["estado"],
                    "pregunta_pendiente": sesion["pregunta_pendiente"],
                    "carrito": sesion["carrito"],
                    "pedido_guardado": sesion["estado"] == "FINALIZADO",
                    "transcripcion_ms": round((tiempos["stt"] - tiempos["captura"]) * 1000)
                    if "stt" in tiempos else None,
                })
            # En modo de ensayo, conserva el comienzo de un pedido que continúa
            # después de la locución. Las confirmaciones requieren un turno nuevo.
            prerroll = None
            if (
                os.getenv("PIZZERIA_AUDIO_ANTICIPADO") == "1"
                and sesion["estado"] == "TOMANDO_ORDEN"
                and sesion["pregunta_pendiente"] in {"AGREGAR_MAS", "ELEGIR_PRODUCTO"}
                and not any(k.endswith("_pendiente") for k in sesion if k != "pregunta_pendiente")
            ):
                prerroll = bytearray()
            sigue = await voz.enviar_audio_y_esperar(
                websocket, stream["stream_sid"], respuesta,
                pedido_guardado=sesion["estado"] == "FINALIZADO",
                tiempos=tiempos, prerroll=prerroll,
            )
            registrar_tiempos_turno(numero, tiempos, resultado)
            if prerroll:
                stream["prerroll"] = prerroll
            if terminar or not sigue:
                break

    except WebSocketDisconnect:
        return
    except Exception:
        log.exception("Falló la atención de una llamada.")
    finally:
        if websocket.client_state == WebSocketState.CONNECTED:
            try:
                await websocket.close()
            except WebSocketDisconnect:
                pass
