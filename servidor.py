import base64
import json
import wave
import audioop
import random
import asyncio
import speech_recognition as sr
from gtts import gTTS
from pydub import AudioSegment
from fastapi import FastAPI, WebSocket, Request
from fastapi.responses import HTMLResponse
from cerebro_ia import ClasificadorNaiveBayes

app = FastAPI()

ia_restaurante = ClasificadorNaiveBayes("dataset.json")
reconocedor = sr.Recognizer()

with open("dataset.json", 'r', encoding='utf-8') as f:
    datos_intenciones = json.load(f)['intenciones']

# --- MENÚ INTELIGENTE CON METADATOS Y SINÓNIMOS ---
MENU = {
    "pepperoni": {"tipo": "pizza", "precio": 150},
    "hawaiana": {"tipo": "pizza", "precio": 160},
    "hawaianas": {"tipo": "pizza", "precio": 160},
    "queso": {"tipo": "pizza", "precio": 130},
    "mexicana": {"tipo": "pizza", "precio": 170},
    "carnes": {"tipo": "pizza", "precio": 180},
    "refresco": {"tipo": "bebida", "precio": 40},
    "refrescos": {"tipo": "bebida", "precio": 40},
    "coca": {"tipo": "bebida", "precio": 40},
    "soda": {"tipo": "bebida", "precio": 40},
    "agua": {"tipo": "bebida", "precio": 20},
    "aguas": {"tipo": "bebida", "precio": 20}
}

NUMEROS = {
    "un": 1, "una": 1, "uno": 1, "dos": 2, "tres": 3, "par": 2,
    "cuatro": 4, "cinco": 5, "seis": 6, "siete": 7, "ocho": 8, "nueve": 9, "diez": 10
}

def calcular_pedido(texto_cliente):
    palabras = texto_cliente.lower().split()
    total = 0
    pizzas = []
    bebidas = []
    cantidad_actual = 1 
    
    for palabra in palabras:
        if palabra in NUMEROS:
            cantidad_actual = NUMEROS[palabra]
            
        elif palabra in MENU:
            item = MENU[palabra]
            subtotal = cantidad_actual * item["precio"]
            total += subtotal
            
            nombre_articulo = palabra if not palabra.endswith('s') else palabra[:-1]
            
            if item["tipo"] == "pizza":
                pizzas.append(f"{cantidad_actual} de {nombre_articulo}")
            elif item["tipo"] == "bebida":
                bebidas.append(f"{cantidad_actual} {nombre_articulo}")
                
            cantidad_actual = 1 
            
    return pizzas, bebidas, total

def obtener_respuesta(intencion):
    for intent in datos_intenciones:
        if intent['tag'] == intencion:
            return random.choice(intent['respuestas'])
    return "Disculpa, no entendí tu petición."

@app.get("/")
def raiz():
    return {"estado": "Servidor de pizzería activo"}

@app.post("/twiml")
async def responder_llamada(request: Request):
    host = request.headers.get("host")
    xml_respuesta = f"""<Response>
        <Say language="es-MX">Bienvenido a la pizzería. Diga su orden y espere en la línea.</Say>
        <Connect>
            <Stream url="wss://{host}/stream" />
        </Connect>
        <Pause length="30"/> 
    </Response>"""
    return HTMLResponse(content=xml_respuesta, media_type="application/xml")

@app.websocket("/stream")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    print("\n[!] Llamada conectada. Iniciando conversación multi-turno...")
    
    stream_sid = None
    
    # --- CARRITO DE COMPRAS DE LA SESIÓN ---
    ticket_pizzas = []
    ticket_bebidas = []
    ticket_total = 0
    
    try:
        while True:
            audio_data = bytearray()
            paquetes_recibidos = 0
            LIMITE_PAQUETES = 250 # ~5 segundos por turno
            
            print("\n[*] Escuchando al cliente...")
            
            while paquetes_recibidos < LIMITE_PAQUETES:
                try:
                    mensaje = await websocket.receive_text()
                    datos = json.loads(mensaje)
                    
                    if datos['event'] == 'start':
                        stream_sid = datos['start']['streamSid']
                    elif datos['event'] == 'media':
                        payload = base64.b64decode(datos['media']['payload'])
                        audio_data.extend(payload)
                        paquetes_recibidos += 1
                    elif datos['event'] == 'stop':
                        break
                except Exception:
                    break
                    
            if not audio_data:
                break
                
            print("[*] Procesando IA...")
            
            with wave.open("audio_cliente.wav", "wb") as wav_file:
                wav_file.setnchannels(1)
                wav_file.setsampwidth(2)
                wav_file.setframerate(8000)
                pcm_data = audioop.ulaw2lin(audio_data, 2)
                wav_file.writeframes(pcm_data)
                
            texto_cliente = ""
            with sr.AudioFile("audio_cliente.wav") as source:
                audio_grabado = reconocedor.record(source)
                try:
                    texto_cliente = reconocedor.recognize_google(audio_grabado, language="es-MX")
                    print(f"🗣️ Cliente dijo: '{texto_cliente}'")
                except sr.UnknownValueError:
                    texto_cliente = "silencio"
                    print("❌ Silencio o ruido detectado.")
            
            # --- NUEVO CONTROL DE FLUJO ---
            if texto_cliente == "silencio":
                respuesta_texto = "Disculpa, no logré escucharte bien. ¿Sigues ahí?"
                print("🧠 Intención: SILENCIO (Interceptado)")
            else:
                intencion = ia_restaurante.predecir(texto_cliente)
                print(f"🧠 Intención: {intencion.upper()}")
                
                if intencion == "ordenar":
                    pizzas, bebidas, total_pagar = calcular_pedido(texto_cliente)
                    
                    if total_pagar > 0:
                        ticket_pizzas.extend(pizzas)
                        ticket_bebidas.extend(bebidas)
                        ticket_total += total_pagar
                        
                        mensaje = "Anotado. "
                        if pizzas:
                            mensaje += f"Agregué {', y '.join(pizzas)}. "
                        if bebidas:
                            mensaje += f"Y {', y '.join(bebidas)}. "
                        
                        mensaje += f"Tu cuenta va en {ticket_total} pesos. ¿Te gustaría agregar algo más?"
                        respuesta_texto = mensaje
                    else:
                        # Si el cliente no dice qué sabor quiere, la IA ahora lo guía
                        respuesta_texto = "Entendí que quieres ordenar, pero no escuché el sabor. Tenemos de pepperoni, hawaiana, queso, mexicana o carnes. ¿De cuál te preparo?"
                        
                elif intencion == "saludo":
                    respuesta_texto = obtener_respuesta(intencion)
                    
                elif intencion == "despedida":
                    if ticket_total > 0:
                        respuesta_texto = f"Perfecto. El total final de tu pedido es de {ticket_total} pesos. Comenzamos a prepararlo. ¡Gracias por tu compra y hasta luego!"
                    else:
                        respuesta_texto = obtener_respuesta(intencion)
            
            print(f"🤖 Respuesta de la IA: '{respuesta_texto}'")
            
            tts = gTTS(text=respuesta_texto, lang='es', tld='com.mx')
            tts.save("respuesta.mp3")
            
            audio_tts = AudioSegment.from_mp3("respuesta.mp3")
            audio_tts = audio_tts.set_frame_rate(8000).set_channels(1).set_sample_width(2)
            ulaw_respuesta = audioop.lin2ulaw(audio_tts.raw_data, 2)
            payload_respuesta = base64.b64encode(ulaw_respuesta).decode('utf-8')
            
            if stream_sid:
                await websocket.send_text(json.dumps({
                    "event": "media",
                    "streamSid": stream_sid,
                    "media": {"payload": payload_respuesta}
                }))
                
                tiempo_espera = len(respuesta_texto) / 12.0 + 1.0 
                await asyncio.sleep(tiempo_espera)
            
            # Solo cortamos la llamada si realmente se despidió
            if texto_cliente != "silencio" and intencion == "despedida":
                break
                
    except Exception as e:
        print(f"Error o desconexión: {e}")
    finally:
        print("[!] Fin de la interacción. Conexión cerrada.\n")