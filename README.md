# Asistente telefónico para pizzería

Asistente de voz en español que recibe llamadas, toma pedidos de pizzas y bebidas para recoger y los envía a un panel de cocina. El cliente puede consultar el menú y los precios, corregir el carrito y confirmar el pedido. Tras la confirmación, el asistente guarda la orden en SQLite y comunica el folio y el total en pesos mexicanos.

## Ejecutar el panel en local

Usa **Python 3.12**, que incluye el módulo `audioop` utilizado por el proyecto. [Documentación de Python](https://docs.python.org/3/library/audioop.html).

```bash
git clone https://github.com/IranEme/Proyecto-Final.git
cd Proyecto-Final
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install fastapi 'uvicorn[standard]'
python -m uvicorn servidor:app --host 127.0.0.1 --port 8000
```

Abre el [panel de cocina](http://127.0.0.1:8000/panel) para consultar pedidos y actualizar su estado. Cada pedido pasa de pendiente a preparando, listo y entregado. También se puede cancelar antes de entregarlo. La [documentación de la API](http://127.0.0.1:8000/docs) está disponible en `/docs`.

El servidor crea `pizzeria.db` con el menú inicial. El panel funciona sin Twilio ni GPU y se muestra vacío hasta que se registra un pedido.

## Recibir llamadas con Twilio

1. En el entorno virtual, instala las dependencias de voz con `python -m pip install -r requirements.txt`. La transcripción usa **faster-whisper** con el modelo `turbo` en una GPU NVIDIA (`cuda`, `int8`). Configura CUDA 12 con cuBLAS y cuDNN 9 para CTranslate2. La primera carga descarga el modelo si aún no está en caché. [Requisitos de GPU de faster-whisper](https://github.com/SYSTRAN/faster-whisper#gpu).
2. En Debian o Ubuntu, ejecuta `sudo apt install ffmpeg libespeak-ng1` para habilitar la conversión de la voz en línea de gTTS y la síntesis local de respaldo con eSpeak NG.
3. Con el servidor en ejecución y el agente ngrok configurado, abre el túnel en otra terminal. La política incluida limita el acceso público a `POST /twiml` y `GET /stream`. [Configuración de políticas de ngrok](https://ngrok.com/docs/gateway/traffic-policy/getting-started/agent-endpoints).

   ```bash
   ngrok http 8000 --traffic-policy-file politica_ngrok.json
   ```

4. En la configuración de voz de tu número de Twilio, selecciona **Webhook** para las llamadas entrantes, usa el método **POST** y pega la URL HTTPS de ngrok seguida de `/twiml`. El servidor devuelve TwiML que abre el WebSocket bidireccional `/stream`. [Documentación de Twilio Media Streams](https://www.twilio.com/docs/voice/media-streams).
5. Llama al número, pide «Dos pizzas de pepperoni y una Coca-Cola» y sigue las indicaciones. Cuando el asistente lea el resumen, di «Sí, confirmo». El pedido aparecerá en el panel local.

`PIZZERIA_VOZ_LOCAL=1` fuerza eSpeak NG. `PIZZERIA_PRECALENTAR=1` carga Whisper y prepara las respuestas frecuentes al arrancar. El panel está previsto para uso local. Antes de usar la integración con llamadas reales en producción, agrega validación de las firmas de Twilio. [Requisitos de seguridad de Twilio Media Streams](https://www.twilio.com/docs/voice/media-streams#communicate-with-twilios-media-servers).

## Probar el reconocimiento por texto

El clasificador usa Naive Bayes y aprende de los ejemplos de `dataset.json`. Para probar una frase y evaluar la extracción de productos y cantidades sin realizar llamadas, ejecuta:

```bash
python cerebro_ia.py probar 'Quiero dos pizzas de pepperoni y una coca'
python cerebro_ia.py evaluar
```

## Estructura del proyecto

| Archivo | Función |
| --- | --- |
| `servidor.py` | API FastAPI, webhook TwiML y WebSocket de audio. |
| `voz.py`, `audio_respaldo/` | Transcripción, síntesis y locuciones de respaldo. |
| `dialogo.py` | Conversación, carrito y confirmación del pedido. |
| `cerebro_ia.py`, `dataset.json` | Clasificador de intenciones, extracción de entidades y ejemplos de entrenamiento y evaluación. |
| `database.py` | Menú inicial, persistencia de órdenes y cambios de estado en SQLite. |
| `panel.html` | Interfaz de cocina para revisar y actualizar pedidos. |
| `politica_ngrok.json` | Rutas permitidas por el túnel de voz. |
