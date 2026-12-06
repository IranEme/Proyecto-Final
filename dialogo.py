"""Conversación de la pizzería. El mismo diálogo se usa en llamadas y pruebas por texto."""
import logging
import re
import sqlite3

import database
from cerebro_ia import (
    CerebroPizzeria, NUMEROS, cantidad_a_entero, menciones_con_cantidad, normalizar, tokenizar,
)

cerebro = CerebroPizzeria()
log = logging.getLogger("uvicorn.error")
SALUDO_INICIAL = "Hola, gracias por llamar a la pizzería. ¿Qué te gustaría pedir?"
CANTIDAD_OMITIDA = object()


def nueva_sesion(telefono="Desconocido", *, por_voz=False):
    return {
        "estado": "TOMANDO_ORDEN",
        "pregunta_pendiente": "ELEGIR_PRODUCTO",
        "carrito": {},
        "nombre_cliente": "",
        "telefono": telefono,
        "por_voz": por_voz,
        "ultima_respuesta": SALUDO_INICIAL,
    }


def texto_clave(texto):
    return " ".join(re.findall(r"\w+", normalizar(texto)))


def formatear_lista_natural(elementos):
    if not elementos:
        return ""
    if len(elementos) == 1:
        return elementos[0]
    return ", ".join(elementos[:-1]) + " y " + elementos[-1]


def alias_sodas(mapa):
    """Los nombres y sinónimos vienen del menú activo de database.py."""
    return {
        alias: producto["nombre"]
        for alias, producto in mapa.items()
        if producto["tipo"] == "bebida"
        and normalizar(producto["nombre"]) not in {"agua", "refresco"}
    }


def opciones_sodas(mapa, mirinda=False):
    marcas = dict.fromkeys(alias_sodas(mapa).values())
    return [
        marca for marca in marcas
        if not mirinda or normalizar(marca).startswith("mirinda")
    ]


def preparar_sodas(texto, mapa):
    """
    Adapta las marcas al vocabulario conocido por el modelo.
    Conserva la marca original para registrarla en el carrito.
    """
    frase = normalizar(texto)
    alias = alias_sodas(mapa)

    nombres = "|".join(
        re.escape(nombre)
        for nombre in sorted(alias, key=len, reverse=True)
    )

    patron = r"\b(?P<categoria>sodas?|refrescos?|mirindas?)\b"

    if nombres:
        patron_marca = (
            rf"\b(?:(?:sodas?|refrescos?)\s+(?:de\s+)?)?"
            rf"(?P<marca>{nombres})\b"
        )
        patron = patron_marca + "|" + patron

    partes = []
    menciones = []
    ultimo = 0
    largo = 0

    for coincidencia in re.finditer(patron, frase):
        prefijo = frase[ultimo:coincidencia.start()]
        partes.append(prefijo)
        largo += len(prefijo)

        marca = alias.get(coincidencia.groupdict().get("marca"))
        palabra_modelo = "coca" if marca else "refresco"

        menciones.append({
            "marca": marca,
            "inicio": largo,
            "fin": largo + len(palabra_modelo),
            "original_inicio": coincidencia.start(),
            "original_fin": coincidencia.end(),
            "solo_mirinda": coincidencia.group().startswith("mirinda"),
        })

        partes.append(palabra_modelo)
        largo += len(palabra_modelo)
        ultimo = coincidencia.end()

    partes.append(frase[ultimo:])
    return "".join(partes), menciones


def resolver_soda_pendiente(texto, sesion, mapa):
    pendiente = sesion.get("soda_pendiente")
    if not pendiente:
        return texto, None

    respuesta = normalizar(texto).strip(" ¡!¿?.,")
    respuesta = re.sub(r"\s+por favor$", "", respuesta).strip(" ,")

    opcion = re.sub(r"^(?:quiero|prefiero|mejor)\s+", "", respuesta)
    opcion = re.sub(r"^(?:(?:la|de|una|un)\s+)+", "", opcion)
    opcion = re.sub(r"^(?:soda|refresco|marca)\s+(?:de\s+)?", "", opcion)

    if pendiente["solo_mirinda"] and opcion in {"fresa", "naranja"}:
        opcion = "mirinda de " + opcion

    marca = alias_sodas(mapa).get(opcion)

    if marca in pendiente["opciones"]:
        del sesion["soda_pendiente"]
        original = pendiente["texto"]
        return original[:pendiente["inicio"]] + marca + original[pendiente["fin"]:], None

    clave_respuesta = texto_clave(respuesta)
    descartar = (clave_respuesta in NEGACIONES | {"cancelar", "cancela"}
                 or OMITIR_REFRESCO.fullmatch(clave_respuesta))
    intencion, _ = cerebro.intenciones.predecir(respuesta)
    cambia = PIDE_AGREGAR.search(respuesta) or PIDE_QUITAR.search(respuesta)
    if descartar or intencion == "despedida" or cambia:
        del sesion["soda_pendiente"]
        if pendiente["otros_productos"]:
            tomar_orden(sesion)
            return texto, "Descarté el refresco pendiente. Quedaban otros productos sin anotar. ¿Cuáles deseas?"
        if descartar:
            if sesion["estado"] == "CONFIRMANDO":
                return texto, "Descarté ese cambio. " + solicitar_confirmacion(sesion, sesion["nombre_cliente"])
            return texto, "De acuerdo, descarté ese cambio. ¿Qué más deseas?"
        return texto, None

    lista = formatear_lista_natural(pendiente["opciones"])
    sesion["turno_comprendido"] = False
    return texto, f"¿Cuál prefieres? Tenemos {lista}."


def resumir_carrito(carrito):
    partes = []
    total = 0.0

    for nombre, item in carrito.items():
        cantidad = item["cantidad"]
        total += cantidad * item["precio"]

        if item["tipo"] == "pizza":
            unidad = "pizza" if cantidad == 1 else "pizzas"
            etiqueta = f"{cantidad} {unidad} de {nombre}"
        elif cantidad == 1:
            etiqueta = f"1 {nombre}"
        else:
            etiqueta = f"{cantidad} de {nombre}"

        partes.append(etiqueta)

    return formatear_lista_natural(partes), total


INTRODUCCION_NOMBRE = re.compile(
    r"^(?:(?:hola|bueno|s[ií]|claro)[\s,]+|no\s*,\s*)?"
    r"(?:(?:(?:puedes\s+)?(?:ponlo|ponerlo|pon|poner)\s+(?:(?:el|mi)\s+pedido\s+)?)?"
    r"(?:(?:a|mi|el)\s+)?(?:nombre|apellido)\b(?:[\s,]+(?:de|es)\b)?"
    r"(?:[\s,]+de\b(?![\s,]+(?:la|las|los)\b))?"
    r"|(?:me\s+llamo|soy)\b)[\s,:]*",
    re.IGNORECASE,
)
PALABRA_NOMBRE = re.compile(r"[^\W\d_]+(?:[-'’][^\W\d_]+)*")
PARTICULAS_NOMBRE = {"de", "del", "la", "las", "los", "y", "e"}
PALABRAS_DE_ORACION = set("""
    acuerdo adelante agrega agregar adios ahora anota anotar apellido bien buenas buen bueno cambia cambiar cancela cancelar
    cliente como confirmo cosa cual cuando cuanto dame deseo despues dia dime donde
    entiende escucha escuchar es espera espere estoy favor falta gracias hasta hay
    hola hora hoy llamo llevar luego manana mas me mejor menu mi minuto minutos muchas mucho
    nada necesito no nombre ok orden otro otra para pagar pagare pedido perfecto pizza
    pon poner ponerlo ponlo ponme por porque pregunta problema puedo puedes que quien quiero quita quitar recoger
    refresco repite repetir restaurante servicio si sin soy te tengo tiene todo vamos ver ya
""".split()) | NUMEROS.keys()


def limpiar_nombre(texto):
    """Extrae un nombre, con o sin una introducción en español."""
    respuesta = texto.strip()
    if re.search(r"[¿?¡!]", respuesta):
        return ""

    nombre = INTRODUCCION_NOMBRE.sub("", respuesta, count=1)
    if nombre == respuesta:
        nombre = re.sub(r"^(?:es\s+para|para|es)\b[\s,:]*", "", nombre, count=1, flags=re.IGNORECASE)
    nombre = nombre.rstrip(" .,:;")
    nombre = re.sub(r"(?:[\s,]+por\s+favor|,\s*gracias)$", "", nombre, flags=re.IGNORECASE)
    palabras = nombre.split()
    if not 1 <= len(palabras) <= 6 or not all(PALABRA_NOMBRE.fullmatch(p) for p in palabras):
        return ""

    claves = [normalizar(palabra) for palabra in palabras]
    if claves[-1] in PARTICULAS_NOMBRE or any(clave in PALABRAS_DE_ORACION for clave in claves):
        return ""

    return " ".join(
        palabra.lower() if i and clave in PARTICULAS_NOMBRE else palabra.title()
        for i, (palabra, clave) in enumerate(zip(palabras, claves))
    )


def agregar_al_carrito(carrito, productos):
    agregados = []

    for producto, cantidad in productos:
        nombre = producto["nombre"]

        if nombre not in carrito:
            carrito[nombre] = {
                "tipo": producto["tipo"],
                "precio": producto["precio"],
                "cantidad": 0,
            }

        carrito[nombre]["cantidad"] += cantidad
        if cantidad != 1:
            agregados.append(f"{cantidad} de {nombre}")
        elif producto["tipo"] == "pizza":
            agregados.append(f"una de {nombre}")
        else:
            agregados.append("un agua" if nombre == "agua" else f"una {nombre}")

    return f"Anoté {formatear_lista_natural(agregados)}. ¿Algo más?"


def quitar_del_carrito(carrito, productos):
    if not carrito:
        return "Tu pedido todavía está vacío. ¿Qué te gustaría ordenar?", False

    if not productos:
        return "¿Qué producto deseas quitar de tu pedido?", False

    cantidades = {}
    for producto, cantidad in productos:
        nombre = producto["nombre"]
        cantidades[nombre] = cantidades.get(nombre, 0) + cantidad

    for nombre, cantidad in cantidades.items():
        if nombre not in carrito:
            return f"No encontré {nombre} en tu pedido actual. Tu pedido sigue igual.", False
        disponible = carrito[nombre]["cantidad"]
        if cantidad > disponible:
            return f"Tienes {disponible} de {nombre}. ¿Cuántas unidades quieres quitar?", False

    for nombre, cantidad in cantidades.items():
        carrito[nombre]["cantidad"] -= cantidad
        if carrito[nombre]["cantidad"] == 0:
            del carrito[nombre]

    if not carrito:
        return "Quité lo indicado y tu carrito quedó vacío. ¿Deseas pedir algo más?", True

    quitados = [f"{cantidad} de {nombre}" for nombre, cantidad in cantidades.items()]

    return f"Quité {formatear_lista_natural(quitados)}. ¿Algo más?", True


# El modelo propone intenciones. Una operación irreversible requiere además una
# autorización completa que responda a la pregunta que está pendiente.
AUTORIZACIONES = {
    "si", "si por favor", "confirmo", "lo confirmo", "si confirmo", "si lo confirmo",
    "confirmo mi pedido", "confirmo el pedido", "confirmo la orden", "si confirmo el pedido",
    "si confirmo mi pedido", "si confirmo la orden", "si confirmo por favor",
}
# Whisper puede perder los signos de pregunta y las tildes de «si confirmo mi pedido».
AUTORIZACIONES_VOZ = {
    "si confirmo", "si confirmo por favor", "confirmo mi pedido", "confirmo el pedido", "confirmo la orden",
}
INSTRUCCION_CONFIRMAR_VOZ = "Para registrar el pedido, di «sí, confirmo» o «confirmo mi pedido»."
AFIRMACIONES = AUTORIZACIONES | {"claro", "si agregalas", "si agregalos", "si agregala",
                                 "si agregalo", "agregalas", "agregalos", "agregala", "agregalo"}
NEGACIONES = {"no", "no gracias", "ninguna", "mejor no", "no por ahora", "no la agregues",
              "no las agregues", "no lo agregues", "no los agregues"}
PALABRAS_INGLES = set(
    "i i'd i'm would want don't do please two three four five one can have get like "
    "with without my is name order how much does cost thank thanks yes hello".split()
)
PIDE_QUITAR = re.compile(r"\b(?:quit\w*|elimin\w*|borr\w*|sac[ae]\w*|saqu\w*|resta\w*|cancel\w*|retir\w*|descart\w*|sin)\b")
PIDE_AGREGAR = re.compile(r"\b(?:agreg\w*|anad\w*|apunt\w*|pon(?:me|le)?|pong[ae](?:me|le|s)?|dame|quiero|quisiera|necesito|ordena\w*)\b")
NEGACION_EDICION = re.compile(r"\bno\s+(?:(?:me|te|lo|la|los|las)\s+)*")
DECLINA_AGREGAR_MAS = re.compile(
    r"(?:no )?(?:ya )?no (?:quiero|necesito|deseo)(?: (?:agregar|pedir))? "
    r"(?:nada mas|mas)(?: (?:por ahora|por el momento|gracias))*"
)
EDICION_ORDEN = re.compile(r"\b(?:cambi\w*|modific\w*|correg\w*|anul\w*)\b")
CANTIDAD_NEGATIVA = re.compile(
    r"(?<!\w)[−-]\s*(?=\d)|(?<!al )(?<!por lo )\bmenos\s+(?:\d+|"
    + "|".join(map(re.escape, NUMEROS)) + r")\b"
)
CORRECCION_CANTIDAD = re.compile(
    r"^(?:no )?(?:mejor|que sean?|dejalo en|dejala en|"
    r"(?:cambia|corrige|ajusta) (?:la )?cantidad|pon el total|la cantidad final)\b"
)
PIDE_RESUMEN = re.compile(
    r"\b(?:que llevo|cuanto (?:va|llevo|es mi pedido)|"
    r"(?:resumen|total|estado) de (?:mi|el) pedido|total de (?:mi|la) cuenta)\b"
)
CANCELA_CAMBIO = re.compile(r"(?:mejor )?(?:cancela|descarta|olvida) (?:ese|el) cambio(?: por favor)?")
PARA_RECOGER = re.compile(
    r"(?:(?:es|sera) )?(?:para (?:recoger|llevar)|paso a recoger)"
    r"(?: aqui(?: en la pizzeria)?| en la pizzeria)?(?: por favor)?"
)
OMITIR_REFRESCO = re.compile(r"(?:sin |no quiero (?:(?:el|la|un|una) )?)(?:refresco|soda)(?: por favor)?")
PREGUNTA_PRECIO = re.compile(r"\b(?:cuanto|cuanta|precio\w*|cuesta\w*|vale\w*|a como|en cuanto)\b")
CANCELA_ORDEN = re.compile(
    r"(?:por favor )?(?:(?:mejor |quiero |por favor )*(?:cancela\w*|borra\w*|anula\w*|"
    r"elimina\w*) (?:todo(?: el pedido)?|toda (?:la |mi )?orden|(?:mi |el |la )?(?:pedido|orden))|"
    r"(?:ya )?no quiero nada|mejor no pido nada|quiero cancelar|empezar de cero)(?: por favor)?"
)
CAMBIA_ORDEN = re.compile(r"\b(?:(?:cambiar|modificar|corregir) (?:mi |la |el )?(?:pedido|orden|algo)|me equivoque)\b")


def leer_productos(frase, menciones, mapa):
    entidades = cerebro.entidades.detectar_entidades(frase)
    catalogo = dict(mapa)
    for mencion in menciones:
        inicio, fin = mencion["inicio"], mencion["fin"]
        entidades = [e for e in entidades if e["fin"] <= inicio or e["inicio"] >= fin]
        marca = mencion["marca"]
        clave = normalizar(marca or "refresco")
        if not marca:
            catalogo[clave] = {"nombre": "refresco", "tipo": "categoria"}
        entidades.append({"tipo": "PRODUCTO", "texto": clave, "inicio": inicio, "fin": fin})

    items = []
    inicios = []
    for entidad, cantidad in menciones_con_cantidad(
        entidades, texto=frase, cantidad_omitida=CANTIDAD_OMITIDA,
    ):
        nombre = normalizar(entidad["texto"])
        producto = catalogo.get(nombre) or catalogo.get(nombre.removesuffix("s"))
        if producto is None:
            if nombre in {"algo", "pizza", "pizzas", "bebida", "bebidas", "menu", "menus", "carta"}:
                continue
            return [], f"No reconocí «{entidad['texto']}» en el menú. ¿Me repites el pedido?"
        items.append((producto, cantidad))
        inicios.append(entidad["inicio"])

    # Una marca o pizza reconocida no valida otra parte del turno que el
    # extractor haya omitido por completo ("una hawaiana y otra de pastor").
    if items:
        if len(items) == 1 and re.search(r"\bsin\b", frase[inicios[0]:]):
            return [], "Preparamos los productos tal como vienen en el menú. ¿Cuál te gustaría?"
        for parte in re.finditer(r"(?:^|\by\b|,)([^,]+?)(?=\by\b|,|$)", frase):
            tramo = parte.group(1).strip()
            if not tramo or any(parte.start(1) <= i < parte.end(1) for i in inicios):
                continue
            if re.search(r"\b(?:ot(?:ra|ro)s?|una? de|\d+ de|pizza\w*)\b", tramo):
                return [], "Me falta identificar un producto. ¿Me dices cada artículo con su cantidad?"
            if " y " in frase and re.fullmatch(r"(?:de )?[a-z]+", tramo) and tramo not in {"si", "hola", "gracias"}:
                return [], f"No identifiqué «{tramo}». ¿Qué productos del menú deseas?"
        for token in tokenizar(frase):
            palabra = token["clave"]
            if palabra.isdecimal() or NUMEROS.get(palabra, 0) > 1:
                if not any(e["inicio"] <= token["inicio"] and token["fin"] <= e["fin"]
                           for e in entidades):
                    return items, "Me falta asociar la cantidad con el producto. ¿Me repites cuántos de cada uno?"
        if any(cantidad is None for _, cantidad in items):
            return items, "Me falta una cantidad válida. ¿Cuántas unidades deseas de cada producto?"
    return items, None


def es_ingles(clave):
    palabras = set(clave.split())
    # Una marca y un nombre propios son respuestas válidas en español.
    return bool(palabras & PALABRAS_INGLES) and not palabras & {
        "quiero", "quisiera", "soy", "llamo", "nombre", "gracias", "favor", "cuanto", "agrega"
    }


def clasificar_operacion(frase, items, intencion):
    if len(items) > 1:
        tipo, confianza = cerebro.compuestas.predecir(frase, umbral=0.72)
        if tipo == "mixta" and confianza >= 0.72:
            return "operacion_mixta"
    if items:
        partes = re.split(r"\b(?:y|pero)\b|[,;]", frase)
        pide_quitar = any(PIDE_QUITAR.search(parte) for parte in partes)
        pide_agregar = any(PIDE_AGREGAR.search(parte) and not PIDE_QUITAR.search(parte)
                           for parte in partes)
        if pide_quitar and pide_agregar:
            return "operacion_mixta"
    if items and intencion == "ordenar":
        quitar = PIDE_QUITAR.search(frase)
        if quitar and quitar.group() != "sin":
            return "quitar_articulo"
    return intencion


def consulta_menu(frase, items, productos, sesion):
    if items and all(p["tipo"] != "categoria" for p, _ in items):
        total = sum(p["precio"] * cantidad for p, cantidad in items)
        detalle = formatear_lista_natural([f"{cantidad} de {p['nombre']}" for p, cantidad in items])
        if sum(cantidad for _, cantidad in items) == 1:
            detalle = items[0][0]["nombre"] + " cuesta"
        else:
            detalle += " salen en"
        sesion["oferta_pendiente"] = items
        return f"{detalle} {total:.0f} pesos. ¿Te lo agrego al pedido?"

    pizzas = bool(re.search(r"\b(?:pizza\w*|sabores)\b", frase))
    bebidas = bool(re.search(r"\b(?:bebida\w*|refresco\w*|soda\w*|tomar|beber|mirinda\w*)\b", frase))
    menu_completo = pizzas == bebidas
    grupos = []
    for solicitada, tipo, entrada in (
        (pizzas, "pizza", "De pizzas tenemos"),
        (bebidas, "bebida", "De tomar hay"),
    ):
        if solicitada or menu_completo:
            nombres = [p["nombre"] for p in productos if p["tipo"] == tipo]
            if nombres:
                grupos.append(f"{entrada} {formatear_lista_natural(nombres)}")
    if not grupos:
        return "Por ahora no tenemos productos disponibles de lo que consultas."
    respuesta = ". ".join(grupos) + "."
    return respuesta if menu_completo else respuesta + " ¿Cuál te gustaría?"


def tomar_orden(sesion):
    sesion.update(estado="TOMANDO_ORDEN", pregunta_pendiente="ELEGIR_PRODUCTO")
    sesion.pop("oferta_pendiente", None)
    sesion.pop("soda_pendiente", None)
    sesion.pop("productos_pendientes", None)
    sesion.pop("correccion_pendiente", None)
    sesion.pop("cantidad_pendiente", None)


def aplicar_operacion(sesion, accion, items):
    confirmar = sesion["estado"] == "CONFIRMANDO"
    carrito = sesion["carrito"]
    if accion == "quitar_articulo":
        respuesta, cambiado = quitar_del_carrito(carrito, items)
    else:
        respuesta, cambiado = agregar_al_carrito(carrito, items), True

    tomar_orden(sesion)
    if cambiado and confirmar and carrito:
        return solicitar_confirmacion(sesion, sesion["nombre_cliente"])
    sesion["pregunta_pendiente"] = "AGREGAR_MAS"
    return respuesta


def solicitar_confirmacion(sesion, nombre):
    sesion.update(nombre_cliente=nombre, estado="CONFIRMANDO", pregunta_pendiente="CONFIRMAR")
    resumen, total = resumir_carrito(sesion["carrito"])
    pregunta = "¿Confirmas el pedido?"
    if sesion.get("por_voz"):
        pregunta = "¿Confirmas el pedido con un «sí, confirmo»?"
    return f"Gracias {nombre}. Tu orden es {resumen}, con un total de {total:.0f} pesos. {pregunta}"


def resolver_correccion_cantidad(sesion, clave, es_pregunta):
    nombre, cantidad = sesion["correccion_pendiente"]
    aceptar = clave in AUTORIZACIONES and not es_pregunta
    if not aceptar and clave not in NEGACIONES:
        return f"¿Dejo el total en {cantidad} de {nombre}? Di «sí» o «no»."

    del sesion["correccion_pendiente"]
    if aceptar:
        sesion["carrito"][nombre]["cantidad"] = cantidad
    if sesion["estado"] == "CONFIRMANDO":
        return solicitar_confirmacion(sesion, sesion["nombre_cliente"])
    if sesion["estado"] == "PIDIENDO_NOMBRE":
        return "¿A nombre de quién registro el pedido?"
    if aceptar:
        sesion["pregunta_pendiente"] = "AGREGAR_MAS"
        return f"Listo, dejé {cantidad} de {nombre} en el pedido. ¿Algo más?"
    return "De acuerdo, tu pedido sigue igual. ¿Algo más?"


def pedir_cantidad(sesion, accion, producto):
    nombre = producto["nombre"]
    verbo = {"ordenar": "anoto", "quitar_articulo": "quito", "rectificar_cantidad": "dejo en total"}[accion]
    pregunta = f"¿Qué cantidad de {nombre} {verbo}?"
    sesion["cantidad_pendiente"] = {
        "accion": accion, "producto": producto, "pregunta": pregunta,
        "pregunta_anterior": sesion["pregunta_pendiente"],
        "respuesta_anterior": sesion["ultima_respuesta"],
    }
    sesion["pregunta_pendiente"] = "CANTIDAD"
    return pregunta


def proponer_correccion(sesion, nombre, cantidad):
    sesion["correccion_pendiente"] = nombre, cantidad
    return f"¿Dejo el total en {cantidad} de {nombre}? Di «sí» o «no»."


def resolver_cantidad_pendiente(sesion, clave, es_pregunta, mapa_menu):
    pendiente = sesion["cantidad_pendiente"]
    descartar = not es_pregunta and (clave in NEGACIONES or CANCELA_CAMBIO.fullmatch(clave))
    respuesta = re.sub(r"^(?:quiero |que sean? )| por favor$", "", clave)
    valor, _, alias = respuesta.partition(" de ")
    valor = re.sub(r" (?:unidad(?:es)?|pizzas?|bebidas?|botellas?|refrescos?)$", "", valor)
    cantidad = cantidad_a_entero(valor)
    producto = pendiente["producto"]
    if not descartar and (es_pregunta or cantidad is None or (alias and mapa_menu.get(alias) != producto)):
        sesion["turno_comprendido"] = False
        return pendiente["pregunta"]

    del sesion["cantidad_pendiente"]
    sesion["pregunta_pendiente"] = pendiente["pregunta_anterior"]
    if descartar:
        if sesion["estado"] == "CONFIRMANDO":
            return solicitar_confirmacion(sesion, sesion["nombre_cliente"])
        return pendiente["respuesta_anterior"]
    if pendiente["accion"] == "rectificar_cantidad":
        return proponer_correccion(sesion, producto["nombre"], cantidad)
    return aplicar_operacion(sesion, pendiente["accion"], [(producto, cantidad)])


def procesar_intervencion(texto, sesion, mapa_menu, productos_menu, *, guardar_orden=None):
    sesion["turno_comprendido"] = True
    estado = sesion["estado"]
    if estado in {"FINALIZADO", "GUARDADO_INCIERTO"}:
        return sesion["respuesta_final"], True

    clave = texto_clave(texto)
    frase, menciones = preparar_sodas(texto, mapa_menu)
    intencion, _ = cerebro.intenciones.predecir(frase)
    contexto, _ = cerebro.contexto.predecir(frase, estado, sesion["pregunta_pendiente"], umbral=0.62)
    if estado == "PIDIENDO_NOMBRE" and not es_ingles(clave):
        nombre = limpiar_nombre(texto)
        presentacion = INTRODUCCION_NOMBRE.match(texto.strip())
        if nombre and (
            presentacion
            or (
                contexto not in {"modificar", "cancelar", "repetir", "no_nombre"}
                and normalizar(nombre) not in mapa_menu
                and (contexto == "nombre" or intencion not in {
                    "saludo", "despedida", "negar", "confirmar", "repetir",
                    "consultar_menu", "ver_pedido", "fuera_de_alcance",
                })
            )
        ):
            respuesta = solicitar_confirmacion(sesion, nombre)
            sesion["ultima_respuesta"] = respuesta
            return respuesta, False
        if presentacion:
            sesion["turno_comprendido"] = False
            return "Dime solo tu nombre, por favor.", False
    if (
        sesion["pregunta_pendiente"] == "AGREGAR_MAS" and contexto == "cerrar"
        and intencion == "ver_pedido" and not PIDE_RESUMEN.search(clave)
        and not PREGUNTA_PRECIO.search(clave)
        and not re.search(r"\b(?:total|cuenta|importe)\b", clave) and not re.search(r"[¿?]", texto)
    ):
        intencion = "despedida"
    responde_confirmacion = estado == "CONFIRMANDO" and (
        clave in AUTORIZACIONES or INTRODUCCION_NOMBRE.match(texto.strip())
    )
    if not es_ingles(clave) and not responde_confirmacion and not CANCELA_ORDEN.fullmatch(clave):
        if intencion == "repetir" or (contexto == "repetir" and intencion == "desconocido"):
            return sesion["ultima_respuesta"], False
        pregunta = re.findall(r"¿[^¿?]+\?", sesion["ultima_respuesta"])
        pregunta = pregunta[-1] if pregunta else sesion["ultima_respuesta"]
        edita = PIDE_AGREGAR.search(clave) or PIDE_QUITAR.search(clave)
        if not edita and (PIDE_RESUMEN.search(clave) or intencion == "ver_pedido"):
            if estado == "CONFIRMANDO" and sesion["pregunta_pendiente"] == "CONFIRMAR" and not any(
                campo in sesion for campo in ("correccion_pendiente", "soda_pendiente", "oferta_pendiente")
            ):
                return solicitar_confirmacion(sesion, sesion["nombre_cliente"]), False
            carrito = sesion["carrito"]
            if carrito:
                resumen, total = resumir_carrito(carrito)
                return f"Llevas {resumen}, total {total:.0f} pesos. {pregunta}", False
            return f"Aún no tienes productos anotados. {pregunta}", False
        if intencion == "fuera_de_alcance":
            return f"Por teléfono solo tomamos pedidos para recoger. {pregunta}", False

    respuesta, terminar = _procesar_intervencion(
        texto, sesion, mapa_menu, productos_menu, frase, menciones, intencion, contexto, guardar_orden,
    )
    if sesion["turno_comprendido"]:
        sesion["ultima_respuesta"] = respuesta
    return respuesta, terminar


def _procesar_intervencion(
    texto, sesion, mapa_menu, productos_menu, frase, menciones, intencion, contexto, guardar_orden,
):
    carrito = sesion["carrito"]
    estado = sesion["estado"]
    clave = texto_clave(texto)
    texto_normalizado = normalizar(texto)
    es_pregunta = bool(re.search(r"[¿?]", texto))
    if es_ingles(clave):
        sesion["turno_comprendido"] = False
        if estado == "CONFIRMANDO":
            return "Te atiendo en español. ¿Confirmas el pedido o deseas cambiarlo?", False
        return "Te atiendo en español. ¿Me lo repites en español, por favor?", False
    if CANCELA_ORDEN.fullmatch(clave):
        carrito.clear()
        tomar_orden(sesion)
        sesion["nombre_cliente"] = ""
        return "Cancelé toda tu orden. ¿Te gustaría ordenar otra cosa?", False
    omite_refresco = "soda_pendiente" in sesion and OMITIR_REFRESCO.fullmatch(clave)
    declina_mas = (
        sesion["pregunta_pendiente"] == "AGREGAR_MAS" and contexto == "cerrar"
        and not es_pregunta and DECLINA_AGREGAR_MAS.fullmatch(clave)
    )
    if not (omite_refresco or declina_mas) and any(
        patron.match(texto_normalizado, negacion.end())
        for negacion in NEGACION_EDICION.finditer(texto_normalizado)
        for patron in (PIDE_QUITAR, PIDE_AGREGAR, EDICION_ORDEN)
    ):
        if (estado == "CONFIRMANDO" and "correccion_pendiente" not in sesion
                and "soda_pendiente" not in sesion):
            return "Tu pedido sigue igual. " + solicitar_confirmacion(sesion, sesion["nombre_cliente"]), False
        return "De acuerdo, tu pedido sigue igual.", False
    if CANTIDAD_NEGATIVA.search(texto_normalizado):
        if estado == "CONFIRMANDO" and "cantidad_pendiente" not in sesion:
            tomar_orden(sesion)
        return "Dime una cantidad positiva para poder hacer el cambio.", False
    if CAMBIA_ORDEN.search(clave):
        tomar_orden(sesion)
        return "Claro. ¿Qué deseas agregar o quitar?", False
    if "cantidad_pendiente" in sesion:
        return resolver_cantidad_pendiente(sesion, clave, es_pregunta, mapa_menu), False
    if "correccion_pendiente" in sesion:
        return resolver_correccion_cantidad(sesion, clave, es_pregunta), False

    if estado == "CONFIRMANDO" and INTRODUCCION_NOMBRE.match(texto.strip()):
        nombre = limpiar_nombre(texto)
        if nombre:
            return solicitar_confirmacion(sesion, nombre), False
        sesion.update(nombre_cliente="", estado="PIDIENDO_NOMBRE", pregunta_pendiente="NOMBRE")
        return "¿A qué nombre dejo el pedido?", False

    if "domicilio" in clave.split() or PARA_RECOGER.fullmatch(clave):
        recogida = "Los pedidos son para recoger en la pizzería."
        if estado == "CONFIRMANDO":
            if "soda_pendiente" in sesion:
                opciones = formatear_lista_natural(sesion["soda_pendiente"]["opciones"])
                return f"{recogida} ¿Cuál refresco prefieres? Tenemos {opciones}.", False
            return recogida + " " + solicitar_confirmacion(sesion, sesion["nombre_cliente"]), False
        if estado == "PIDIENDO_NOMBRE":
            return recogida + " ¿A nombre de quién registro el pedido?", False
        return recogida + " ¿Qué deseas pedir para recoger?", False

    oferta = sesion.pop("oferta_pendiente", None)
    if oferta:
        if clave in AFIRMACIONES and "?" not in texto and "¿" not in texto:
            return aplicar_operacion(sesion, "ordenar", oferta), False
        if clave in NEGACIONES:
            tomar_orden(sesion)
            return "De acuerdo. ¿Qué más deseas?", False

    texto_resuelto, aclaracion = resolver_soda_pendiente(texto, sesion, mapa_menu)
    if aclaracion:
        return aclaracion, False
    pregunta = sesion["pregunta_pendiente"]
    if texto_resuelto != texto:
        texto = texto_resuelto
        clave = texto_clave(texto)
        frase, menciones = preparar_sodas(texto, mapa_menu)
        intencion, _ = cerebro.intenciones.predecir(frase)
        contexto, _ = cerebro.contexto.predecir(frase, estado, pregunta, umbral=0.62)
    items, duda = leer_productos(frase, menciones, mapa_menu)
    intencion = clasificar_operacion(frase, items, intencion)

    if intencion == "operacion_mixta":
        if estado == "CONFIRMANDO":
            tomar_orden(sesion)
        return "Dime por separado qué agrego y qué quito, por favor.", False

    inicio_rectificacion = CORRECCION_CANTIDAD.match(clave)
    frase_accion = clave[inicio_rectificacion.end():] if inicio_rectificacion else clave
    rectificar = (intencion == "rectificar_cantidad" or inicio_rectificacion)
    if (carrito and items and not es_pregunta and rectificar
            and not (PIDE_AGREGAR.search(frase_accion) or PIDE_QUITAR.search(frase_accion))):
        if len(items) == 1:
            producto, cantidad = items[0]
            nombre = producto["nombre"]
            if nombre in carrito:
                if duda or cantidad is CANTIDAD_OMITIDA:
                    return pedir_cantidad(sesion, "rectificar_cantidad", producto), False
                return proponer_correccion(sesion, nombre, cantidad), False
        if estado == "CONFIRMANDO":
            tomar_orden(sesion)
        return "¿Qué producto quieres reemplazar? Dime el producto y la cantidad.", False

    # La función de pago/guardado sólo se alcanza en respuesta directa al
    # resumen. Una pregunta, una condición o una negación solicitan otro turno.
    if (estado == "CONFIRMANDO" and pregunta == "CONFIRMAR"
            and clave in AUTORIZACIONES and not es_pregunta):
        if sesion.get("por_voz") and clave not in AUTORIZACIONES_VOZ:
            return INSTRUCCION_CONFIRMAR_VOZ, False
        guardar = database.guardar_orden if guardar_orden is None else guardar_orden
        try:
            folio, total = guardar(telefono=sesion["telefono"], nombre_cliente=sesion["nombre_cliente"],
                                   carrito=carrito, tipo_entrega="recoger")
        except sqlite3.Error as error:
            log.exception("Falló el guardado del pedido.")
            codigo = getattr(error, "sqlite_errorcode", 0) & 0xff
            if codigo in {sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED, sqlite3.SQLITE_CONSTRAINT}:
                return "No pude registrar el pedido. Para intentarlo de nuevo, di «sí, confirmo».", False
            aviso = "No pude comprobar el resultado. Consulta con la pizzería antes de volver a pedir."
            sesion.update(estado="GUARDADO_INCIERTO", respuesta_final=aviso)
            return aviso, True
        respuesta = (f"¡Listo {sesion['nombre_cliente']}! Tu pedido quedó registrado con el folio "
                     f"número {folio}, por un total de {total:.0f} pesos. ¡Gracias y hasta luego!")
        sesion.update(estado="FINALIZADO", respuesta_final=respuesta)
        return respuesta, True

    if re.search(r"\b(extra|mitad|mitades|ingredientes?|sin gluten|sin lactosa)\b", clave) or (
            items and re.search(r"\b(?:sin|con)\s+(?:cebolla|pina|jalapenos?|queso|azucar|"
                                r"champi[nñ]ones|salsa)\b", clave)):
        tomar_orden(sesion)
        return "Manejamos las pizzas y bebidas tal como vienen en el menú. ¿Cuál te preparo?", False

    consulta_precio = bool(items and PREGUNTA_PRECIO.search(clave))
    if not es_pregunta and not consulta_precio and intencion != "consultar_menu" and items:
        retiro = PIDE_QUITAR.search(clave)
        quitando = (retiro and retiro.group() != "sin") or pregunta == "QUITAR_PRODUCTO"
        if quitando and not any(p["tipo"] == "categoria" for p, _ in items):
            intencion = "quitar_articulo"
        falta_cantidad = duda or (quitando and any(q is CANTIDAD_OMITIDA for _, q in items))
        if falta_cantidad and len(items) == 1:
            producto, _ = items[0]
            if producto["tipo"] != "categoria" and intencion in {"ordenar", "quitar_articulo"}:
                if quitando and producto["nombre"] not in carrito:
                    return f"No encontré {producto['nombre']} en tu pedido.", False
                return pedir_cantidad(sesion, intencion, producto), False
        if falta_cantidad and quitando and not duda:
            return "Dime la cantidad de cada producto que quieres quitar.", False

    if estado == "CONFIRMANDO":
        pide_quitar = PIDE_QUITAR.search(clave)
        editar = items and not duda and (pide_quitar or PIDE_AGREGAR.search(clave)) and not es_pregunta
        if pregunta == "REPETIR_RETIRO" and clave in NEGACIONES:
            return solicitar_confirmacion(sesion, sesion["nombre_cliente"]), False
        if not editar and (pregunta == "REPETIR_RETIRO" or (pide_quitar and not es_pregunta)):
            sesion["pregunta_pendiente"] = "REPETIR_RETIRO"
            return "Para hacer el cambio, dime el producto y la cantidad en la misma frase.", False

    if estado == "CONFIRMANDO" and ("confirmo" in clave.split() or "confirmar" in clave.split()):
        if sesion.get("por_voz"):
            return INSTRUCCION_CONFIRMAR_VOZ, False
        return "Para registrar todo el pedido, dime «sí, confirmo». También puedes decirme qué cambiar.", False

    if consulta_precio or intencion == "consultar_menu":
        if estado == "CONFIRMANDO" or pregunta == "QUITAR_PRODUCTO":
            tomar_orden(sesion)
        else:
            sesion.pop("productos_pendientes", None)
        if duda:
            return duda, False
        items = [(p, 1 if q is CANTIDAD_OMITIDA else q) for p, q in items]
        return consulta_menu(frase, items, productos_menu, sesion), False

    if estado == "PIDIENDO_NOMBRE":
        if not items or not (PIDE_AGREGAR.search(clave) or PIDE_QUITAR.search(clave)):
            sesion["turno_comprendido"] = False
            return "Dime solo tu nombre, por favor.", False

    if estado == "CONFIRMANDO" and not (items and (PIDE_AGREGAR.search(clave) or PIDE_QUITAR.search(clave))):
        if clave in NEGACIONES or contexto == "modificar":
            tomar_orden(sesion)
            return "¿Qué quieres cambiar de tu pedido?", False
        sesion["turno_comprendido"] = False
        if sesion.get("por_voz"):
            return INSTRUCCION_CONFIRMAR_VOZ, False
        return "Para autorizar el pedido dime «sí, confirmo». Para editarlo dime «cambiar mi pedido».", False

    if duda:
        sesion["turno_comprendido"] = False
        return duda, False

    items = [(p, 1 if q is CANTIDAD_OMITIDA else q) for p, q in items]

    pendientes = sesion.pop("productos_pendientes", None)
    if pendientes and not items:
        if clave in {"agregalo", "agregalos", "agrega", "agregar", "ponlo", "ponlos"}:
            return aplicar_operacion(sesion, "ordenar", pendientes), False
        if clave in {"quitalo", "quitalos", "quita", "quitar"}:
            return aplicar_operacion(sesion, "quitar_articulo", pendientes), False

    if pregunta == "QUITAR_PRODUCTO" and items and not PIDE_AGREGAR.search(clave):
        intencion = "quitar_articulo"
    elif intencion == "quitar_articulo" and items and not PIDE_QUITAR.search(clave) and "no" not in clave.split():
        # Un producto por sí solo, o una predicción dudosa, nunca autoriza retirar.
        intencion = "ordenar" if PIDE_AGREGAR.search(clave) else "desconocido"
    elif menciones and re.fullmatch(r"(?:si[, ]+)?(?:(?:un|una|dos|tres|cuatro|cinco|\d+)\s+)?(?:coca|refresco)[.! ]*", frase):
        intencion = "ordenar"

    if pregunta == "AGREGAR_MAS" and not items and not es_pregunta and not PIDE_QUITAR.search(clave):
        if contexto == "continuar" and intencion in {"despedida", "negar", "quitar_articulo"}:
            intencion = "confirmar"
        elif contexto == "cerrar" and (declina_mas or (
            intencion == "ordenar" and not PIDE_AGREGAR.search(clave)
        )):
            intencion = "despedida"

    if intencion in {"ordenar", "quitar_articulo"}:
        for mencion in menciones:
            if mencion["marca"]:
                continue
            opciones = opciones_sodas(mapa_menu, mencion["solo_mirinda"])
            if not opciones:
                return "Por ahora no tengo esa soda disponible.", False
            sesion["soda_pendiente"] = {
                "texto": normalizar(texto), "inicio": mencion["original_inicio"],
                "fin": mencion["original_fin"], "solo_mirinda": mencion["solo_mirinda"],
                "opciones": opciones, "otros_productos": len(items) > 1,
            }
            return f"¿Cuál prefieres? Tenemos {formatear_lista_natural(opciones)}.", False
        if items:
            return aplicar_operacion(sesion, intencion, items), False
        if intencion == "quitar_articulo" and carrito:
            sesion.update(estado="TOMANDO_ORDEN", pregunta_pendiente="QUITAR_PRODUCTO")
            return "¿Qué producto deseas quitar de tu pedido?", False
        return "¿Qué pizza o bebida tienes en mente?", False

    if intencion == "ver_pedido":
        if carrito:
            resumen, total = resumir_carrito(carrito)
            return f"Llevas {resumen}, total {total:.0f} pesos. ¿Algo más?", False
        return "Aún no tienes productos anotados. ¿Qué quieres pedir?", False

    if items:
        sesion["productos_pendientes"] = items
        return "Escuché un producto. ¿Lo agrego o lo quito?", False

    if contexto == "cerrar" or intencion in {"despedida", "negar"}:
        if carrito:
            sesion.update(estado="PIDIENDO_NOMBRE", pregunta_pendiente="NOMBRE")
            return "Perfecto. ¿A nombre de quién registramos el pedido?", False
        return cerebro.intenciones.obtener_respuesta("despedida"), True
    if contexto == "continuar" or intencion == "confirmar":
        sesion["pregunta_pendiente"] = "ELEGIR_PRODUCTO"
        return "Claro, dime qué otra pizza o bebida deseas agregar.", False
    if intencion == "saludo":
        return cerebro.intenciones.obtener_respuesta("saludo"), False
    sesion["turno_comprendido"] = False
    return "Disculpa, no entendí bien. ¿Qué producto o cambio deseas?", False
