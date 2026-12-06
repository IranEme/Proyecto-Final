"""Cerebro NLU propio: intenciones, entidades BIO y contexto, desde UN dataset.json.

Entrena los clasificadores cada vez que se inicia el servidor; no usa modelos
externos para comprender texto. Whisper solo se usa para voz a texto.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import random
import re
import unicodedata

RUTA_BASE = Path(__file__).resolve().parent
ETIQUETAS = ("O", "B-PRODUCTO", "I-PRODUCTO", "B-CANTIDAD", "I-CANTIDAD")
MARCAS = re.compile(r"\[([^|\[\]]+)\|(PRODUCTO|CANTIDAD)\]")
PATRON_TOKENS = re.compile(r"\w+", re.UNICODE)
PATRON_TOKENS_CON_COMAS = re.compile(r"\w+|,", re.UNICODE)
# La tabla de números convierte una cantidad previamente reconocida por el
# modelo en un entero; NO decide dónde están las entidades.
NUMEROS = {
    "un": 1, "una": 1, "uno": 1, "dos": 2, "par": 2, "un par": 2,
    "tres": 3, "cuatro": 4, "cinco": 5, "seis": 6, "siete": 7,
    "ocho": 8, "nueve": 9, "diez": 10, "once": 11, "doce": 12,
    "trece": 13, "catorce": 14, "quince": 15, "dieciseis": 16,
    "diecisiete": 17, "dieciocho": 18, "diecinueve": 19, "veinte": 20,
}


def normalizar(texto: str) -> str:
    texto = unicodedata.normalize("NFKD", texto.lower().strip())
    return "".join(c for c in texto if not unicodedata.combining(c))


class FormaPedido:
    """Comparte la evidencia de una acción entre productos y cantidades distintos."""

    def __init__(self, ejemplos_entidades):
        nombres = set()
        for ejemplo in ejemplos_entidades:
            for nombre, tipo in MARCAS.findall(ejemplo["anotado"]):
                if tipo == "PRODUCTO":
                    nombres.add(normalizar(nombre))
        self.productos = self._patron(nombres)
        self.cantidades = self._patron(NUMEROS)

    @staticmethod
    def _patron(palabras):
        alternativas = "|".join(re.escape(p) for p in sorted(palabras, key=len, reverse=True))
        return re.compile(r"\b(?:" + alternativas + r")\b") if alternativas else None

    def __call__(self, frase):
        frase = normalizar(frase)
        if self.productos:
            frase = self.productos.sub(" producto ", frase)
        frase = self.cantidades.sub(" cantidad ", frase)
        frase = re.sub(r"\b\d+\b", " cantidad ", frase)
        return " ".join(PATRON_TOKENS.findall(frase))


class BayesTexto:
    """Naive Bayes multinomial propio (unigramas + bigramas, suavizado y LSE)."""

    def __init__(self, forma=None, *, conservar_comas=False):
        self.forma = forma
        self.patron_tokens = PATRON_TOKENS_CON_COMAS if conservar_comas else PATRON_TOKENS
        self.conteos = {}
        self.priores = Counter()
        self.totales = Counter()
        self.vocabulario = set()
        self.total_frases = 0

    def caracteristicas(self, frase: str) -> list[str]:
        palabras = self.patron_tokens.findall(self.forma(frase) if self.forma else normalizar(frase))
        return ["w:" + w for w in palabras] + [
            "b:" + palabras[i] + "_" + palabras[i + 1]
            for i in range(len(palabras) - 1)
        ]

    def entrenar(self, ejemplos: list[tuple[str, str]]):
        self.conteos = {}
        self.priores = Counter()
        self.totales = Counter()
        self.vocabulario = set()
        self.total_frases = 0
        vistas = set()
        for frase, tag in ejemplos:
            rasgos = self.caracteristicas(frase)
            if not rasgos:
                continue
            if self.forma:
                clave = (tuple(rasgos), tag)
                if clave in vistas:
                    continue
                vistas.add(clave)
            self.priores[tag] += 1
            self.total_frases += 1
            self.conteos.setdefault(tag, Counter()).update(rasgos)
            self.totales[tag] += len(rasgos)
            self.vocabulario.update(rasgos)
        if not self.total_frases:
            raise ValueError("El dataset de entrenamiento no tiene ejemplos.")

    def predecir(self, frase: str, umbral: float = 0.45) -> tuple[str, float]:
        rasgos = self.caracteristicas(frase)
        if not rasgos:
            return "desconocido", 0.0
        # El estado nunca basta por sí solo para inferir una intención.
        observados = sum(r in self.vocabulario for r in rasgos)
        if not observados:
            return "desconocido", 0.0
        K = len(self.vocabulario)
        scores = {}
        for tag, cuenta in self.priores.items():
            score = math.log(cuenta / self.total_frases)
            denom = self.totales[tag] + K
            for rasgo in rasgos:
                if rasgo in self.vocabulario:
                    score += math.log((self.conteos[tag][rasgo] + 1) / denom)
            scores[tag] = score
        maximo = max(scores.values())
        exps = {tag: math.exp(s - maximo) for tag, s in scores.items()}
        suma = sum(exps.values())
        probabilidades = {tag: p / suma for tag, p in exps.items()}
        ganador = max(probabilidades, key=probabilidades.get)
        confianza = probabilidades[ganador]
        if confianza < umbral:
            return "desconocido", confianza
        return ganador, confianza


class ClasificadorNaiveBayes:
    """Interfaz compatible con el cerebro_ia.py original."""

    def __init__(self, ruta_json: str | Path, datos=None, forma=None):
        if datos is None:
            datos = json.loads(Path(ruta_json).read_text(encoding="utf-8"))
        self.datos = datos["intenciones"]
        self.respuestas = {d["tag"]: d.get("respuestas", []) for d in self.datos}
        self.modelo = BayesTexto(forma or FormaPedido(datos.get("ejemplos_entidades", [])))
        self.entrenar()

    def entrenar(self):
        self.modelo.entrenar([
            (patron, item["tag"])
            for item in self.datos for patron in item["patrones"]
        ])

    def predecir(self, frase_nueva: str, umbral: float = 0.45):
        return self.modelo.predecir(frase_nueva, umbral)

    def obtener_respuesta(self, tag: str) -> str:
        opciones = self.respuestas.get(tag, [])
        return random.choice(opciones) if opciones else (
            "Disculpa, no logré entenderte. ¿Me lo puedes repetir?"
        )


class ClasificadorContextoNB:
    """Modelo supervisado con un clasificador separado por pregunta/estado.

    Evita que el mismo 'sí' se trate igual al pedir más artículos y al confirmar.
    Cada instancia aprende frases de contexto del único dataset.json.
    """
    def __init__(self, ejemplos: list[dict]):
        grupos = {}
        for ejemplo in ejemplos:
            clave = (ejemplo["estado"], ejemplo["pregunta"])
            grupos.setdefault(clave, []).append((ejemplo["frase"], ejemplo["accion"]))
        self.modelos = {}
        for clave, muestras in grupos.items():
            # Aquí la pausa cambia el sentido de «no, es todo» frente a «no es todo».
            modelo = BayesTexto(conservar_comas=clave == ("TOMANDO_ORDEN", "AGREGAR_MAS"))
            modelo.entrenar(muestras)
            self.modelos[clave] = modelo

    def predecir(self, texto: str, estado: str, pregunta: str | None,
                 umbral: float = 0.60) -> tuple[str, float]:
        modelo = self.modelos.get((estado, pregunta))
        return modelo.predecir(texto, umbral) if modelo else ("desconocido", 0.0)


def tokenizar(texto: str) -> list[dict]:
    return [{"texto": m.group(), "inicio": m.start(), "fin": m.end(),
             "clave": normalizar(m.group())} for m in PATRON_TOKENS.finditer(texto)]


def leer_anotacion(anotado: str) -> tuple[str, list[dict]]:
    """Convierte anotación legible a texto y posiciones exactas de entidades."""
    partes: list[str] = []
    entidades: list[dict] = []
    cursor = 0
    largo = 0
    for marca in MARCAS.finditer(anotado):
        previo = anotado[cursor:marca.start()]
        partes.append(previo)
        largo += len(previo)
        contenido, tipo = marca.group(1), marca.group(2)
        entidades.append({"tipo": tipo, "inicio": largo, "fin": largo + len(contenido),
                          "texto": contenido})
        partes.append(contenido)
        largo += len(contenido)
        cursor = marca.end()
    partes.append(anotado[cursor:])
    texto = "".join(partes)
    if "[" in texto or "]" in texto:
        raise ValueError(f"Anotación mal formada: {anotado!r}")
    return texto, entidades


def etiquetas_bio(texto: str, entidades: list[dict]) -> list[str]:
    tokens = tokenizar(texto)
    etiquetas = ["O"] * len(tokens)
    for entidad in entidades:
        indices = [i for i, tok in enumerate(tokens)
                   if tok["inicio"] >= entidad["inicio"] and tok["fin"] <= entidad["fin"]]
        if not indices or tokens[indices[0]]["inicio"] != entidad["inicio"] or tokens[indices[-1]]["fin"] != entidad["fin"]:
            raise ValueError(f"La anotación no coincide con tokens: {entidad}, {texto!r}")
        for j, i in enumerate(indices):
            if etiquetas[i] != "O":
                raise ValueError(f"Entidades superpuestas: {texto!r}")
            etiquetas[i] = ("B-" if j == 0 else "I-") + entidad["tipo"]
    return etiquetas


def caracteristicas(tokens: list[dict], i: int) -> list[str]:
    """Características léxicas y de contexto; el modelo aprende sus pesos."""
    w = tokens[i]["clave"]
    anterior = tokens[i - 1]["clave"] if i else "<inicio>"
    siguiente = tokens[i + 1]["clave"] if i + 1 < len(tokens) else "<fin>"
    anterior2 = tokens[i - 2]["clave"] if i >= 2 else "<inicio>"
    siguiente2 = tokens[i + 2]["clave"] if i + 2 < len(tokens) else "<fin>"
    forma = "DIGITOS" if w.isdigit() else ("ALFANUM" if any(c.isdigit() for c in w) else "LETRAS")
    return [
        "w=" + w,
        "w=" + w,  # refuerza identidad léxica: se aprende, no se codifican nombres
        "prev=" + anterior,
        "next=" + siguiente,
        "prev2=" + anterior2,
        "next2=" + siguiente2,
        "big_prev=" + anterior + "/" + w,
        "big_next=" + w + "/" + siguiente,
        "pref=" + w[:3],
        "suf=" + w[-3:],
        "len=" + str(min(len(w), 12)),
        "forma=" + forma,
    ]


def permitir_transicion(prev: str, actual: str) -> bool:
    """La gramática BIO no permite comenzar con I o cambiar de tipo con I."""
    if not actual.startswith("I-"):
        return True
    sufijo = actual[2:]
    return prev in ("B-" + sufijo, "I-" + sufijo)


class ExtractorEntidadesNB:
    def __init__(self, alpha: float = 0.5, peso_transicion: float = 1.5):
        self.alpha = alpha
        self.peso_transicion = peso_transicion
        self.conteo_etiquetas: Counter = Counter()
        self.conteos: dict[str, Counter] = {et: Counter() for et in ETIQUETAS}
        self.totales: Counter = Counter()
        self.vocabulario: set[str] = set()
        self.transiciones: dict[str, Counter] = {et: Counter() for et in ("<s>", *ETIQUETAS)}
        self.entrenado = False

    def entrenar(self, ejemplos: list[dict]) -> None:
        self.conteo_etiquetas.clear()
        self.conteos = {et: Counter() for et in ETIQUETAS}
        self.totales.clear()
        self.vocabulario.clear()
        self.transiciones = {et: Counter() for et in ("<s>", *ETIQUETAS)}
        for ejemplo in ejemplos:
            texto, entidades = leer_anotacion(ejemplo["anotado"])
            tokens = tokenizar(texto)
            etiquetas = etiquetas_bio(texto, entidades)
            anterior = "<s>"
            for i, etiqueta in enumerate(etiquetas):
                self.conteo_etiquetas[etiqueta] += 1
                self.transiciones[anterior][etiqueta] += 1
                anterior = etiqueta
                for rasgo in caracteristicas(tokens, i):
                    self.conteos[etiqueta][rasgo] += 1
                    self.totales[etiqueta] += 1
                    self.vocabulario.add(rasgo)
        if not self.conteo_etiquetas:
            raise ValueError("El dataset está vacío")
        self.entrenado = True

    def _puntaje_emision(self, etiqueta: str, rasgos: list[str]) -> float:
        # Prior suavizado; reduce el dominio de la clase O por su mayor frecuencia.
        total_tokens = sum(self.conteo_etiquetas.values())
        p = (self.conteo_etiquetas[etiqueta] + self.alpha) / (total_tokens + self.alpha * len(ETIQUETAS))
        score = 0.5 * math.log(p)
        denom = self.totales[etiqueta] + self.alpha * len(self.vocabulario)
        for rasgo in rasgos:
            if rasgo not in self.vocabulario:
                continue  # un rasgo nunca visto no debe inducir falsas evidencias
            score += math.log((self.conteos[etiqueta][rasgo] + self.alpha) / denom)
        return score

    def _puntaje_transicion(self, anterior: str, actual: str) -> float:
        opciones = [e for e in ETIQUETAS if permitir_transicion(anterior, e)]
        cuenta = self.transiciones[anterior]
        numerador = cuenta[actual] + self.alpha
        denominador = sum(cuenta[e] for e in opciones) + self.alpha * len(opciones)
        return self.peso_transicion * math.log(numerador / denominador)

    def predecir_etiquetas(self, texto: str) -> list[str]:
        if not self.entrenado:
            raise RuntimeError("Debes entrenar o cargar el modelo antes de predecir")
        tokens = tokenizar(texto)
        if not tokens:
            return []
        puntajes: dict[str, float] = {"<s>": 0.0}
        caminos: dict[str, list[str]] = {"<s>": []}
        for i in range(len(tokens)):
            rasgos = caracteristicas(tokens, i)
            nuevos: dict[str, float] = {}
            rutas: dict[str, list[str]] = {}
            for actual in ETIQUETAS:
                candidatos = [(puntaje + self._puntaje_transicion(anterior, actual), anterior)
                              for anterior, puntaje in puntajes.items()
                              if permitir_transicion(anterior, actual)]
                if not candidatos:
                    continue
                val, mejor_anterior = max(candidatos)
                nuevos[actual] = val + self._puntaje_emision(actual, rasgos)
                rutas[actual] = caminos[mejor_anterior] + [actual]
            puntajes, caminos = nuevos, rutas
        return caminos[max(puntajes, key=puntajes.get)]

    def detectar_entidades(self, texto: str) -> list[dict]:
        tokens = tokenizar(texto)
        etiquetas = self.predecir_etiquetas(texto)
        resultado: list[dict] = []
        for i, et in enumerate(etiquetas):
            if et == "O":
                continue
            tipo = et[2:]
            if et.startswith("I-") and resultado and resultado[-1]["tipo"] == tipo:
                resultado[-1]["fin"] = tokens[i]["fin"]
                resultado[-1]["texto"] = texto[resultado[-1]["inicio"]:tokens[i]["fin"]]
            else:
                resultado.append({"tipo": tipo, "inicio": tokens[i]["inicio"],
                                  "fin": tokens[i]["fin"], "texto": tokens[i]["texto"]})
        return resultado



def cantidad_a_entero(texto: str) -> int | None:
    clave = " ".join(normalizar(texto).split())
    if clave.isdigit():
        numero = int(clave)
        return numero if 1 <= numero <= 20 else None
    return NUMEROS.get(clave)


def menciones_con_cantidad(entidades: list[dict], texto: str | None = None, *, cantidad_omitida=1):
    """Asocia cantidades BIO y permite distinguir omisión de cantidad inválida."""
    productos = sorted((e for e in entidades if e["tipo"] == "PRODUCTO"), key=lambda e: e["inicio"])
    cantidades = [[] for _ in productos]
    siguiente = 0
    for numero in sorted((e for e in entidades if e["tipo"] == "CANTIDAD"), key=lambda e: e["inicio"]):
        while siguiente < len(productos) and productos[siguiente]["fin"] <= numero["inicio"]:
            siguiente += 1
        if not productos:
            break
        destino = siguiente
        if siguiente == len(productos):
            destino = siguiente - 1
        elif siguiente > 0 and texto:
            # En «pepperoni dos y queso tres», la conjunción separa artículos.
            entre = texto[numero["fin"]:productos[siguiente]["inicio"]]
            if re.search(r"\b(?:y|mas|tambien)\b|[,;]", normalizar(entre)):
                destino = siguiente - 1
        cantidades[destino].append(cantidad_a_entero(numero["texto"]))
    resultado = []
    for producto, valores in zip(productos, cantidades):
        if not valores:
            cantidad = cantidad_omitida
        elif len(valores) == 1:
            cantidad = valores[0]
        else:
            cantidad = None
        resultado.append((producto, cantidad))
    return resultado


def items_desde_entidades(entidades: list[dict], mapa_menu: dict, texto: str | None = None) -> list[dict]:
    items = []
    for entidad, cantidad in menciones_con_cantidad(entidades, texto):
        producto = mapa_menu.get(normalizar(entidad["texto"]))
        if producto is not None and cantidad is not None:
            items.append({"producto": producto, "cantidad": cantidad, "mencion": entidad["texto"]})
    return items


def extraer_productos_modelo(texto: str, mapa_menu: dict,
                             modelo: ExtractorEntidadesNB) -> list[tuple[dict, int]]:
    """Adaptador compatible con el resultado de servidor.extraer_productos."""
    return [(item["producto"], item["cantidad"])
            for item in items_desde_entidades(modelo.detectar_entidades(texto), mapa_menu, texto)]


def evaluar(modelo: ExtractorEntidadesNB, ejemplos: list[dict], mapa_menu: dict | None = None) -> dict:
    verdaderos_positivos = 0
    falsas_alarmas = 0
    omisiones = 0
    exactas = 0
    ejemplos_fallidos: list[dict] = []
    exactitud_items = 0
    for ejemplo in ejemplos:
        texto, gold = leer_anotacion(ejemplo["anotado"])
        esperado = {(e["tipo"], e["inicio"], e["fin"]) for e in gold}
        entidades = modelo.detectar_entidades(texto)
        obtenido = {(e["tipo"], e["inicio"], e["fin"]) for e in entidades}
        verdaderos_positivos += len(esperado & obtenido)
        falsas_alarmas += len(obtenido - esperado)
        omisiones += len(esperado - obtenido)
        exactas += esperado == obtenido
        falla = esperado != obtenido
        if mapa_menu is not None and "esperado" in ejemplo:
            prediccion = [(p["producto"]["nombre"], p["cantidad"])
                          for p in items_desde_entidades(entidades, mapa_menu, texto)]
            gold_items = [(p["producto"], p["cantidad"]) for p in ejemplo["esperado"]]
            exactitud_items += prediccion == gold_items
            falla = falla or prediccion != gold_items
        if falla:
            ejemplos_fallidos.append({"texto": texto, "predicho": entidades,
                                      "esperado": gold})
    precision = verdaderos_positivos / (verdaderos_positivos + falsas_alarmas) if verdaderos_positivos + falsas_alarmas else 0.0
    recall = verdaderos_positivos / (verdaderos_positivos + omisiones) if verdaderos_positivos + omisiones else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"ejemplos": len(ejemplos), "precision": precision, "recall": recall,
            "f1": f1, "exactitud_spans": exactas / len(ejemplos),
            "exactitud_items": (exactitud_items / len(ejemplos) if mapa_menu is not None else None),
            "errores": ejemplos_fallidos, "tp": verdaderos_positivos, "fp": falsas_alarmas, "fn": omisiones}




class CerebroPizzeria:
    """Entrena desde un único archivo de datos: intenciones + entidades + contexto."""

    def __init__(self, ruta_json: str | Path = RUTA_BASE / 'dataset.json'):
        self.ruta_json = Path(ruta_json)
        datos = json.loads(self.ruta_json.read_text(encoding='utf-8'))
        self.intenciones = ClasificadorNaiveBayes(self.ruta_json, datos)
        self.entidades = ExtractorEntidadesNB()
        ejemplos = datos['ejemplos_entidades']
        for i, ejemplo in enumerate(ejemplos, 1):
            try:
                texto, entidades = leer_anotacion(ejemplo['anotado'])
                etiquetas_bio(texto, entidades)
            except (KeyError, ValueError) as exc:
                raise ValueError(f'Error en ejemplo de entidades {i}: {exc}') from exc
        self.entidades.entrenar(ejemplos)
        self.contexto = ClasificadorContextoNB(datos['contextos'])
        # Aprende cuándo una frase mezcla cambios opuestos (no los ejecuta
        # todavía: solicita una aclaración para no modificar mal el carrito).
        self.compuestas = BayesTexto(self.intenciones.modelo.forma)
        self.compuestas.entrenar([
            (e['frase'], e['tipo']) for e in datos['operaciones_compuestas']
        ])
        self.pruebas_entidades = datos.get('prueba_entidades', [])
        self.vocabulario_voz = datos.get('vocabulario_voz', {})

    def extraer_productos(self, texto: str, mapa_menu: dict) -> list[tuple[dict,int]]:
        return extraer_productos_modelo(texto, mapa_menu, self.entidades)

    def evaluar_entidades(self, mapa_menu: dict | None = None) -> dict:
        return evaluar(self.entidades, self.pruebas_entidades, mapa_menu)


def main():
    cli = argparse.ArgumentParser(description='Entrenamiento NLU desde un único dataset.json')
    cli.add_argument('comando', choices=['probar', 'evaluar'], nargs='?', default='probar')
    cli.add_argument('frase', nargs='?', default='Quiero dos de pepperoni y una coca')
    args = cli.parse_args()
    cerebro = CerebroPizzeria()
    print('Intenciones:', len(cerebro.intenciones.datos))
    print('Entidades entrenadas (tokens):', sum(cerebro.entidades.conteo_etiquetas.values()))
    print('Modelos contextuales:', len(cerebro.contexto.modelos))
    if args.comando == 'evaluar':
        r = cerebro.evaluar_entidades()
        print(f"Prueba independiente: {r['ejemplos']} frases")
        print(f"Precision={r['precision']:.1%} | Recall={r['recall']:.1%} | F1={r['f1']:.1%}")
        print(f"Coincidencia exacta por frase: {r['exactitud_spans']:.1%}")
        print('Ejemplos con errores (hasta 10):')
        for e in r['errores'][:10]:
            print('-', e['texto'])
    else:
        print('Frase:', args.frase)
        print('Intención:', cerebro.intenciones.predecir(args.frase))
        print('Entidades:', cerebro.entidades.detectar_entidades(args.frase))


if __name__ == '__main__':
    main()
