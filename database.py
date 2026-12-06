import math
import sqlite3
import unicodedata
from pathlib import Path


DB_PATH = Path(__file__).resolve().parent / "pizzeria.db"

ESTADOS_ORDEN = ("pendiente", "preparando", "listo", "entregado", "cancelado")
TRANSICIONES_ORDEN = {
    "pendiente": {"preparando", "cancelado"},
    "preparando": {"listo", "cancelado"},
    "listo": {"entregado", "cancelado"},
    "entregado": set(),
    "cancelado": set(),
}

# Nombre, tipo, precio y formas en las que el cliente puede pedirlo.
MENU_INICIAL = [
    # Pizzas
    ("pepperoni", "pizza", 150.0, "pepperoni,peperoni,peperonis,pepperonis"),
    ("hawaiana", "pizza", 160.0, "hawaiana,hawaianas,hawayana"),
    ("queso", "pizza", 130.0, "queso,quesos,margarita"),
    ("mexicana", "pizza", 170.0, "mexicana,mexicanas"),
    ("carnes", "pizza", 180.0, "carnes,carne,carnes frias"),

    # Bebidas
    ("agua", "bebida", 20.0, "agua,aguas,botella"),
    ("Sprite", "bebida", 40.0, "sprite,esprite"),
    ("Coca-Cola", "bebida", 40.0, "coca cola,coca-cola,cocacola,coca,cocas"),
    ("Squirt", "bebida", 40.0, "squirt,escuirt"),
    ("Manzanita", "bebida", 40.0, "manzanita,manzanitas"),
    ("Mirinda de fresa", "bebida", 40.0, "mirinda de fresa,mirinda fresa"),
    ("Mirinda de naranja", "bebida", 40.0, "mirinda de naranja,mirinda naranja"),
]


def normalizar_clave(texto):
    texto = unicodedata.normalize("NFKD", texto.lower().strip())
    return "".join(c for c in texto if not unicodedata.combining(c))


def conectar():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def inicializar_db():
    with conectar() as conn:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS menu (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                nombre TEXT UNIQUE NOT NULL,
                tipo TEXT NOT NULL CHECK(tipo IN ('pizza', 'bebida')),
                precio REAL NOT NULL,
                sinonimos TEXT NOT NULL,
                disponible INTEGER DEFAULT 1
            );

            CREATE TABLE IF NOT EXISTS ordenes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                telefono TEXT,
                nombre_cliente TEXT NOT NULL,
                tipo_entrega TEXT DEFAULT 'recoger',
                total REAL NOT NULL,
                estado TEXT DEFAULT 'pendiente',
                creado_en TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS orden_detalle (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                orden_id INTEGER NOT NULL,
                producto TEXT NOT NULL,
                cantidad INTEGER NOT NULL,
                precio_unitario REAL NOT NULL,
                subtotal REAL NOT NULL,
                FOREIGN KEY (orden_id) REFERENCES ordenes(id) ON DELETE CASCADE
            );
        """)

        # Agrega solo filas nuevas para evitar escrituras en un catálogo ya inicializado.
        conn.executemany("""
            INSERT INTO menu (nombre, tipo, precio, sinonimos)
            SELECT ?, ?, ?, ?
            WHERE NOT EXISTS (SELECT 1 FROM menu WHERE nombre = ?)
        """, [(*fila, fila[0]) for fila in MENU_INICIAL])

        # Los pedidos históricos conservan el detalle "refresco".
        conn.execute("""
            UPDATE menu
            SET disponible = 0
            WHERE tipo = 'bebida' AND nombre = 'refresco' AND disponible IS NOT 0
        """)


def obtener_menu_activo():
    with conectar() as conn:
        filas = conn.execute("""
            SELECT id, nombre, tipo, precio, sinonimos
            FROM menu
            WHERE disponible = 1
            ORDER BY id
        """).fetchall()

    return _mapear_menu(filas)


def menu_inicial():
    """Catálogo de demostración para entrenar y probar sin abrir SQLite."""
    return _mapear_menu(
        dict(nombre=nombre, tipo=tipo, precio=precio, sinonimos=sinonimos)
        for nombre, tipo, precio, sinonimos in MENU_INICIAL
    )


def _mapear_menu(filas):
    mapa, productos = {}, []

    for fila in filas:
        producto = {
            "nombre": fila["nombre"],
            "tipo": fila["tipo"],
            "precio": float(fila["precio"]),
        }
        if "id" in fila.keys():
            producto["id"] = fila["id"]
        productos.append(producto)

        for alias in [fila["nombre"], *fila["sinonimos"].split(",")]:
            clave = normalizar_clave(alias)
            if clave:
                mapa[clave] = producto

    return mapa, productos


def guardar_orden(telefono, nombre_cliente, carrito, tipo_entrega="recoger"):
    if not carrito:
        raise ValueError("No se puede guardar una orden vacía.")

    for item in carrito.values():
        if type(item["cantidad"]) is not int or item["cantidad"] <= 0:
            raise ValueError("La cantidad debe ser un entero positivo.")
        if not math.isfinite(item["precio"]) or item["precio"] < 0:
            raise ValueError("El precio debe ser válido.")

    total = sum(item["precio"] * item["cantidad"] for item in carrito.values())

    with conectar() as conn:
        cursor = conn.execute("""
            INSERT INTO ordenes
                (telefono, nombre_cliente, tipo_entrega, total, estado)
            VALUES (?, ?, ?, ?, 'pendiente')
        """, (
            telefono or "Desconocido",
            nombre_cliente.strip() or "Cliente",
            tipo_entrega,
            total,
        ))
        orden_id = cursor.lastrowid

        detalles = [
            (
                orden_id,
                nombre,
                item["cantidad"],
                item["precio"],
                item["cantidad"] * item["precio"],
            )
            for nombre, item in carrito.items()
        ]

        conn.executemany("""
            INSERT INTO orden_detalle
                (orden_id, producto, cantidad, precio_unitario, subtotal)
            VALUES (?, ?, ?, ?, ?)
        """, detalles)

    return orden_id, total


def obtener_ultimas_ordenes(limite=15, *, incluir_activas=False):
    with conectar() as conn:
        ordenes = conn.execute("""
            SELECT id, telefono, nombre_cliente, tipo_entrega, total, estado, creado_en
            FROM ordenes
            WHERE id IN (SELECT id FROM ordenes ORDER BY id DESC LIMIT ?)
                OR (? AND estado IN ('pendiente', 'preparando', 'listo'))
            ORDER BY id DESC
        """, (limite, incluir_activas)).fetchall()

        resultado = []
        for orden in ordenes:
            detalles = conn.execute("""
                SELECT producto, cantidad, precio_unitario, subtotal
                FROM orden_detalle
                WHERE orden_id = ?
                ORDER BY id
            """, (orden["id"],)).fetchall()

            registro = dict(orden)
            registro["detalles"] = [dict(detalle) for detalle in detalles]
            resultado.append(registro)

    return resultado


def actualizar_estado_orden(orden_id, nuevo_estado):
    """Avanza una orden por el flujo de cocina sin saltarse etapas."""
    if nuevo_estado not in ESTADOS_ORDEN:
        raise ValueError("Estado de orden no válido.")

    with conectar() as conn:
        conn.execute("BEGIN IMMEDIATE")
        orden = conn.execute(
            "SELECT id, estado FROM ordenes WHERE id = ?",
            (orden_id,),
        ).fetchone()

        if orden is None:
            raise LookupError("La orden no existe.")

        estado_actual = orden["estado"]

        if nuevo_estado == estado_actual:
            return estado_actual

        if nuevo_estado not in TRANSICIONES_ORDEN.get(estado_actual, set()):
            raise ValueError(
                f"No se puede cambiar una orden de {estado_actual} "
                f"a {nuevo_estado}."
            )

        conn.execute(
            "UPDATE ordenes SET estado = ? WHERE id = ?",
            (nuevo_estado, orden_id),
        )

    return nuevo_estado


if __name__ == "__main__":
    inicializar_db()
    _, productos = obtener_menu_activo()
    print(f"Base de datos lista en {DB_PATH}")
    for producto in productos:
        print(f"{producto['nombre']}: ${producto['precio']:.0f}")
