"""Clase IncidenteVial: representa un incidente reportado al C5 de la CDMX."""

# Las 16 alcaldías: nombre sin acentos ni puntos -> nombre con el que se muestra
ALCALDIAS = {
    "ALVARO OBREGON": "ÁLVARO OBREGÓN",
    "AZCAPOTZALCO": "AZCAPOTZALCO",
    "BENITO JUAREZ": "BENITO JUÁREZ",
    "COYOACAN": "COYOACÁN",
    "CUAJIMALPA DE MORELOS": "CUAJIMALPA DE MORELOS",
    "CUAUHTEMOC": "CUAUHTÉMOC",
    "GUSTAVO A MADERO": "GUSTAVO A. MADERO",
    "IZTACALCO": "IZTACALCO",
    "IZTAPALAPA": "IZTAPALAPA",
    "MAGDALENA CONTRERAS": "LA MAGDALENA CONTRERAS",
    "MIGUEL HIDALGO": "MIGUEL HIDALGO",
    "MILPA ALTA": "MILPA ALTA",
    "TLAHUAC": "TLÁHUAC",
    "TLALPAN": "TLALPAN",
    "VENUSTIANO CARRANZA": "VENUSTIANO CARRANZA",
    "XOCHIMILCO": "XOCHIMILCO",
}

# Palabras en el tipo de incidente que indican gravedad Alta
PALABRAS_GRAVES = ["cadaver", "lesionado", "atropell", "prensado",
                   "volcadura", "ciclista", "motociclista", "desbarranc"]

SIN_ACENTOS = str.maketrans("ÁÉÍÓÚÜáéíóúü", "AEIOUUaeiouu")


def normalizar(texto):
    """Mayúsculas, sin acentos y solo letras y espacios. 'Gustavo A. Madero' -> 'GUSTAVO A MADERO'."""
    t = str(texto or "").translate(SIN_ACENTOS).upper()
    t = "".join(c if c.isalpha() else " " for c in t)
    return " ".join(t.split())


def clave_alcaldia(nombre):
    t = normalizar(nombre)
    for prefijo in ("ALCALDIA ", "DELEGACION ", "LA "):
        if t.startswith(prefijo):
            t = t[len(prefijo):]
    if t == "CUAJIMALPA":
        t = "CUAJIMALPA DE MORELOS"
    return t


def nombre_alcaldia(nombre):
    """Nombre estándar de la alcaldía, o 'SIN ALCALDÍA' si no es una de las 16."""
    return ALCALDIAS.get(clave_alcaldia(nombre), "SIN ALCALDÍA")


def buscar_alcaldia_en_texto(texto):
    """Busca el nombre de una alcaldía dentro de un texto (por ejemplo, una celda HTML)."""
    t = normalizar(texto)
    if "CUAJIMALPA" in t:
        return ALCALDIAS["CUAJIMALPA DE MORELOS"]
    for clave in ALCALDIAS:
        if clave in t:
            return ALCALDIAS[clave]
    return None


def clasificar_gravedad(tipo_incidente):
    """'Alta' si el tipo de incidente implica lesionados, fallecidos o usuarios vulnerables.

    El C5 no publica la gravedad: se calcula a partir del tipo de incidente con esta regla.
    """
    t = normalizar(tipo_incidente).lower()
    if "sin lesionados" in t:
        return "Baja"
    for palabra in PALABRAS_GRAVES:
        if palabra in t:
            return "Alta"
    return "Baja"


def letra_codigo_cierre(valor):
    """Letra del código de cierre: A, I, N, D (duplicado) o F (falso). Ej. '(F) Falso' -> 'F'."""
    texto = str(valor or "").strip().lstrip("(")
    if texto.upper() in ("", "N/A", "SIN_DATO"):
        return ""
    if len(texto) == 1 or not texto[1].isalpha():
        return texto[0].upper()
    return ""


class IncidenteVial:
    def __init__(self, folio, fecha, hora, dia_semana, alcaldia,
                 tipo_incidente, codigo_cierre, latitud, longitud, alcaldia_respaldo=None):
        self.folio = str(folio or "SIN_FOLIO").strip()
        self.fecha = str(fecha or "").strip()
        self.hora = str(hora or "").strip()
        self.dia_semana = str(dia_semana or "Desconocido").strip().capitalize()
        self.alcaldia = nombre_alcaldia(alcaldia)
        if self.alcaldia == "SIN ALCALDÍA":
            # Algunos registros traen "NA"; se intenta con la alcaldía del catálogo
            self.alcaldia = nombre_alcaldia(alcaldia_respaldo)
        self.tipo_incidente = str(tipo_incidente or "No especificado").strip()
        self.codigo_cierre = str(codigo_cierre or "SIN_DATO").strip()
        self.latitud = float(latitud)
        self.longitud = float(longitud)

    def gravedad(self):
        return clasificar_gravedad(self.tipo_incidente)

    def codigo_letra(self):
        return letra_codigo_cierre(self.codigo_cierre)

    def es_valido_cdmx(self):
        """Revisa que las coordenadas caigan dentro de un rectángulo que contiene a la CDMX."""
        return 19.0 <= self.latitud <= 19.65 and -99.40 <= self.longitud <= -98.90

    def to_dict(self):
        return {
            "folio": self.folio,
            "fecha": self.fecha,
            "hora": self.hora,
            "dia_semana": self.dia_semana,
            "alcaldia": self.alcaldia,
            "tipo_incidente": self.tipo_incidente,
            "codigo_cierre": self.codigo_cierre,
            "codigo_letra": self.codigo_letra(),
            "gravedad": self.gravedad(),
            "latitud": self.latitud,
            "longitud": self.longitud,
        }

    @classmethod
    def from_raw_dict(cls, fila):
        """Crea un IncidenteVial a partir de una fila del CSV del C5.

        El nombre de algunas columnas cambia según el año del archivo, por eso se prueban varios.
        Regresa None si la fila no es válida.
        """
        def primero(*claves):
            for c in claves:
                if fila.get(c) not in (None, ""):
                    return fila.get(c)
            return None

        try:
            lat = float(str(primero("latitud", "lat") or 0).replace(",", "."))
            lon = float(str(primero("longitud", "lon", "lng") or 0).replace(",", "."))
            incidente = cls(
                folio=primero("folio"),
                fecha=primero("fecha_creacion", "fecha"),
                hora=primero("hora_creacion", "hora"),
                dia_semana=primero("dia_semana"),
                alcaldia=primero("alcaldia_inicio", "delegacion_inicio", "alcaldia"),
                alcaldia_respaldo=primero("alcaldia_catalogo", "alcaldia_cierre"),
                tipo_incidente=primero("incidente_c4", "tipo_incidente"),
                codigo_cierre=primero("codigo_cierre"),
                latitud=lat,
                longitud=lon,
            )
        except (ValueError, TypeError):
            return None

        if incidente.es_valido_cdmx():
            return incidente
        return None
