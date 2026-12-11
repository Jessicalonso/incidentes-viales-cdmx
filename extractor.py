"""Extracción de datos:
- Incidentes viales del C5 (CSV descargado de Datos Abiertos CDMX).
- Población y superficie de las alcaldías (scraping de Wikipedia con BeautifulSoup).
"""
import json
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup

from incidente import IncidenteVial, buscar_alcaldia_en_texto, letra_codigo_cierre, nombre_alcaldia

URL_DATASET = "https://datos.cdmx.gob.mx/dataset/incidentes-viales-c5"
# Tabla "Boroughs of Mexico City": población (Censo 2020) y superficie de las 16 alcaldías
URL_ALCALDIAS = "https://en.wikipedia.org/wiki/Boroughs_of_Mexico_City"
DATA_DIR = Path(__file__).resolve().parent / "data"

# Tabla de respaldo por si el scraping falla.
# Población: Censo INEGI 2020. Superficie en km² (valores aproximados).
DEMOGRAFIA_RESPALDO = {
    "ÁLVARO OBREGÓN": (759137, 96.17),
    "AZCAPOTZALCO": (432205, 33.66),
    "BENITO JUÁREZ": (434153, 26.63),
    "COYOACÁN": (614447, 54.40),
    "CUAJIMALPA DE MORELOS": (217686, 80.95),
    "CUAUHTÉMOC": (545884, 32.40),
    "GUSTAVO A. MADERO": (1173351, 94.07),
    "IZTACALCO": (404695, 23.30),
    "IZTAPALAPA": (1835486, 113.00),
    "LA MAGDALENA CONTRERAS": (247622, 63.40),
    "MIGUEL HIDALGO": (414470, 46.99),
    "MILPA ALTA": (152685, 228.41),
    "TLÁHUAC": (392313, 85.34),
    "TLALPAN": (699928, 312.00),
    "VENUSTIANO CARRANZA": (443704, 33.40),
    "XOCHIMILCO": (442178, 125.17),
}


def _a_numero(texto):
    """Convierte textos como '1 835 486', '1,835,486' o '117,5' en número. None si no se puede."""
    t = str(texto).split("[")[0]                     # quita notas como [1]
    t = t.replace("\xa0", "").replace(" ", "").strip()
    partes = t.split(",")
    if len(partes) == 2 and len(partes[1]) != 3:     # coma decimal: '117,5'
        t = partes[0] + "." + partes[1]
    else:                                            # comas de miles: '1,835,486'
        t = t.replace(",", "")
    try:
        return float(t)
    except ValueError:
        return None


def parsear_tabla_alcaldias(html):
    """Busca en el HTML la tabla que tenga columnas de población y superficie."""
    soup = BeautifulSoup(html, "html.parser")
    for tabla in soup.find_all("table"):
        filas = tabla.find_all("tr")
        if not filas:
            continue

        # Encabezados. Si un encabezado abarca varias columnas (colspan), se repite
        # para que cada posición coincida con las celdas de las filas de datos.
        encabezados = []
        for celda in filas[0].find_all(["th", "td"]):
            texto = celda.get_text(" ", strip=True).lower()
            encabezados += [texto] * int(celda.get("colspan", 1))

        col_pob = col_sup = None
        for i, h in enumerate(encabezados):
            if col_pob is None and ("poblaci" in h or "population" in h):
                col_pob = i  # la primera columna de población (2020)
            if col_sup is None and ("superficie" in h or "area" in h or "km" in h):
                col_sup = i  # la primera columna de superficie (km²)
        if col_pob is None or col_sup is None:
            continue  # esta tabla no es la que buscamos

        resultado = []
        for fila in filas[1:]:
            celdas = [c.get_text(" ", strip=True) for c in fila.find_all(["th", "td"])]
            if len(celdas) != len(encabezados):
                continue
            nombre = buscar_alcaldia_en_texto(celdas[0])
            poblacion, superficie = _a_numero(celdas[col_pob]), _a_numero(celdas[col_sup])
            if nombre and poblacion and superficie:
                resultado.append({"alcaldia": nombre, "poblacion": int(poblacion),
                                  "superficie_km2": superficie})
        if len(resultado) == 16:
            return resultado
    return []


class ExtractorCDMX:
    def __init__(self, limite_registros=5000):
        self.limite = limite_registros
        self.headers = {"User-Agent": "Mozilla/5.0 (proyecto escolar IPN)"}
        DATA_DIR.mkdir(exist_ok=True)

    # ------------------------------------------------------------------ incidentes C5
    def extraer_incidentes_c5(self, usar_cache_local=False):
        """Lee los incidentes. Usa la muestra guardada en data/ si existe; si no, el CSV descargado."""
        cache = DATA_DIR / "incidentes_c5_cdmx.json"

        if usar_cache_local and cache.exists():
            with open(cache, encoding="utf-8") as f:
                registros = json.load(f)
            print(f"[Extractor] {len(registros)} registros cargados desde {cache.name}")
        elif self._csv_manuales():
            archivos = self._csv_manuales()
            partes = []
            for ruta in archivos:
                print(f"[Extractor] Leyendo {ruta.name} (puede tardar, el archivo es grande)...")
                try:
                    parte = pd.read_csv(ruta, dtype=str, keep_default_na=False, encoding="utf-8")
                except UnicodeDecodeError:
                    parte = pd.read_csv(ruta, dtype=str, keep_default_na=False, encoding="latin-1")
                parte.columns = [c.strip().lower() for c in parte.columns]
                partes.append(parte)
            df = pd.concat(partes, ignore_index=True)
            print(f"[Extractor] {len(df)} registros en total")

            # Solo incidentes confirmados: código de cierre A (afirmativo) o I (informativo).
            # Se descartan D (duplicado), F (falso) y N (negativo: la unidad no encontró el incidente).
            df = df[df["codigo_cierre"].map(letra_codigo_cierre).isin(["A", "I"])]
            print(f"[Extractor] {len(df)} registros con código de cierre A o I")

            # Muestra aleatoria del conjunto completo (todos los años juntos)
            if len(df) > self.limite:
                df = df.sample(n=self.limite, random_state=42)
            registros = df.to_dict(orient="records")
            with open(cache, "w", encoding="utf-8") as f:
                json.dump(registros, f, ensure_ascii=False)
            print(f"[Extractor] Muestra de {len(registros)} registros guardada en {cache.name}")
        else:
            raise FileNotFoundError(
                f"No hay datos. Descarga los CSV desde {URL_DATASET} y guárdalos en {DATA_DIR} "
                f"con nombres que empiecen por 'incidentes_c5_' (por ejemplo incidentes_c5_2019_2021.csv)"
            )

        return self._a_objetos(registros)

    @staticmethod
    def _csv_manuales():
        """Todos los CSV del C5 que el usuario guardó en data/ (nombre que empieza por 'incidentes_c5_')."""
        return sorted(DATA_DIR.glob("incidentes_c5_*.csv"))

    def _a_objetos(self, registros):
        """Convierte cada registro en un IncidenteVial y descarta los que no son válidos."""
        incidentes = [IncidenteVial.from_raw_dict(r) for r in registros]
        validos = [inc for inc in incidentes if inc is not None]
        print(f"[Extractor] {len(validos)} incidentes válidos "
              f"({len(registros) - len(validos)} descartados por coordenadas o formato)")
        return validos

    # ------------------------------------------------------------------ demografía
    def scrapear_demografia_alcaldias(self):
        """Población y superficie por alcaldía. Si el scraping falla, usa la tabla de respaldo."""
        print("[Scraper] Extrayendo población y superficie de las alcaldías...")
        alcaldias = []
        try:
            resp = requests.get(URL_ALCALDIAS, headers=self.headers, timeout=20)
            resp.raise_for_status()
            alcaldias = parsear_tabla_alcaldias(resp.text)
        except requests.RequestException as error:
            print(f"[Scraper] Error de red: {error}")

        if alcaldias:
            fuente = "wikipedia"
        else:
            print("[Scraper] No se pudo leer la tabla; se usa la tabla de respaldo.")
            alcaldias = [{"alcaldia": nombre_alcaldia(n), "poblacion": p, "superficie_km2": s}
                         for n, (p, s) in DEMOGRAFIA_RESPALDO.items()]
            fuente = "respaldo"

        for fila in alcaldias:
            fila["fuente"] = fuente
        print(f"[Scraper] {len(alcaldias)} alcaldías listas (fuente: {fuente})")
        return alcaldias
