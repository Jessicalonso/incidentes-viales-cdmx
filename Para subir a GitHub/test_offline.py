"""Pruebas sin internet ni MongoDB. Usan datos INVENTADOS: solo revisan que el código funcione.

Ejecutar:  python test_offline.py
"""
import random
import tempfile
from pathlib import Path

import pandas as pd

from extractor import DEMOGRAFIA_RESPALDO, _a_numero, parsear_tabla_alcaldias
from incidente import IncidenteVial, clasificar_gravedad, letra_codigo_cierre, nombre_alcaldia
import modelado
from modelado import ModeladorVialidad
from procesador import ProcesadorVialidad


def test_alcaldias():
    assert nombre_alcaldia("GUSTAVO A MADERO") == nombre_alcaldia("Gustavo A. Madero") == "GUSTAVO A. MADERO"
    assert nombre_alcaldia("Magdalena Contreras") == nombre_alcaldia("LA MAGDALENA CONTRERAS")
    assert nombre_alcaldia("CUAUHTEMOC") == nombre_alcaldia("Cuauhtémoc") == "CUAUHTÉMOC"
    assert nombre_alcaldia("Cuajimalpa") == "CUAJIMALPA DE MORELOS"
    assert nombre_alcaldia("Naucalpan") == "SIN ALCALDÍA"


def test_gravedad_y_codigo():
    assert clasificar_gravedad("accidente-choque sin lesionados") == "Baja"
    assert clasificar_gravedad("accidente-choque con lesionados") == "Alta"
    assert clasificar_gravedad("cadáver-atropellado") == "Alta"
    assert letra_codigo_cierre("(F) El operador identifica que la emergencia es falsa") == "F"
    assert letra_codigo_cierre("A") == "A"
    assert letra_codigo_cierre("N/A") == ""
    assert letra_codigo_cierre("Afirmativo") == ""


def test_scraping():
    # Imita la tabla de Wikipedia: "Land area" abarca 2 columnas (km² y sq mi)
    filas = ""
    for nombre, (pob, sup) in DEMOGRAFIA_RESPALDO.items():
        filas += (f"<tr><th>{nombre.title()}</th><td></td><td>{pob:,}</td><td>{pob - 1000:,}</td>"
                  f"<td>+1%</td><td>{sup}</td><td>{sup / 2.59:.1f}</td><td>1/km2</td><td>1826</td></tr>")
    html = ("<table><tr><th>Name</th><th>Seal</th><th>Population (2020)</th><th>Population (2010)</th>"
            "<th>Change</th><th colspan='2'>Land area</th><th>Population density (2020)</th>"
            "<th>Incorporation date</th></tr><tr><th>km2</th><th>sq mi</th></tr>" + filas + "</table>")
    resultado = parsear_tabla_alcaldias(html)
    assert len(resultado) == 16
    iztapalapa = [r for r in resultado if r["alcaldia"] == "IZTAPALAPA"][0]
    assert iztapalapa["poblacion"] == 1835486 and iztapalapa["superficie_km2"] == 113.0
    assert _a_numero("1 835 486") == 1835486
    assert _a_numero("1,835,486") == 1835486
    assert _a_numero("117,5") == 117.5


def datos_inventados(n=1500):
    rnd = random.Random(1)
    alcaldias = ["GUSTAVO A MADERO", "Iztapalapa", "CUAUHTEMOC", "ALVARO OBREGON",
                 "COYOACAN", "TLALPAN", "Benito Juárez"]
    tipos = ["accidente-choque sin lesionados", "accidente-choque con lesionados",
             "accidente-atropellado", "accidente-motociclista", "accidente-choque sin lesionados"]
    cierres = ["(A) afirmativo", "(I) informativo", "(N) negativo", "(F) falso", "(D) duplicado"]
    filas = []
    for i in range(n):
        filas.append({
            "folio": f"F{i}",
            "fecha_creacion": f"2023-{rnd.randint(1, 12):02d}-{rnd.randint(1, 28):02d}",
            "hora_creacion": f"{rnd.randint(0, 23):02d}:{rnd.randint(0, 59):02d}:00",
            "dia_semana": "LUNES",
            "delegacion_inicio": rnd.choice(alcaldias),
            "incidente_c4": rnd.choice(tipos),
            "codigo_cierre": rnd.choice(cierres),
            "latitud": str(rnd.uniform(19.25, 19.55)),
            "longitud": str(rnd.uniform(-99.25, -99.02)),
        })
    filas.append({"folio": "FUERA", "latitud": "20.5", "longitud": "-100.1"})  # fuera de la CDMX
    return filas


def test_flujo_completo():
    incidentes = [IncidenteVial.from_raw_dict(f) for f in datos_inventados()]
    incidentes = [inc for inc in incidentes if inc is not None]
    assert len(incidentes) == 1500  # el registro fuera de la CDMX se descarta

    df_inc = pd.DataFrame([inc.to_dict() for inc in incidentes])
    df_alc = pd.DataFrame([{"alcaldia": n, "poblacion": p, "superficie_km2": s}
                           for n, (p, s) in DEMOGRAFIA_RESPALDO.items()])
    procesador = ProcesadorVialidad()
    df = procesador.construir_dataset_analitico(df_inc, df_alc, exportar_csv=False)
    assert df["codigo_letra"].isin(["A", "I"]).all()
    assert df["poblacion"].notna().all()
    assert df["distancia_centro_km"].between(0, 60).all()

    # Las gráficas y tablas de esta prueba (datos inventados) van a una carpeta temporal,
    # para no reemplazar los resultados reales de data/
    modelado.DATA_DIR = Path(tempfile.mkdtemp())
    modelador = ModeladorVialidad(df)
    modelador.entrenar_clasificador()
    modelador.metodo_del_codo(k_max=6)
    resumen = modelador.agrupar_zonas(k=5)
    assert resumen["n_incidentes"].sum() == len(df)


if __name__ == "__main__":
    test_alcaldias()
    print("OK  alcaldías")
    test_gravedad_y_codigo()
    print("OK  gravedad y código de cierre")
    test_scraping()
    print("OK  scraping")
    test_flujo_completo()
    print("OK  flujo completo")
    print("\nTodas las pruebas pasaron.")
