"""Programa principal: extrae -> guarda en MongoDB -> procesa -> modela.

Ejemplos:
    python main.py --usar-cache --sin-mongo --modelar   # prueba rápida, sin MongoDB ni internet
    python main.py --usar-cache --modelar               # flujo completo con MongoDB
"""
import argparse

import pandas as pd

from extractor import ExtractorCDMX
from modelado import ModeladorVialidad
from procesador import ProcesadorVialidad


def main():
    parser = argparse.ArgumentParser(description="Proyecto Incidentes Viales C5 - CDMX")
    parser.add_argument("--limite", type=int, default=5000, help="tamaño de la muestra (default 5000)")
    parser.add_argument("--usar-cache", action="store_true", help="usar la muestra guardada en data/")
    parser.add_argument("--sin-mongo", action="store_true", help="no usar MongoDB")
    parser.add_argument("--modelar", action="store_true", help="entrenar Random Forest y KMeans")
    args = parser.parse_args()

    # 1. Extracción
    extractor = ExtractorCDMX(limite_registros=args.limite)
    incidentes = extractor.extraer_incidentes_c5(usar_cache_local=args.usar_cache)
    alcaldias = extractor.scrapear_demografia_alcaldias()

    # 2. Almacenamiento y 3. Procesamiento
    procesador = ProcesadorVialidad()
    if args.sin_mongo:
        df_inc = pd.DataFrame([inc.to_dict() for inc in incidentes])
        df_alc = pd.DataFrame(alcaldias)
        df = procesador.construir_dataset_analitico(df_inc, df_alc)
    else:
        from base_datos import BaseDatosMongo
        db = BaseDatosMongo()
        n_inc = db.guardar_incidentes(incidentes)
        n_alc = db.guardar_alcaldias(alcaldias)
        print(f"\n[MongoDB] Guardados {n_inc} incidentes y {n_alc} alcaldías")
        print("\nTop 5 alcaldías con más incidentes (consulta en MongoDB):")
        for fila in db.top_alcaldias(5):
            print(f"  - {fila['_id']}: {fila['total']} incidentes")
        db.cerrar()
        df = procesador.construir_dataset_analitico()  # lee los datos desde MongoDB

    print(f"\n[Procesador] Dataset listo: {df.shape[0]} filas x {df.shape[1]} columnas")
    print(df[["folio", "alcaldia", "tipo_incidente", "gravedad", "franja_horaria", "distancia_centro_km"]].head())
    print("\nTasas por alcaldía:")
    print(procesador.tabla_tasas_por_alcaldia(df).to_string(index=False))

    # 4. Modelado
    if args.modelar:
        modelador = ModeladorVialidad(df)
        modelador.entrenar_clasificador()
        modelador.metodo_del_codo()
        modelador.agrupar_zonas(k=6)  # k elegido con el método del codo


if __name__ == "__main__":
    main()
