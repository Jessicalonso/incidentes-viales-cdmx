"""Preprocesamiento con NumPy y Pandas: limpieza, variables de tiempo, distancia al Zócalo
y cruce con la población y superficie de cada alcaldía."""
from pathlib import Path

import numpy as np
import pandas as pd

from incidente import clasificar_gravedad, nombre_alcaldia

DATA_DIR = Path(__file__).resolve().parent / "data"
DIAS = {0: "Lunes", 1: "Martes", 2: "Miércoles", 3: "Jueves", 4: "Viernes", 5: "Sábado", 6: "Domingo"}


class ProcesadorVialidad:
    @staticmethod
    def distancia_haversine_km(lat1, lon1, lat2=19.4326, lon2=-99.1332):
        """Distancia en km entre dos puntos de la Tierra (por defecto, al Zócalo).

        Se usa la fórmula de Haversine porque la Tierra es una esfera y la distancia
        en línea recta entre coordenadas no sirve. Funciona con arreglos de NumPy completos.
        """
        lat1, lon1 = np.radians(lat1), np.radians(lon1)
        lat2, lon2 = np.radians(lat2), np.radians(lon2)
        a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
        return 2 * 6371 * np.arcsin(np.sqrt(a))  # 6371 km = radio de la Tierra

    def construir_dataset_analitico(self, df_inc=None, df_alc=None, exportar_csv=True):
        """Arma la tabla final para el análisis.

        Si no recibe los DataFrames, los lee de MongoDB.
        """
        if df_inc is None or df_alc is None:
            from base_datos import BaseDatosMongo
            db = BaseDatosMongo()
            df_inc = pd.DataFrame(db.obtener_incidentes())
            df_alc = pd.DataFrame(db.obtener_alcaldias())
            db.cerrar()
        if df_inc.empty:
            raise ValueError("No hay incidentes para procesar.")

        df = df_inc.copy()
        df["alcaldia"] = df["alcaldia"].map(nombre_alcaldia)

        # 1. Quedarse solo con incidentes confirmados (código A o I) y con alcaldía conocida
        antes = len(df)
        df = df[df["codigo_letra"].isin(["A", "I"])]
        df = df[df["alcaldia"] != "SIN ALCALDÍA"]
        print(f"[Procesador] Excluidos {antes - len(df)} registros no confirmados o sin alcaldía")

        # 2. Variables de tiempo
        fecha = pd.to_datetime(df["fecha"], errors="coerce", dayfirst=True, format="mixed")
        df["anio"] = fecha.dt.year
        df["mes"] = fecha.dt.month
        df["hora_num"] = pd.to_numeric(df["hora"].str.split(":").str[0], errors="coerce")

        # Los registros sin hora válida se descartan (no se inventan horas)
        validos = df["hora_num"].between(0, 23)
        print(f"[Procesador] Descartados {(~validos).sum()} registros sin hora válida")
        df = df[validos].copy()
        df["hora_num"] = df["hora_num"].astype(int)

        df["franja_horaria"] = pd.cut(df["hora_num"], bins=[-1, 5, 11, 18, 23],
                                      labels=["Madrugada", "Mañana", "Tarde", "Noche"]).astype(str)
        df["dia_semana"] = fecha.dt.dayofweek.map(DIAS).fillna(df["dia_semana"])
        df["es_fin_de_semana"] = df["dia_semana"].isin(["Sábado", "Sabado", "Domingo"]).astype(int)

        # 3. Variable objetivo: 1 = gravedad Alta, 0 = Baja
        if "gravedad" not in df.columns:
            df["gravedad"] = df["tipo_incidente"].map(clasificar_gravedad)
        df["gravedad_alta"] = (df["gravedad"] == "Alta").astype(int)

        # 4. Distancia al Zócalo
        df["distancia_centro_km"] = np.round(
            self.distancia_haversine_km(df["latitud"].to_numpy(), df["longitud"].to_numpy()), 2)

        # 5. Unir con la población y superficie de cada alcaldía
        alc = df_alc.copy()
        alc["alcaldia"] = alc["alcaldia"].map(nombre_alcaldia)
        alc = alc[["alcaldia", "poblacion", "superficie_km2"]]
        df = df.merge(alc, on="alcaldia", how="left")
        df["densidad_poblacional"] = np.round(df["poblacion"] / df["superficie_km2"], 2)

        df = df.reset_index(drop=True)
        if exportar_csv:
            DATA_DIR.mkdir(exist_ok=True)
            df.to_csv(DATA_DIR / "dataset_vialidad_limpio.csv", index=False, encoding="utf-8-sig")
            self.tabla_tasas_por_alcaldia(df).to_csv(
                DATA_DIR / "tasas_por_alcaldia.csv", index=False, encoding="utf-8-sig")
        return df

    @staticmethod
    def tabla_tasas_por_alcaldia(df):
        """Incidentes por cada 100 mil habitantes y por km² en cada alcaldía.

        Como se trabaja con una muestra, sirven para comparar alcaldías entre sí,
        no como cifras absolutas.
        """
        t = df.groupby("alcaldia").agg(
            incidentes=("folio", "size"),
            pct_gravedad_alta=("gravedad_alta", "mean"),
            poblacion=("poblacion", "first"),
            superficie_km2=("superficie_km2", "first"),
        ).reset_index()
        t["pct_gravedad_alta"] = (t["pct_gravedad_alta"] * 100).round(1)
        t["incidentes_por_100k_hab"] = (t["incidentes"] / t["poblacion"] * 100_000).round(2)
        t["incidentes_por_km2"] = (t["incidentes"] / t["superficie_km2"]).round(2)
        return t.sort_values("incidentes", ascending=False).reset_index(drop=True)
