"""Modelos de aprendizaje automático para los incidentes viales.

- Clasificación supervisada (Random Forest): ¿el incidente es de gravedad Alta?
- Agrupamiento no supervisado (KMeans): ¿en qué zonas se concentran los incidentes?
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # guarda las gráficas en archivo sin abrir ventanas
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

DATA_DIR = Path(__file__).resolve().parent / "data"


class ModeladorVialidad:
    def __init__(self, df, semilla=42):
        self.df = df.copy()
        self.semilla = semilla  # para que los resultados se puedan repetir
        DATA_DIR.mkdir(exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Clasificación supervisada
    # ------------------------------------------------------------------
    def preparar_variables(self):
        """Arma la tabla X (variables de entrada) y la columna y (lo que queremos predecir).

        `tipo_incidente` NO se usa como entrada porque la gravedad se calculó a partir de
        esa columna; usarla sería darle la respuesta al modelo.
        """
        # Variables de texto -> columnas de 0 y 1 (one-hot) con pandas
        X = pd.get_dummies(self.df[["alcaldia", "franja_horaria"]])

        # Variables numéricas
        X["hora_num"] = self.df["hora_num"]
        X["es_fin_de_semana"] = self.df["es_fin_de_semana"]
        X["distancia_centro_km"] = self.df["distancia_centro_km"]

        y = self.df["gravedad_alta"]
        return X, y

    def entrenar_clasificador(self):
        X, y = self.preparar_variables()

        # 75 % de los datos para entrenar y 25 % para probar
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.25, random_state=self.semilla, stratify=y
        )

        # Random Forest: muchos árboles de decisión que "votan" la respuesta.
        # max_depth=5 limita la profundidad de los árboles: sin límite, el modelo se
        # aprende de memoria los datos de entrenamiento (sobreajuste).
        # class_weight="balanced" compensa que una clase tenga más registros que la otra.
        modelo = RandomForestClassifier(
            n_estimators=100, max_depth=5, class_weight="balanced", random_state=self.semilla
        )
        modelo.fit(X_train, y_train)
        y_pred = modelo.predict(X_test)

        # Baseline: exactitud de un "modelo" que siempre dice la clase más común.
        # Si Random Forest no le gana a esto, no aprendió nada útil.
        clase_comun = y_train.value_counts().idxmax()
        exactitud_base = (y_test == clase_comun).mean()

        print("\n=== CLASIFICACIÓN (Random Forest) ===")
        print(f"Exactitud del baseline (siempre clase más común): {exactitud_base:.3f}")
        print(f"Exactitud de Random Forest en entrenamiento:      {accuracy_score(y_train, modelo.predict(X_train)):.3f}")
        print(f"Exactitud de Random Forest en prueba:             {accuracy_score(y_test, y_pred):.3f}")
        print(classification_report(y_test, y_pred, target_names=["Baja", "Alta"], zero_division=0))
        print("Matriz de confusión (filas = real, columnas = predicho):")
        print(confusion_matrix(y_test, y_pred))

        # ¿Qué variables usó más el modelo para decidir?
        importancia = pd.Series(modelo.feature_importances_, index=X.columns)
        importancia = importancia.sort_values(ascending=False).head(10)
        print("\nLas 10 variables más importantes:")
        print(importancia.round(3).to_string())

        self.modelo_rf = modelo
        return modelo

    # ------------------------------------------------------------------
    # 2. Agrupamiento no supervisado
    # ------------------------------------------------------------------
    def metodo_del_codo(self, k_max=12):
        """Prueba varios valores de k y grafica la inercia para elegir un k razonable."""
        coords = self.df[["latitud", "longitud"]]
        valores_k = list(range(2, k_max + 1))
        inercias = []
        for k in valores_k:
            km = KMeans(n_clusters=k, n_init=10, random_state=self.semilla)
            km.fit(coords)
            inercias.append(km.inertia_)

        plt.figure(figsize=(6, 4))
        plt.plot(valores_k, inercias, marker="o")
        plt.xlabel("Número de clústeres (k)")
        plt.ylabel("Inercia")
        plt.title("Método del codo")
        plt.tight_layout()
        plt.savefig(DATA_DIR / "metodo_del_codo.png", dpi=130)
        plt.close()
        print("\n[KMeans] Gráfica del método del codo guardada en data/metodo_del_codo.png")

    def agrupar_zonas(self, k=6):
        """Agrupa los incidentes según su ubicación (latitud y longitud)."""
        coords = self.df[["latitud", "longitud"]]
        kmeans = KMeans(n_clusters=k, n_init=10, random_state=self.semilla)
        self.df["cluster"] = kmeans.fit_predict(coords)

        # Resumen de cada clúster
        resumen = self.df.groupby("cluster").agg(
            n_incidentes=("latitud", "size"),
            pct_gravedad_alta=("gravedad_alta", "mean"),
            lat_centro=("latitud", "mean"),
            lon_centro=("longitud", "mean"),
            alcaldia_principal=("alcaldia", lambda s: s.mode()[0]),
        )
        resumen["pct_gravedad_alta"] = (resumen["pct_gravedad_alta"] * 100).round(1)
        resumen = resumen.sort_values("n_incidentes", ascending=False)

        print(f"\n=== AGRUPAMIENTO (KMeans, k={k}) ===")
        print(resumen.round(4).to_string())
        resumen.to_csv(DATA_DIR / "resumen_clusters.csv", encoding="utf-8-sig")

        # Mapa de los clústeres
        plt.figure(figsize=(7, 7))
        plt.scatter(self.df["longitud"], self.df["latitud"], c=self.df["cluster"],
                    s=6, cmap="tab10", alpha=0.6)
        centros = kmeans.cluster_centers_
        plt.scatter(centros[:, 1], centros[:, 0], c="black", marker="x", s=80, label="Centros")
        plt.xlabel("Longitud")
        plt.ylabel("Latitud")
        plt.title(f"Zonas de incidentes viales (KMeans, k={k})")
        plt.legend()
        plt.tight_layout()
        plt.savefig(DATA_DIR / "clusters_zonas_criticas.png", dpi=130)
        plt.close()
        print("[KMeans] Mapa guardado en data/clusters_zonas_criticas.png")

        return resumen
