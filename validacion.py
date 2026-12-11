"""Pruebas que justifican las decisiones del proyecto.

Uso:
    py validacion.py

Usa la muestra guardada en data/incidentes_c5_cdmx.json (no necesita internet ni MongoDB)
y responde a cuatro preguntas:

1. ¿El resultado depende de la semilla con que se separan entrenamiento y prueba?
2. ¿Random Forest falla por el algoritmo o porque faltan variables? (se compara con otros modelos)
3. ¿Por qué limitar la profundidad de los árboles a 5?
4. ¿Cuántas zonas usar en KMeans? (método del codo y coeficiente de silueta)
"""
import contextlib
import io
import warnings

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score, silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from extractor import DEMOGRAFIA_RESPALDO, ExtractorCDMX
from incidente import nombre_alcaldia
from modelado import ModeladorVialidad
from procesador import ProcesadorVialidad

warnings.filterwarnings("ignore")


def cargar_datos():
    """Arma la misma tabla que main.py, a partir de la muestra guardada."""
    with contextlib.redirect_stdout(io.StringIO()):  # oculta los mensajes de cada paso
        incidentes = ExtractorCDMX().extraer_incidentes_c5(usar_cache_local=True)
        alcaldias = [{"alcaldia": nombre_alcaldia(n), "poblacion": p, "superficie_km2": s}
                     for n, (p, s) in DEMOGRAFIA_RESPALDO.items()]
        df = ProcesadorVialidad().construir_dataset_analitico(
            pd.DataFrame([inc.to_dict() for inc in incidentes]),
            pd.DataFrame(alcaldias),
            exportar_csv=False,
        )
    return df


def separar(X, y, semilla):
    return train_test_split(X, y, test_size=0.25, random_state=semilla, stratify=y)


def main():
    df = cargar_datos()
    X, y = ModeladorVialidad(df).preparar_variables()
    print(f"Incidentes analizados: {len(df)}  |  gravedad alta: {y.mean() * 100:.1f}%\n")

    # 1. Diez semillas distintas para separar entrenamiento y prueba
    print("1) Random Forest con 10 semillas distintas")
    filas = []
    for semilla in range(10):
        X_tr, X_te, y_tr, y_te = separar(X, y, semilla)
        base = (y_te == y_tr.value_counts().idxmax()).mean()
        rf = RandomForestClassifier(n_estimators=100, max_depth=5, class_weight="balanced",
                                    random_state=semilla).fit(X_tr, y_tr)
        filas.append({"semilla": semilla, "linea_base": round(base, 3),
                      "exactitud_rf": round(accuracy_score(y_te, rf.predict(X_te)), 3)})
    tabla = pd.DataFrame(filas)
    print(tabla.to_string(index=False))
    print(f"Promedio: línea base {tabla.linea_base.mean():.3f}, Random Forest {tabla.exactitud_rf.mean():.3f}\n")

    # 2. Otros modelos con la misma partición
    print("2) Comparación con otros modelos (semilla 42)")
    X_tr, X_te, y_tr, y_te = separar(X, y, 42)
    escala = StandardScaler().fit(X_tr)  # la regresión logística sí necesita datos en la misma escala
    modelos = [
        ("Regresión logística", LogisticRegression(max_iter=2000, class_weight="balanced"),
         escala.transform(X_tr), escala.transform(X_te)),
        ("Árbol de decisión", DecisionTreeClassifier(max_depth=5, class_weight="balanced", random_state=42),
         X_tr, X_te),
        ("Random Forest", RandomForestClassifier(n_estimators=100, max_depth=5, class_weight="balanced",
                                                 random_state=42), X_tr, X_te),
    ]
    print(f"Línea base: {(y_te == y_tr.value_counts().idxmax()).mean():.3f}")
    for nombre, modelo, a, b in modelos:
        modelo.fit(a, y_tr)
        print(f"{nombre:22s} exactitud {accuracy_score(y_te, modelo.predict(b)):.3f}  "
              f"ROC-AUC {roc_auc_score(y_te, modelo.predict_proba(b)[:, 1]):.3f}")
    print()

    # 3. Profundidad de los árboles
    print("3) Profundidad máxima de los árboles")
    for profundidad in [3, 5, 10, None]:
        rf = RandomForestClassifier(n_estimators=100, max_depth=profundidad, class_weight="balanced",
                                    random_state=42).fit(X_tr, y_tr)
        print(f"max_depth={str(profundidad):5s} entrenamiento {accuracy_score(y_tr, rf.predict(X_tr)):.3f}  "
              f"prueba {accuracy_score(y_te, rf.predict(X_te)):.3f}")
    print()

    # 4. Número de zonas en KMeans
    print("4) KMeans: inercia (método del codo) y coeficiente de silueta")
    coords = df[["latitud", "longitud"]].values
    for k in range(2, 13):
        km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(coords)
        print(f"k={k:2d}  inercia {km.inertia_:6.2f}  silueta {silhouette_score(coords, km.labels_):.3f}")


if __name__ == "__main__":
    main()
