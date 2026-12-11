"""Genera las gráficas del reporte en la carpeta figuras/.

Uso:
    py graficas_reporte.py
    py graficas_reporte.py data/dataset_vialidad_limpio.csv   (opcional)

Sin argumentos usa la muestra guardada en data/incidentes_c5_cdmx.json.
Si se pasa la ruta del dataset completo (el que genera
`py main.py --limite 400000 --sin-mongo`), también hace las gráficas que
necesitan todos los reportes: horas del día y error de muestreo.
"""
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, silhouette_score
from sklearn.model_selection import train_test_split

from modelado import ModeladorVialidad
from validacion import cargar_datos

warnings.filterwarnings("ignore")
SALIDA = Path(__file__).resolve().parent / "figuras"
SALIDA.mkdir(exist_ok=True)

# Colores: gris para el contexto, azul y naranja para lo que se quiere resaltar
AZUL = "#257de0"
AZUL_FONDO = "#dbeafc"
NARANJA = "#f47230"
GRIS = "#bdbdbd"
GRIS_FONDO = "#f2f2f2"
TEXTO = "#191919"
TEXTO_2 = "#666666"
REJILLA = "#e7e7e7"
DESPLAZA = {"CUAUHTÉMOC": (-0.015, 0.03, "right"), "VENUSTIANO CARRANZA": (0.015, 0.03, "left"),
            "IZTAPALAPA": (0.0, 0.015, "center"), "COYOACÁN": (0.0, -0.045, "center"),
            "ÁLVARO OBREGÓN": (-0.01, 0.015, "center"), "GUSTAVO A. MADERO": (0.0, 0.015, "center")}
ZONAS = ["#6a4ce2", "#f2a600", "#00b894", "#f47230", "#257de0", "#ee7fac"]  # una por zona

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": "#c2c2c2",
    "axes.labelcolor": TEXTO_2, "xtick.color": TEXTO_2, "ytick.color": TEXTO_2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": REJILLA, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlecolor": TEXTO,
    "axes.titlelocation": "left", "savefig.dpi": 200, "savefig.bbox": "tight",
})


def guardar(fig, nombre):
    fig.savefig(SALIDA / nombre, facecolor="white")
    plt.close(fig)
    print("  figuras/" + nombre)


def titulo_alcaldia(nombre):
    return nombre.title().replace(" De ", " de ").replace(" A. ", " A. ")


# ---------------------------------------------------------------------------
def flujo():
    pasos = [("1. Extracción", "ExtractorCDMX", "CSV del C5 → muestra\nen JSON + web scraping"),
             ("2. Validación", "IncidenteVial", "objetos válidos con\ngravedad Alta o Baja"),
             ("3. Almacenamiento", "BaseDatosMongo", "documentos en MongoDB\ny consulta $group"),
             ("4. Procesamiento", "ProcesadorVialidad", "variables nuevas y\ntasas por alcaldía"),
             ("5. Modelado", "ModeladorVialidad", "Random Forest\ny KMeans")]
    fig, ax = plt.subplots(figsize=(9.4, 1.9))
    ax.set_xlim(0, 10.2); ax.set_ylim(0, 2); ax.axis("off")
    for i, (paso, clase, sale) in enumerate(pasos):
        x = 0.05 + i * 2.05
        ax.add_patch(plt.Rectangle((x, 0.95), 1.8, 0.9, facecolor=GRIS_FONDO, edgecolor="#8c8c8c", linewidth=1))
        ax.text(x + 0.9, 1.55, paso, ha="center", va="center", fontsize=7.8, fontweight="bold", color=TEXTO)
        ax.text(x + 0.9, 1.22, clase, ha="center", va="center", fontsize=6.6, color=AZUL, family="DejaVu Sans Mono")
        ax.text(x + 0.9, 0.5, sale, ha="center", va="center", fontsize=6.8, color=TEXTO_2)
        if i < 4:
            ax.annotate("", xy=(x + 2.04, 1.4), xytext=(x + 1.81, 1.4),
                        arrowprops=dict(arrowstyle="-|>", color="#8c8c8c", lw=1.1))
    guardar(fig, "flujo.png")


def alcaldias(df):
    pob = df.groupby("alcaldia")["poblacion"].first()
    t = df.groupby("alcaldia").size().rename("n").to_frame().join(pob)
    t["tasa"] = t["n"] / t["poblacion"] * 1e5
    t = t.sort_values("tasa")
    nombres = [titulo_alcaldia(a) for a in t.index]
    colores = [AZUL if a == "CUAUHTÉMOC" else NARANJA if a == "IZTAPALAPA" else GRIS for a in t.index]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.6, 4.6), sharey=True)
    for ax, col, tit, fmt in [(a1, "n", "Número de incidentes", "{:.0f}"),
                              (a2, "tasa", "Incidentes por cada 100 mil habitantes", "{:.1f}")]:
        ax.barh(nombres, t[col], color=colores, height=0.68)
        ax.set_title(tit)
        ax.grid(axis="y", visible=False)
        for y, v in enumerate(t[col]):
            ax.text(v + t[col].max() * 0.015, y, fmt.format(v), va="center", fontsize=7, color=TEXTO_2)
        ax.set_xlim(0, t[col].max() * 1.15)
    a1.tick_params(axis="y", length=0); a2.tick_params(axis="y", length=0)
    fig.tight_layout(w_pad=2)
    guardar(fig, "alcaldias.png")


def horas(completo):
    g = completo.groupby("hora_num").agg(n=("folio", "size"), graves=("gravedad_alta", "mean"))
    g["pct"] = g["n"] / g["n"].sum() * 100
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(8.6, 4.4), sharex=True)
    a1.bar(g.index, g["pct"], color=[AZUL if 14 <= h <= 21 else GRIS for h in g.index], width=0.75)
    a1.set_title("Porcentaje de los incidentes que ocurre en cada hora")
    a1.set_ylabel("% del total")
    a1.grid(axis="x", visible=False)
    a2.plot(g.index, g["graves"] * 100, color=NARANJA, lw=2, marker="o", ms=4)
    a2.axhline(completo["gravedad_alta"].mean() * 100, color=TEXTO_2, lw=1, ls="--")
    a2.text(23.4, completo["gravedad_alta"].mean() * 100 + 0.4, "promedio", fontsize=7, color=TEXTO_2, ha="right")
    a2.set_title("Porcentaje de incidentes de gravedad alta en cada hora")
    a2.set_ylabel("% graves")
    a2.set_xlabel("Hora del día")
    a2.set_xticks(range(0, 24, 2))
    fig.tight_layout(h_pad=1.5)
    guardar(fig, "horas.png")
    return g


def error_muestreo(completo, n=4986, repeticiones=1000):
    p = completo["gravedad_alta"].mean()
    tam = np.logspace(2, 4.6, 200)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.6, 3.4))
    a1.plot(tam, 1.96 * np.sqrt(p * (1 - p) / tam) * 100, color=AZUL, lw=2)
    for m in (500, 1000, 2000, n, 20000):
        e = 1.96 * np.sqrt(p * (1 - p) / m) * 100
        a1.plot(m, e, "o", color=NARANJA if m == n else AZUL, ms=7 if m == n else 5, mec="white", mew=1)
        a1.text(m * 1.08, e + 0.25, f"n={m:,}\n±{e:.1f}", fontsize=7, color=TEXTO if m == n else TEXTO_2)
    a1.set_xscale("log")
    a1.set_title("Margen de error según el tamaño de muestra")
    a1.set_xlabel("Tamaño de muestra (escala logarítmica)")
    a1.set_ylabel("Margen de error (puntos %)")
    a1.set_ylim(0, 10.5)

    rng = np.random.default_rng(42)
    valores = completo["gravedad_alta"].to_numpy()
    props = np.array([rng.choice(valores, n, replace=False).mean() * 100 for _ in range(repeticiones)])
    e = 1.96 * np.sqrt(p * (1 - p) / n) * 100
    dentro = np.mean(np.abs(props - p * 100) <= e) * 100
    a2.axvspan(p * 100 - e, p * 100 + e, color=AZUL_FONDO)
    a2.hist(props, bins=30, color=GRIS, edgecolor="white", linewidth=0.6)
    a2.axvline(p * 100, color=AZUL, lw=2)
    a2.set_ylim(0, a2.get_ylim()[1] * 1.35)
    a2.text(p * 100 + 0.08, a2.get_ylim()[1] * 0.97, f"valor real: {p*100:.1f}%\n(todos los datos)", fontsize=7, color=TEXTO, ha="left", va="top")
    a2.set_title(f"% de graves en {repeticiones:,} muestras de {n:,}")
    a2.set_xlabel("% de incidentes graves en la muestra")
    a2.set_ylabel("Número de muestras")
    a2.text(props.min(), a2.get_ylim()[1] * 0.97, f"{dentro:.1f}% de las muestras\ncae dentro de ±{e:.1f}\n(franja azul)",
            fontsize=7, color=TEXTO_2, va="top", bbox=dict(fc="white", ec="none", pad=1))
    a2.grid(axis="x", visible=False)
    fig.tight_layout(w_pad=2.5)
    guardar(fig, "error_muestreo.png")
    return p, e, dentro, props


def clasificacion(df):
    X, y = ModeladorVialidad(df).preparar_variables()
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
    rf = RandomForestClassifier(n_estimators=100, max_depth=5, class_weight="balanced",
                                random_state=42).fit(X_tr, y_tr)
    cm = confusion_matrix(y_te, rf.predict(X_te))

    fig, ax = plt.subplots(figsize=(5.4, 3.3))
    nombres = ["Baja", "Alta"]
    for i in range(2):
        for j in range(2):
            pct = cm[i, j] / cm[i].sum()
            acierto = i == j
            base = matplotlib.colors.to_rgb(AZUL if acierto else NARANJA)
            color = [1 - pct * (1 - c) for c in base]  # más intenso mientras mayor sea el porcentaje
            ax.add_patch(plt.Rectangle((j, 1 - i), 1, 1, facecolor=color, edgecolor="white", linewidth=3))
            ax.text(j + 0.5, 1 - i + 0.62, f"{cm[i, j]}", ha="center", va="center", fontsize=13,
                    fontweight="bold", color=TEXTO)
            ax.text(j + 0.5, 1 - i + 0.36, f"{pct*100:.0f}% de las {nombres[i].lower()}s\n"
                    + ("acierto" if acierto else "error"), ha="center", va="center", fontsize=7.5, color=TEXTO)
    ax.set_xlim(0, 2); ax.set_ylim(0, 2)
    ax.set_xticks([0.5, 1.5], ["Baja", "Alta"]); ax.set_yticks([1.5, 0.5], ["Baja", "Alta"])
    ax.set_xlabel("Gravedad que predijo el modelo"); ax.set_ylabel("Gravedad real")
    ax.xaxis.set_label_position("top"); ax.xaxis.tick_top()
    ax.tick_params(length=0); ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_aspect("equal")
    guardar(fig, "matriz_confusion.png")

    imp = pd.Series(rf.feature_importances_, index=X.columns).sort_values().tail(8)
    etiquetas = [c.replace("alcaldia_", "alcaldía: ").replace("franja_horaria_", "franja: ")
                 .replace("distancia_centro_km", "distancia al Zócalo").replace("hora_num", "hora")
                 .replace("es_fin_de_semana", "fin de semana") for c in imp.index]
    etiquetas = [e.split(": ")[0] + ": " + titulo_alcaldia(e.split(": ")[1]) if e.startswith("alcaldía") else e
                 for e in etiquetas]
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.barh(etiquetas, imp.values, color=[AZUL if v > 0.1 else GRIS for v in imp.values], height=0.65)
    for yv, v in enumerate(imp.values):
        ax.text(v + 0.006, yv, f"{v:.3f}", va="center", fontsize=7, color=TEXTO_2)
    ax.set_title("Importancia de las variables en Random Forest")
    ax.set_xlabel("Importancia (reducción de impureza de Gini)")
    ax.grid(axis="y", visible=False); ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, imp.max() * 1.15)
    guardar(fig, "importancia.png")

    base = (y_te == y_tr.value_counts().idxmax()).mean()
    prof = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, None]
    filas = []
    for d in prof:
        m = RandomForestClassifier(n_estimators=100, max_depth=d, class_weight="balanced",
                                   random_state=42).fit(X_tr, y_tr)
        filas.append((d, accuracy_score(y_tr, m.predict(X_tr)), accuracy_score(y_te, m.predict(X_te))))
    t = pd.DataFrame(filas, columns=["prof", "train", "test"])
    xs = list(range(len(prof)))
    fig, ax = plt.subplots(figsize=(6.4, 3.3))
    ax.plot(xs, t["train"], color=AZUL, lw=2, marker="o", ms=4)
    ax.plot(xs, t["test"], color=NARANJA, lw=2, marker="o", ms=4)
    ax.axhline(base, color=TEXTO_2, lw=1, ls="--")
    ax.text(7.75, t["train"].iloc[8], "entrenamiento", color=TEXTO, fontsize=8, ha="right", va="center")
    ax.text(8, t["test"].iloc[8] - 0.035, "prueba", color=TEXTO, fontsize=8, ha="center")
    ax.text(5.3, base + 0.012, f"línea base ({base:.3f})", color=TEXTO_2, fontsize=7.5)
    ax.axvline(prof.index(5), color=TEXTO_2, lw=0.8, ls=":")
    ax.text(prof.index(5) + 0.1, 0.97, "elegida", fontsize=7, color=TEXTO_2)
    ax.set_xticks(xs, [str(d) if d else "sin\nlímite" for d in prof])
    ax.set_xlabel("Profundidad máxima de los árboles (max_depth)")
    ax.set_ylabel("Exactitud")
    ax.set_title("Exactitud en entrenamiento y en prueba según la profundidad")
    guardar(fig, "profundidad.png")
    return cm, imp, t, base


def kmeans(df):
    coords = df[["latitud", "longitud"]]
    ks = list(range(2, 13))
    iner, sil = [], []
    for k in ks:
        km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(coords)
        iner.append(km.inertia_)
        sil.append(silhouette_score(coords, km.labels_))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.6, 3.0))
    for ax, v, tit, yl in [(a1, iner, "Método del codo", "Inercia"),
                           (a2, sil, "Coeficiente de silueta", "Silueta")]:
        ax.plot(ks, v, color=AZUL, lw=2, marker="o", ms=4)
        ax.plot(6, v[ks.index(6)], "o", color=NARANJA, ms=9)
        ax.set_title(tit); ax.set_xlabel("Número de zonas (k)"); ax.set_ylabel(yl)
        ax.set_xticks(ks)
    a1.annotate("k = 6", (6, iner[4]), (7.2, iner[4] + 5), fontsize=8, color=TEXTO,
                arrowprops=dict(arrowstyle="-", color=TEXTO_2, lw=0.8))
    a2.annotate("k = 6", (6, sil[4]), (7, sil[4] + 0.03), fontsize=8, color=TEXTO,
                arrowprops=dict(arrowstyle="-", color=TEXTO_2, lw=0.8))
    fig.tight_layout(w_pad=2.5)
    guardar(fig, "codo_silueta.png")

    km = KMeans(n_clusters=6, n_init=10, random_state=42).fit(coords)
    d = df.assign(zona=km.labels_)
    orden = d["zona"].value_counts().index.tolist()  # la zona más grande recibe el primer color
    fig, ax = plt.subplots(figsize=(6.2, 6.2))
    for i, z in enumerate(orden):
        s = d[d["zona"] == z]
        ax.scatter(s["longitud"], s["latitud"], s=4, color=ZONAS[i], alpha=0.75, linewidths=0)
    for i, z in enumerate(orden):
        s = d[d["zona"] == z]
        cx, cy = s["longitud"].mean(), s["latitud"].mean()
        ax.scatter(cx, cy, s=60, color=ZONAS[i], edgecolor="white", linewidth=1.5, zorder=3)
        dx, dy, ha = DESPLAZA.get(s["alcaldia"].mode()[0], (0, 0.012, "center"))
        ax.text(cx + dx, cy + dy, f"{titulo_alcaldia(s['alcaldia'].mode()[0])}\n{len(s):,} · {s['gravedad_alta'].mean()*100:.0f}% graves",
                ha=ha, va="bottom", fontsize=7, color=TEXTO, zorder=4,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
    ax.set_xticks(np.arange(-99.3, -98.9, 0.1))
    ax.set_xlabel("Longitud"); ax.set_ylabel("Latitud")
    ax.set_title("Zonas de incidentes encontradas con KMeans (k = 6)")
    ax.set_aspect("equal")
    guardar(fig, "mapa_zonas.png")
    return ks, iner, sil


def main():
    print("Generando gráficas...")
    df = cargar_datos()
    flujo()
    alcaldias(df)
    clasificacion(df)
    kmeans(df)
    if len(sys.argv) > 1:
        completo = pd.read_csv(sys.argv[1])
        horas(completo)
        error_muestreo(completo)
    print("Listo.")


if __name__ == "__main__":
    main()
