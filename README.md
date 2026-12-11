# Incidentes viales en la CDMX: dónde ocurren y qué tan graves son

Proyecto final de **Desarrollo de Aplicaciones para el Análisis de Datos** (IPN).
Autoras: Alonso Bassa Jessica Nayeli y Morales Cuecuecha Azul Marlene.

Aplicación en Python, organizada en clases, que analiza los incidentes viales reportados al C5 de la Ciudad de México:

1. **Extracción:** lee los datos abiertos del C5 (CSV) y obtiene por *web scraping* (requests + BeautifulSoup) la población y superficie de las 16 alcaldías.
2. **Validación:** convierte cada registro en un objeto `IncidenteVial`, descarta coordenadas fuera de la ciudad y clasifica la gravedad.
3. **Almacenamiento:** guarda los incidentes en **MongoDB** (opcional) y una muestra en **JSON**.
4. **Procesamiento:** limpia los datos y crea variables con **NumPy** y **pandas** (franja horaria, fin de semana, distancia al Zócalo, tasas por alcaldía).
5. **Modelado:** **KMeans** para encontrar zonas con concentración de incidentes y **Random Forest** para evaluar si la gravedad se puede anticipar.

## 1. Requisitos

- Python 3.10 o más reciente.
- Librerías de `requirements.txt`: pandas, numpy, requests, beautifulsoup4, pymongo, scikit-learn y matplotlib.
- Opcional: MongoDB en `localhost:27017` (o la variable de entorno `MONGO_URI` con la dirección de MongoDB Atlas). Sin MongoDB se usa la opción `--sin-mongo`.

## 2. Instalación

```bash
git clone https://github.com/Jessicalonso/incidentes-viales-cdmx.git
cd incidentes-viales-cdmx
pip install -r requirements.txt
```

En Windows, si `python` no funciona, usa `py` en todos los comandos (por ejemplo, `py -m pip install -r requirements.txt`).

## 3. Uso

El repositorio ya incluye una muestra de 5,000 incidentes en `data/incidentes_c5_cdmx.json`, así que el programa corre sin descargar nada.

| Comando | Qué hace |
|---|---|
| `python main.py --usar-cache --sin-mongo --modelar` | Flujo completo sin MongoDB (la forma más rápida de probarlo) |
| `python main.py --usar-cache --modelar` | Flujo completo guardando en MongoDB |
| `python test_offline.py` | Pruebas con datos inventados, sin internet ni MongoDB |
| `python validacion.py` | Pruebas de las decisiones del reporte: otras semillas, otros modelos, profundidad de los árboles y número de zonas |
| `python graficas_reporte.py` | Genera las gráficas del reporte en la carpeta `figuras/` (las de horas del día y error de muestreo necesitan los datos completos) |

Opciones de `main.py`:

- `--usar-cache`: usa la muestra guardada en JSON en lugar de leer los CSV completos.
- `--sin-mongo`: no usa MongoDB.
- `--modelar`: entrena Random Forest y KMeans.
- `--limite N`: tamaño de la muestra (5,000 por defecto).

**Con todos los datos:** descarga los CSV de incidentes viales desde <https://datos.cdmx.gob.mx/dataset/incidentes-viales-c5>, guárdalos en `data/` con nombres que empiecen por `incidentes_c5_` (por ejemplo `data/incidentes_c5_2019_2021.csv` y `data/incidentes_c5_2022_2024.csv`) y ejecuta sin `--usar-cache`:

```bash
python main.py --limite 400000 --sin-mongo --modelar
```

Con un límite mayor que el número de reportes confirmados (393,690) se usan todos. Esto reemplaza la muestra guardada en `data/incidentes_c5_cdmx.json`.

## 4. Cómo funciona

```
CSV del C5 ─> ExtractorCDMX ─> IncidenteVial ─> BaseDatosMongo ─> ProcesadorVialidad ─> ModeladorVialidad
Wikipedia  ─┘  (lee, filtra,    (valida y        (guarda y          (limpia, variables,    (KMeans y
               muestrea)         clasifica)        agrega)            tasas)                Random Forest)
```

`main.py` llama a cada clase en este orden. El diagrama de clases está en `diagrama_uml.png` y `diagrama_uml.pdf`.

### Documentación de las clases

| Archivo | Clase | Métodos principales |
|---|---|---|
| `incidente.py` | `IncidenteVial` | `from_raw_dict(fila)` (método de clase: crea el objeto desde una fila del CSV o regresa `None` si no es válida), `es_valido_cdmx()`, `gravedad()`, `codigo_letra()`, `to_dict()` |
| `extractor.py` | `ExtractorCDMX` | `extraer_incidentes_c5(usar_cache_local)`, `scrapear_demografia_alcaldias()` |
| `base_datos.py` | `BaseDatosMongo` | `guardar_incidentes()`, `guardar_alcaldias()`, `obtener_incidentes()`, `obtener_alcaldias()`, `top_alcaldias()` (agregación `$group`, `$sort`, `$limit`), `cerrar()` |
| `procesador.py` | `ProcesadorVialidad` | `construir_dataset_analitico()`, `distancia_haversine_km()`, `tabla_tasas_por_alcaldia()` |
| `modelado.py` | `ModeladorVialidad` | `preparar_variables()`, `entrenar_clasificador()`, `metodo_del_codo()`, `agrupar_zonas(k=6)` |

## 5. Archivos que genera (carpeta `data/`)

| Archivo | Contenido |
|---|---|
| `incidentes_c5_cdmx.json` | Muestra de incidentes (se usa con `--usar-cache`) |
| `dataset_vialidad_limpio.csv` | Tabla final ya limpia |
| `tasas_por_alcaldia.csv` | Incidentes por cada 100 mil habitantes y por km² |
| `metodo_del_codo.png` | Gráfica para elegir el número de zonas |
| `clusters_zonas_criticas.png` | Mapa de las zonas encontradas con KMeans |
| `resumen_clusters.csv` | Incidentes y porcentaje de gravedad alta por zona |

La justificación de las decisiones (tamaño de la muestra, semilla, parámetros de los modelos) y la discusión de los resultados están en el reporte del proyecto.
