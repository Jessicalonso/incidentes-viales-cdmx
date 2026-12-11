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
| `python validacion.py` | Pruebas que justifican las decisiones (semillas, otros modelos, profundidad, número de zonas) |
| `python graficas_reporte.py` | Genera en la carpeta `figuras/` las gráficas del reporte. Si se le pasa la ruta del dataset completo (`data/dataset_vialidad_limpio.csv` después de correr con `--limite 400000`), también genera las de horas del día y error de muestreo. |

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

## 6. Decisiones y su justificación

| Decisión | Por qué | Evidencia |
|---|---|---|
| Muestra de 5,000 reportes | Los CSV completos pesan 226 MB y GitHub no acepta archivos de más de 100 MB; la muestra (2.7 MB) permite probar el proyecto sin descargar nada. El margen de error del porcentaje de incidentes graves es de ±1.4 puntos (95% de confianza). | Con los 393,120 reportes analizables, las conclusiones son las mismas: 54.9% de graves, Cuauhtémoc con la mayor tasa y Random Forest sin superar la línea base (0.536 frente a 0.549). |
| Semilla 42 | El valor es arbitrario a propósito: lo importante es que sea fijo, para que cualquiera obtenga la misma muestra y los mismos resultados. | Con 10 muestras distintas, los resultados no cambian (ver `validacion.py` y el reporte). |
| Filtrar códigos A e I antes de muestrear | Se descartan duplicados (D), falsos (F) y negativos (N). Al revés, más de la mitad de una muestra salía duplicada o falsa. | 393,690 de 1,094,897 reportes son confirmados. |
| Gravedad por palabras clave | El C5 no publica una columna de gravedad. | Ver `clasificar_gravedad()` en `incidente.py`. |
| No usar el tipo de incidente en el modelo | La gravedad se calcula a partir de ese texto; usarlo sería darle la respuesta al modelo. | — |
| Random Forest con `max_depth=5` | Sin límite, los árboles memorizan los datos de entrenamiento. | Sin límite: 99.4% en entrenamiento y 49.4% en prueba. Con profundidad 5: 60.0% y 52.8%. |
| Comparar contra una línea base | Es la forma de saber si el modelo aprende algo o solo adivina la clase más común. | Regresión logística, árbol de decisión y Random Forest quedan alrededor de la línea base: faltan variables, no es el algoritmo. |
| KMeans con k = 6 | El método del codo muestra que la inercia deja de bajar rápido entre 5 y 6. El coeficiente de silueta es casi igual entre k = 5 y k = 12 (0.34 a 0.35), así que no distingue entre ellos; k = 3 tiene la silueta más alta (0.40), pero divide la ciudad en solo tres partes. | `validacion.py`, sección 4. |
| Respaldo del INEGI en el scraping | Si Wikipedia cambia o no hay internet, el programa sigue funcionando. | El mensaje indica la fuente usada (`wikipedia` o `respaldo`). |

## 7. Limitaciones

- La gravedad es una estimación por palabras clave, no una medición directa.
- Las tasas por alcaldía usan la población residente; en alcaldías centrales la población que llega a trabajar no se cuenta.
- Las coordenadas se validan con un rectángulo que contiene a la CDMX, no con su contorno exacto.
