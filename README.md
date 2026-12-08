# Session-Based Recommender System for Online Retail

Proyecto final de IIC3633 Sistemas Recomendadores (2026-2), Pontificia Universidad Católica de Chile.

**Autores:** Isidora Carmona, Florencia Baeza y Matías Kasakoff.

## Objetivo

Predecir el siguiente producto en una sesión de comercio electrónico. Se compara una implementación de SASRec que incorpora el tipo de evento en el embedding y/o en la pérdida con Random, Most Popular, Item-KNN y GRU4Rec. Se evalúa también una extensión exploratoria de pesos dinámicos inspirada en DARLR.

## Archivos de la entrega

- `Proyecto_RecSys_Final.ipynb`: análisis, preprocesamiento, entrenamiento, evaluación, tests estadísticos y experimentos nuevos del feedback del póster. Contiene las salidas guardadas de la corrida original y la reevaluación de los checkpoints de la semilla 42.
- `paper/main.tex`, `paper/referencias.bib`, `paper/imgs/`: fuentes ACM del artículo y figuras.
- `paper/main.pdf`: artículo compilado.
- `resultados/sensibilidad_pesos.csv`: HR@20 y NDCG@20 de la grilla en validación, por tipo de evento.
- `resultados/ejemplo_recomendacion.csv`: prefijo, objetivo y top-20 de cada modelo para el ejemplo de prueba.
- `resultados/ejemplo_resumen.csv`: semilla, índice y posiciones del producto objetivo.

Los datos brutos y los checkpoints no están incluidos en este paquete por su tamaño. Se pueden descargar los datos y entrenar los modelos siguiendo las instrucciones. Si se dispone de los checkpoints originales del equipo, se pueden recuperar los experimentos de SASRec sin reentrenarlos.

## Entorno y datos

1. Abrir `Proyecto_RecSys_Final.ipynb` en Google Colab. Seleccionar una GPU (en la ejecución original se usó T4). El dataset y el preprocesamiento requieren suficiente RAM y disco; la descarga comprimida ocupa varios GB. No se fijaron las versiones exactas de las dependencias en la corrida original.
2. Crear un token de Kaggle y guardarlo en los secretos de Colab con el nombre `KAGGLE_API_TOKEN`. Autorizar el acceso al secreto desde el notebook. No incluir credenciales en el código ni en la entrega.
3. Conectar Google Drive. El notebook usa `/content/drive/MyDrive/recsys_experimentos` para checkpoints y `/content/drive/MyDrive/recsys_feedback_paper` para los resultados nuevos. Cambiar las rutas en la comprobación inicial y en las secciones 22 y 22.1.1 si se utiliza otra ubicación. La carpeta de resultados debe ser escribible.
4. El dataset es [eCommerce Behavior Data from Multi Category Store](https://www.kaggle.com/datasets/mkechinov/ecommerce-behavior-data-from-multi-category-store), de octubre y noviembre de 2019. La sección 0 descarga los datos e instala Kaggle y DuckDB. También se utilizan NumPy, pandas, Matplotlib, SciPy, PyTorch y el motor Parquet disponible en Colab (por ejemplo, PyArrow). No ejecutar la celda de descarga si se quieren preservar los Parquet de la sesión activa: esa celda elimina `ecommerce_data`.

## Reproducción completa (sin checkpoints previos)

1. Ejecutar la celda de conexión a Drive. **Omitir la celda inicial que exige los cinco checkpoints**, ya que no existen todavía. La sección 22 crea la carpeta de experimentos; puede apuntar a una carpeta nueva para evitar reutilizar resultados anteriores.
2. Ejecutar las secciones 0 a 10: importación, limpieza, análisis descriptivo, filtrado y separación temporal. Ejecutar las celdas de configuración debajo de "Modelos de referencia y métricas de evaluación" y los puntos 12 a 18: métricas, Random, Most Popular, ajuste de ventana, submuestra, Item-KNN y sus resultados.
3. Ejecutar las secciones 19, 19.1, 20, 20.1, 21 y 21.1 para construir secuencias, definir la evaluación por lotes, entrenar GRU4Rec y comparar los muestreos negativos. La configuración de SASRec reportada utiliza popularidad; GRU4Rec utiliza muestreo uniforme. La celda posterior a 21.1 fija popularidad para reproducir la configuración reportada.
4. Ejecutar la sección 22 y la celda original 22.1 (grilla de pesos); esta crea los cuatro checkpoints con embedding de eventos de la semilla 42. La grilla selecciona los pesos de carro y compra según NDCG@20 global en validación. En la ejecución reportada se elige (4,8).
5. Ejecutar la sección 22.2 **antes** de las nuevas secciones 22.1.1 y 22.1.2 si se parte sin checkpoints: 22.2 crea, entre otros, `tipo0_w1-1_s42.pt`, requerido por el ejemplo. Ejecutar 23, 24 y 25 para los resultados generales, largo del prefijo, significancia y extensión DARLR.
6. Volver a las dos celdas inmediatamente después del punto 22 que definen `RESULTADOS_DIR` y `cargar_checkpoint()`. Ejecutar 22.1.1 y 22.1.2, y luego la última celda para listar los archivos generados.

Las semillas de SASRec y sus variantes son 42, 43 y 44. La sensibilidad de pesos y el ejemplo se evalúan con la semilla 42. La validación y la prueba usan muestras fijas de 50.000 sesiones; quedan 160.500 y 160.874 casos procesados, respectivamente. La submuestra de entrenamiento se selecciona por hash y contiene un millón de sesiones de entre 2 y 50 eventos. El catálogo neuronal contiene 136.705 productos, más una posición de padding. La falta de determinismo estricto de GPU y posibles cambios de versiones pueden producir pequeñas variaciones en las métricas; comparar los resultados con las salidas almacenadas y no mezclar corridas inconsistentes.

## Reevaluar solo el feedback con checkpoints existentes

1. Ejecutar conexión a Drive y comprobación inicial de los cinco archivos `.pt` (`tipo0_w1-1_s42.pt`, `tipo1_w1-1_s42.pt`, `tipo1_w2-4_s42.pt`, `tipo1_w4-8_s42.pt`, `tipo1_w8-16_s42.pt`). Cargar exclusivamente checkpoints de confianza del equipo.
2. Ejecutar 0, 2, 9, 10, las dos celdas de configuración y carga de sesiones antes de 12, 12, primera celda de 14.1, 19, 19.1, 20 (definiciones) y 21 (definiciones). Omitir los entrenamientos y ajustes de los otros baselines. Ejecutar `muestreo_elegido = "popularidad"` y el punto 22.
3. Ejecutar las celdas `RESULTADOS_DIR` y `cargar_checkpoint()`. Ejecutar 22.1.1 y 22.1.2. La primera verifica los tamaños de datos y la segunda carga únicamente modelos previamente entrenados (no entrena). La reevaluación compara las métricas globales con las almacenadas en los checkpoints y guarda `control_checkpoints.csv`. En la corrida adjunta los cuatro conjuntos de métricas coincidieron. El tamaño del catálogo por sí solo no garantiza que el mapeo de productos sea idéntico; conservar `items_modelo.npy` y los archivos de muestra de sesiones para comparaciones futuras.

## Correspondencia entre el artículo y el código

| Contenido del artículo | Sección del notebook |
|---|---|
| Tabla 1, dataset | 2 a 10 |
| Tabla 2, resultados generales | 16, 22.2 y 23 |
| Tabla 3, grilla de pesos | 22.1 |
| Figura 1, sensibilidad por evento | 22.1.1 |
| Tabla 4, ablación y significancia | 22.2 y 24; extensión en 25 |
| Tabla 5, ejemplo de recomendación | 22.1.2 |
| Figura 2, largo de prefijo | 23 |
| Extensión dinámica | 25 |

Los CSV de las corridas originales se generan en `ecommerce_data/eval/`; entre ellos `resultados_finales.csv`, `ablacion_test_por_semilla.csv`, `grilla_pesos_validacion.csv`, `significancia_ablacion.csv`, `resultados_por_largo_final.csv`, `darl_validacion.csv`, `darl_test_por_semilla.csv` y `darl_significancia.csv`. Las figuras originales se generan en `imgs/`. El punto 22.1.1 guarda la nueva figura en PDF y PNG, las métricas por evento, el control de checkpoints y los ranks. El punto 22.1.2 guarda los dos CSV del ejemplo. Los nuevos archivos se guardan en `recsys_feedback_paper` en Drive. El ejemplo es seleccionado deliberadamente como un caso favorable de test y no representa una estimación agregada del desempeño.

## Compilar el paper

Subir `main.tex`, `referencias.bib` y la carpeta `imgs` a Overleaf, elegir `main.tex` como archivo principal y pdfLaTeX como compilador. En local, si se dispone de TeX Live con `acmart` y `ACM-Reference-Format.bst`, ejecutar `pdflatex main`, `bibtex main`, `pdflatex main` y `pdflatex main` desde `paper/`. El paper no requiere descargar el dataset para compilar.
