# heart-disease-mlops

Proyecto integrador de Machine Learning: predicción de riesgo de falla cardíaca con un flujo
completo de MLOps ejecutable **en local** — desde el análisis exploratorio hasta el monitoreo del
modelo en producción.

```
Dataset → EDA/preprocesamiento → Pipeline + GridSearchCV → evaluación → model.joblib
        → FastAPI → Docker → Kubernetes → GitHub Actions → Evidently
```

**Dataset:** [Heart Failure Prediction](https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction)
(918 pacientes, 11 variables clínicas).
**Objetivo:** clasificación binaria `HeartDisease` — `1` = riesgo/enfermedad, `0` = sin enfermedad.

---

## Estructura

```text
heart-disease-mlops/
├── app/
│   ├── api.py                      # API REST (FastAPI)
│   └── model.joblib                # Pipeline entrenado (preproceso + modelo)
├── src/
│   ├── data.py                     # carga, esquema de variables, split
│   ├── pipelines.py                # ColumnTransformer, GridSearchCV, métricas
│   ├── leakage.py                  # flujos con y sin fuga de datos
│   └── train.py                    # entrena, rankea y exporta el mejor modelo
├── notebooks/
│   ├── 1_model_leakage_demo.ipynb  # Etapa 1: EDA + data leakage + comparación
│   └── 2_model_pipeline_cv.ipynb   # Etapa 2: Pipeline + CV + evaluación
├── monitoring/
│   └── drift_report.py             # Etapa 6: reporte de data drift (Evidently)
├── docker/
│   ├── Dockerfile
│   └── requirements.txt            # dependencias de producción
├── k8s/
│   ├── deployment.yaml
│   └── service.yaml
├── tests/
│   ├── test_api.py                 # 6 pruebas de la API
│   └── test_pipeline.py            # 5 pruebas del flujo de entrenamiento
├── .github/workflows/ci.yml        # Etapa 5: lint + entrenamiento + tests
├── data/heart.csv
├── reports/                        # ranking de modelos y reportes de drift
├── drift_report.html
├── requirements.txt                # entorno completo de desarrollo
└── setup.cfg                       # configuración de flake8
```

---

## Puesta en marcha

```bash
pip install -r requirements.txt
```

```bash
python -m src.train
```

```bash
python -m pytest tests -q
```

```bash
python -m monitoring.drift_report
```

Para los notebooks, abrirlos desde la raíz del proyecto:

```bash
jupyter lab notebooks/
```

---

## Etapa 1 — EDA, preprocesamiento y *data leakage*

Notebook: `notebooks/1_model_leakage_demo.ipynb`

### Hallazgos del EDA

* 918 pacientes, 55,3 % con enfermedad cardíaca: clases razonablemente balanceadas.
* **Valores perdidos disfrazados de cero:** `Cholesterol = 0` en 172 pacientes (18,7 %) y
  `RestingBP = 0` en 1 paciente. No son ceros reales; se convierten a `NaN` y se imputan por
  mediana **dentro** del `Pipeline`.
* `ST_Slope`, `ChestPainType = ASY` y `Oldpeak` son las variables más discriminantes.

### Preprocesamiento (todo dentro del `Pipeline`)

| Paso | Columnas | Motivo |
|---|---|---|
| `SimpleImputer(median)` | numéricas | colesteroles perdidos codificados como 0 |
| `MinMaxScaler` | numéricas | SVC y KNN dependen de la escala |
| `SimpleImputer(most_frequent)` + `OneHotEncoder(handle_unknown="ignore")` | categóricas | el modelo necesita números; `ignore` evita fallos ante categorías nuevas en producción |

### Demostración de fuga de datos

| Escenario | Qué se hace mal | AUC en prueba |
|---|---|---|
| `fuga_total` | `leaky_feature = y + ruido` + preprocesamiento sobre todo `X` | **1.000** |
| `fuga_preproceso` | escalado/imputación ajustados sobre todo `X` antes del *split* | 0.914 |
| `sin_fuga` | *split* primero, preprocesamiento dentro del `Pipeline` | 0.914 |

Lectura honesta de estos números:

1. La **fuga por variable** es devastadora y evidente: AUC = 1.000. El modelo no aprende medicina,
   aprende a leer la respuesta. Un resultado perfecto debería levantar sospecha, no entusiasmo.
2. La **fuga por escalado** casi no mueve el AUC *en este dataset*. Con 918 filas, un `MinMaxScaler`
   y una mediana estimados con un 20 % extra de datos cambian muy poco. Se reporta tal cual en vez
   de fingir una diferencia grande.
3. Pero la fuga por preprocesamiento **sí** puede ser catastrófica cuando la transformación resume
   mucha información. El notebook lo demuestra con **2 000 columnas de ruido puro**:

   | Selección de las 20 "mejores" variables | AUC (validación cruzada) |
   |---|---|
   | fuera del `Pipeline` (mirando todo el dataset) | **0.695** |
   | dentro del `Pipeline` | 0.493 ← la verdad |

   Un AUC de 0.70 construido enteramente sobre ruido. Ese es el argumento fuerte para meter *toda*
   transformación dentro del `Pipeline`.

### Comparación de modelos

Los cinco clasificadores usan `Pipeline` + `GridSearchCV(cv=StratifiedKFold(5), scoring="roc_auc")`.

| Puesto | Modelo | AUC (CV train) | AUC (test) | Accuracy | F1 | Mejores hiperparámetros |
|---|---|---|---|---|---|---|
| 1 | KNN | 0.9130 | **0.9330** | 0.8859 | 0.8976 | `n_neighbors=21, p=1, weights=distance` |
| 2 | LogisticRegression | 0.9227 | 0.9309 | **0.8967** | **0.9091** | `C=1, penalty=l2` |
| 3 | RandomForest | **0.9316** | 0.9299 | 0.8859 | 0.9005 | `n_estimators=400, min_samples_leaf=3` |
| 4 | GradientBoosting | 0.9270 | 0.9287 | 0.8859 | 0.8986 | `lr=0.05, max_depth=2, n_estimators=100` |
| 5 | SVC | 0.9194 | 0.9143 | 0.8315 | 0.8458 | `C=0.1, gamma=0.1, kernel=rbf` |

Los cinco modelos caben en un rango de 0.019 de AUC, del mismo orden que la desviación entre
*folds* (±0.02). **El ranking es ruido**: no hay evidencia para afirmar que un modelo sea mejor que
otro con 184 pacientes de prueba.

Por eso el modelo que se despliega se elige por `auc_cv_train` (**RandomForest**) y no por
`auc_test`: elegir por la prueba convierte al conjunto de prueba en parte del entrenamiento, que es
otra forma sutil de fuga — de selección de modelo.

---

## Etapa 2 — Modelado con validación segura

Notebook: `notebooks/2_model_pipeline_cv.ipynb` · Script: `src/train.py`

Flujo correcto:

```
datos → train/test split (80/20 estratificado) → Pipeline(imputación + escalado + one-hot + modelo)
      → GridSearchCV(cv=5, scoring="roc_auc") → evaluación una sola vez sobre el test
```

Modelo desplegado: **RandomForestClassifier** (`n_estimators=400`, `min_samples_leaf=3`).

| Métrica (conjunto de prueba, n = 184) | Valor |
|---|---|
| AUC | 0.930 |
| Accuracy | 0.886 |
| Precisión (clase 1) | 0.872 |
| Sensibilidad / *recall* (clase 1) | 0.931 |
| Especificidad (clase 0) | 0.829 |
| F1 | 0.900 |

Matriz de confusión:

|  | pred 0 | pred 1 |
|---|---|---|
| **real 0** | 68 | 14 |
| **real 1** | 7 | 95 |

En tamizaje clínico el error caro es el **falso negativo** (7 casos): enviar a casa a un paciente
enfermo. El notebook incluye un análisis de umbral para ajustar el compromiso
sensibilidad / falsos positivos según el criterio clínico.

El artefacto exportado es el **`Pipeline` completo**, no solo el clasificador: la API recibe datos
crudos del paciente y el propio artefacto imputa, escala y codifica exactamente igual que en
entrenamiento. Es la garantía contra el *training/serving skew*.

---

## Etapa 3 — Despliegue local: FastAPI + Docker

### API

```bash
uvicorn app.api:app --reload --port 8000
```

Documentación interactiva en <http://localhost:8000/docs>.

| Método | Ruta | Descripción |
|---|---|---|
| `GET` | `/` | modelo cargado y orden esperado de las variables |
| `GET` | `/health` | sonda de vida/preparación usada por Kubernetes |
| `POST` | `/predict` | predicción a partir de una **lista ordenada** de 11 características |
| `POST` | `/predict/patient` | predicción a partir de un objeto con **campos nombrados** |

Orden de las características en `/predict`:

```
["Age", "RestingBP", "Cholesterol", "FastingBS", "MaxHR", "Oldpeak",
 "Sex", "ChestPainType", "RestingECG", "ExerciseAngina", "ST_Slope"]
```

```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d "{\"features\": [40, 140, 289, 0, 172, 0.0, \"M\", \"ATA\", \"Normal\", \"N\", \"Up\"]}"
```

Respuesta:

```json
{"heart_disease_probability": 0.0059, "prediction": 0}
```

La predicción binaria se obtiene con `int(proba > 0.5)`.

### Docker

```bash
docker build -t heart-api:latest -f docker/Dockerfile .
```

```bash
docker run --rm -p 8000:8000 heart-api:latest
```

La imagen solo copia `docker/requirements.txt` y `app/` (incluido `model.joblib`); el
`.dockerignore` deja fuera notebooks, datos y reportes. `scikit-learn` está fijado a la misma
versión con la que se serializó el modelo para evitar incompatibilidades al deserializar.

---

## Etapa 4 — Orquestación: Kubernetes (Minikube)

Requisitos: Docker Desktop en ejecución y Minikube instalado (en Windows,
`winget install Kubernetes.minikube`). `kubectl` viene con Docker Desktop.

```bash
minikube start --driver=docker --cpus=2 --memory=3000mb
```

```bash
minikube image load heart-api:latest
```

```bash
kubectl apply -f k8s/deployment.yaml
```

```bash
kubectl apply -f k8s/service.yaml
```

```bash
kubectl get pods,svc
```

El `Deployment` levanta 2 réplicas con `readinessProbe` y `livenessProbe` sobre `/health` y límites
de CPU/memoria. `imagePullPolicy: IfNotPresent` es imprescindible para que el nodo use la imagen
cargada localmente en vez de intentar descargarla de un registro.

### Despliegue verificado

```
NAME                               READY   STATUS    IP           NODE
pod/heart-model-57c5f57df5-68tdh   1/1     Running   10.244.0.3   minikube
pod/heart-model-57c5f57df5-kk2cl   1/1     Running   10.244.0.4   minikube

NAME                    TYPE           CLUSTER-IP       EXTERNAL-IP   PORT(S)
service/heart-service   LoadBalancer   10.108.244.144   <pending>     80:32006/TCP

NAME                          READY   UP-TO-DATE   AVAILABLE   IMAGES
deployment/heart-model        2/2     2            2           heart-api:latest
```

Al borrar un pod a mano, el `Deployment` lo recrea solo y vuelve a 2/2 en unos segundos.

### Acceso al servicio

`EXTERNAL-IP` se queda en `<pending>`: en Minikube no hay un balanceador real detrás del tipo
`LoadBalancer`. Hay tres formas de llegar al servicio, en orden de comodidad:

```bash
kubectl port-forward svc/heart-service 8080:80
```

```bash
minikube tunnel
```

```bash
minikube service heart-service --url
```

Con el `port-forward` activo, la API responde en `http://localhost:8080`:

```bash
curl -X POST http://localhost:8080/predict -H "Content-Type: application/json" -d "{\"features\": [62, 140, 268, 0, 160, 3.6, \"F\", \"ASY\", \"LVH\", \"N\", \"Down\"]}"
```

```json
{"heart_disease_probability": 0.6828, "prediction": 1}
```

Idéntico a la predicción del contenedor suelto y a la del modelo local: el `Pipeline` viaja completo
dentro de la imagen, sin transformaciones replicadas a mano.

### Apagar el cluster

```bash
minikube stop
```

```bash
minikube delete
```

---

## Etapa 5 — Integración continua: GitHub Actions

Workflow: `.github/workflows/ci.yml` — se ejecuta en cada `push` y `pull request`, en dos trabajos.

**Trabajo 1 — `entrenamiento`:**

```
checkout → Python 3.10 → dependencias → flake8 → entrenar → pytest → drift (puerta de calidad) → subir artefactos
```

Entrena antes de los tests porque uno de ellos verifica que `model.joblib` sea un `Pipeline`
utilizable, y publica `app/model.joblib` y `reports/` como artefactos descargables de la ejecución.

**Trabajo 2 — `docker`:** construye la imagen, levanta el contenedor, espera a que `/health`
responda y comprueba que `/predict` devuelve `"prediction":1` para un paciente de riesgo conocido.
Así el CI no solo valida el código: valida que la imagen desplegable funciona.

Los mismos pasos, localmente:

```bash
python -m flake8 app/ src/ tests/ monitoring/
```

```bash
python -m src.train && python -m pytest tests -q
```

---

## Etapa 6 — Monitoreo: deriva de datos con Evidently

```bash
python -m monitoring.drift_report
```

```bash
python -m monitoring.drift_report --simular-deriva
```

Compara `X_train` (referencia: lo que el modelo vio al entrenarse) con `X_test` (datos actuales, que
hacen de tráfico de producción) usando `DataDriftPreset`.

**Resultado sin deriva** — 0 de 11 columnas con deriva, como debe ser: `train` y `test` salen del
mismo *split* aleatorio. Sirve como línea base del monitoreo.

**Resultado con `--simular-deriva`** — el script envejece la cohorte, sube el colesterol un 25 %,
baja la frecuencia cardíaca máxima y desplaza el tipo de dolor torácico. Evidently detecta 4 de 11
columnas (36,4 %) con deriva:

| Columna | Prueba | p-valor | Estado |
|---|---|---|---|
| Age | K-S | 0.0000 | **DERIVA** |
| Cholesterol | K-S | 0.0000 | **DERIVA** |
| MaxHR | K-S | 0.0000 | **DERIVA** |
| ChestPainType | chi-cuadrado | 0.0000 | **DERIVA** |
| RestingBP, FastingBS, Oldpeak, Sex, RestingECG, ExerciseAngina, ST_Slope | — | > 0.05 | estable |

Salidas: `reports/drift_report.html` (copiado también a `drift_report.html` en la raíz) y
`reports/drift_report_simulado.html`.

### El monitoreo como puerta de calidad

Un HTML que nadie abre no es monitoreo. Con `--fallar-si-deriva` el script devuelve **código de
salida 1** cuando la proporción de columnas derivadas supera `--umbral` (0.3 por defecto), de modo
que el CI falla y alguien se entera:

```bash
python -m monitoring.drift_report --fallar-si-deriva --umbral 0.3
```

| Escenario | Columnas con deriva | Código de salida |
|---|---|---|
| baseline (`train` vs `test`) | 0 / 11 (0 %) | `0` |
| `--simular-deriva` | 4 / 11 (36,4 %) | `1` |

En producción, deriva sostenida en las variables de entrada es la señal para reentrenar: el modelo
sigue funcionando, pero sobre una población que ya no se parece a la que aprendió.

---

## Decisiones de diseño y limitaciones

* **El preprocesamiento es parte del modelo.** Todo va dentro del `Pipeline`; nada se ajusta antes
  del *split*. Esto vale tanto para evitar fugas como para que la API no tenga que replicar
  transformaciones a mano.
* **La selección del modelo usa validación cruzada, no el conjunto de prueba.** El test se toca una
  sola vez.
* **Las diferencias entre los cinco modelos no son significativas** con este tamaño de muestra; el
  proyecto lo dice explícitamente en vez de proclamar un ganador.
* **Umbral fijo en 0.5.** Es una convención, no un óptimo clínico. El notebook 2 muestra la curva
  de compromiso para elegirlo con criterio médico.
* **Sin autenticación ni límites de tasa** en la API: es un despliegue local de estudio, no un
  servicio expuesto a internet.
* **Este modelo no es un dispositivo médico** y no sustituye un diagnóstico clínico.

---

## Arquitectura alternativa (referencia del material del curso)

*Data Lake + Forecasting + Dashboard (MLOps local con Docker)* — arquitectura local basada
íntegramente en herramientas open source:

| Herramienta | Rol |
|---|---|
| MinIO | Data Lake local compatible con S3 |
| Apache Spark | procesamiento distribuido y modelos de ML |
| Prophet | *forecasting* de series temporales |
| Streamlit | visualización interactiva |
| Airflow | orquestación de pipelines |
| Docker | contenedores para todas las herramientas |
| Jupyter | desarrollo y pruebas de cada paso |
