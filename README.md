# Digital Signature Verifier

Prototipo de verificación de firmas manuscritas basado en **redes siamesas** (SiameseResNet18), desarrollado como Proyecto Final de Carrera. Dadas dos imágenes de firma, el sistema calcula su similitud a partir de los embeddings del modelo y emite un veredicto: **genuina**, **dudosa** (requiere revisión pericial) o **falsificada**.

## Características

- Modelo siamés con backbone ResNet18 preentrenado, embeddings de 128 dimensiones L2-normalizados y pérdida contrastiva.
- Veredicto de tres vías con **zona de duda**: los bordes se calculan a partir de las similitudes out-of-fold de la validación cruzada (`Backend/app/services/decision.py`). La tolerancia de la zona es configurable (por defecto 0.10).
- Normalización previa de las imágenes (escala de grises, binarización de Otsu, recorte al trazo, ajuste a 300x200), de modo que fotos tomadas con el celular lleguen al modelo en el mismo formato que el dataset de entrenamiento (`Backend/app/services/preprocessing.py`).
- API REST con registro e inicio de sesión mediante JWT.
- Interfaz web en Streamlit: carga de las dos firmas, umbral ajustable, gráficos de referencia, superposición alineada de ambas firmas (giro, escala y posición) e historial de verificaciones de la sesión.

## Arquitectura

```mermaid
flowchart LR
    U[Usuario] --> F[Frontend<br/>Streamlit]
    F -- HTTP / JWT --> B[Backend<br/>FastAPI]
    B --> M[(MongoDB<br/>usuarios)]
    B --> W[Modelo SiameseResNet18<br/>Backend/app/weights]
    B --> R[Puntajes de referencia<br/>Backend/app/reference]
```

| Componente | Carpeta | Responsabilidad |
|------------|---------|-----------------|
| Model | `Model/` | Dataset, generación de pares, folds, pérdida, entrenamiento y script de puntajes de referencia |
| Backend | `Backend/` | API FastAPI: autenticación, preprocesamiento, inferencia y veredicto |
| Frontend | `Frontend/` | Interfaz Streamlit que consume la API |

Endpoints principales de la API: `POST /auth/register`, `POST /auth/login`, `POST /verification/` y `GET /verification/reference-scores` (los dos últimos requieren autenticación).

## Resultados del modelo adoptado

El prototipo usa el **Experimento 8**: similitud cruda, umbral 0.668 y zona de duda. Evaluación con validación cruzada de 5 folds sobre 25 personas (2400 pares de test, cada par puntuado por el modelo del fold que no vio a esas personas):

| Métrica | Valor |
|---------|-------|
| AUC global | 0.8470 |
| EER global | 0.2282 |
| AUC solo falsificaciones hábiles | 0.7994 |
| EER solo falsificaciones hábiles | 0.2676 |
| Umbral EER medio (similitud) | 0.667 ± 0.025 |

Los objetivos de la tesis eran AUC > 0.80 y EER < 0.20. El detalle de cada experimento, las decisiones tomadas y las limitaciones (incluido el Exp 9, no adoptado) están en [EXPERIMENTS.md](EXPERIMENTS.md).

## Estructura del repositorio

```
.
├── Backend/
│   ├── app/            # main.py, routes/, services/, schemas/, models/, core/, db/, config/
│   │   ├── weights/    # pesos de producción (siamese_resnet_final.pth)
│   │   └── reference/  # reference_scores.json (similitudes out-of-fold)
│   ├── tests/
│   └── requirements.txt
├── Frontend/
│   ├── home.py         # login y registro
│   ├── pages/          # verification.py
│   ├── components/     # cliente de la API, gráficos, superposición, historial, etc.
│   ├── tests/
│   └── requirements.txt
├── Model/
│   ├── src/            # dataset, folds, generar_pares, loss, model, train, transforms
│   ├── build_reference_scores.py
│   └── tests/
├── docs/               # documentación del trabajo realizado
├── main.py             # entrenamiento con validación cruzada de 5 folds
├── train_final.py      # entrenamiento del modelo final con las 25 personas
├── compare_experiments.py
├── EXPERIMENTS.md
└── requirements.txt    # dependencias para entrenar y evaluar el modelo
```

## Requisitos e instalación

- Python 3.12 (versión con la que se desarrolló y se ejecutaron los tests).
- MongoDB accesible para el backend (almacena los usuarios).

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    |    Linux/macOS: source .venv/bin/activate

pip install -r Backend/requirements.txt    # para ejecutar la API
pip install -r Frontend/requirements.txt   # para ejecutar la interfaz
pip install -r requirements.txt            # solo para entrenar o evaluar el modelo
```

### Variables de entorno (Backend)

El backend lee su configuración de un archivo `.env` (cargado con `python-dotenv`). Nunca lo subas al repositorio.

| Variable | Descripción |
|----------|-------------|
| `PROJECT_NAME` | Nombre del proyecto |
| `MONGO_URL` | URL de conexión a MongoDB |
| `DB_NAME` | Nombre de la base de datos |
| `JWT_SECRET` | Clave de firma de los tokens |
| `JWT_ALGORITHM` | Algoritmo de firma JWT |
| `JWT_EXPIRATION_MINUTES` | Vigencia del token en minutos |

## Ejecución

Primero el backend y luego el frontend, en terminales distintas.

**Backend** (desde `Backend/`, escucha en el puerto 8000 por defecto; documentación interactiva en `/docs`):

```bash
cd Backend
uvicorn app.main:app --reload
```

**Frontend** (desde `Frontend/`, porque el tema se lee de `Frontend/.streamlit/config.toml`):

```bash
cd Frontend
streamlit run home.py
```

El frontend se conecta al backend en `http://localhost:8000` (constante `API_URL` en `Frontend/components/api_client.py`).

### Entrenamiento

Los scripts se ejecutan desde la raíz del repositorio. Por defecto, `--firmas-base` apunta a `Model/firmas_normalizadas`; puedes indicar otra carpeta con el propio argumento o con la variable de entorno `FIRMAS_BASE` (ver [Datos](#datos)).

```bash
# Validación cruzada de 5 folds (sin flags reproduce el Exp 8); guarda los modelos por fold en Model/models
python main.py --firmas-base <ruta_firmas_normalizadas>

# Modelo final de producción con todas las personas (7 epochs fijos); salida por defecto: Model/models/siamese_resnet_final.pth
python train_final.py --firmas-base <ruta_firmas_normalizadas>

# Puntajes de referencia out-of-fold para el backend y el frontend
python Model/build_reference_scores.py --firmas-base <ruta_firmas_normalizadas>

# Comparar dos conjuntos de modelos por fold sobre pares de test idénticos
python compare_experiments.py --firmas-base <ruta_firmas_normalizadas> --models-a <carpeta_a> --models-b <carpeta_b>
```

Los flags `--all-skilled` y `--pad-square` corresponden al Exp 9 (ver [EXPERIMENTS.md](EXPERIMENTS.md)); con ellos `main.py` exige indicar `--models-dir` para no sobrescribir los modelos del Exp 8.

## Tests

Los tests usan `unittest`. Cada componente se ejecuta desde su propia carpeta:

```bash
# Backend
cd Backend && python -m unittest discover -s tests -t .

# Frontend
cd Frontend && python -m unittest discover -s tests -t .

# Model (desde la raíz del repositorio)
python -m unittest discover -s Model/tests -t .
```

## Datos

Las imágenes de firmas y `data.zip` **no se incluyen en el repositorio** (están en `.gitignore`), porque corresponden a datos personales. Para entrenar o regenerar los puntajes de referencia debes proveer tu propio conjunto con esta estructura:

```
<ruta_firmas_normalizadas>/
├── persona01/
│   ├── genuina_01.png ...   # firmas genuinas (nombre que empieza con "genuina")
│   └── falsa_01.png ...     # falsificaciones (nombre que empieza con "falsa")
├── persona02/
└── ...                      # carpetas personaN, N entero
```

- Los pares se arman a partir del prefijo del nombre de archivo (`genuina` / `falsa`), según `Model/src/generar_pares.py`.
- Las imágenes deben estar normalizadas con el mismo pipeline que usa `Backend/app/services/preprocessing.py` (escala de grises, binarización, recorte y ajuste a 300x200).
- El orden de las carpetas y la asignación a folds se resuelven en `Model/src/folds.py`, de modo que los folds no dependen de si las carpetas se llaman `persona1` o `persona01`.
- El dataset original constaba de 25 personas, con 10 firmas genuinas y 5 falsificaciones por persona.

## Pesos del modelo

Los pesos de producción del Exp 8 están versionados en `Backend/app/weights/siamese_resnet_final.pth`; el backend los carga al iniciar (`Backend/app/model_loader.py`). Si el archivo no existe, la API arranca pero la verificación falla con un mensaje de modelo no cargado. Para reemplazarlos, entrena con `train_final.py` y copia el `.pth` resultante a esa ruta. Los modelos por fold (`Model/models/`) no se versionan.

## Documentación

- [EXPERIMENTS.md](EXPERIMENTS.md): bitácora de experimentos, resultados por fold y decisiones.
- [docs/01_trabajo_realizado.md](docs/01_trabajo_realizado.md): trabajo realizado y justificación técnica.
- [docs/02_relacion_con_anexos.md](docs/02_relacion_con_anexos.md): relación del trabajo con los anexos del plan.
- [docs/03_redaccion_informe.md](docs/03_redaccion_informe.md): textos propuestos para el informe de tesis.

## Licencia

Distribuido bajo la licencia GNU GPL v3.0. Consulta el archivo [LICENSE](LICENSE).

## Autoría

Proyecto Final de Carrera.
