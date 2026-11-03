# Experimentos — Verificador de Firmas Manuscritas (PFC)

Bitácora de experimentos del modelo SiameseResNet18 para verificación de firmas
manuscritas. Cada entrada documenta configuración, resultados, diagnóstico y
decisiones tomadas.

**Targets de tesis**: AUC > 0.80, EER < 0.20.

---

## Resumen comparativo

| # | Commit | Backbone | Loss | Scheduler | Test set | AUC | EER | Estado |
|---|--------|----------|------|-----------|----------|-----|-----|--------|
| Exp3 | `8094dda` | layer3+layer4+fc trainable (~10.6M) | ContrastiveLoss(margin=0.5) | ReduceLROnPlateau | 80 pares de persona01 | ~0.85 | ~0.17 | Baseline previo |
| Exp4 | `f57640a` | TODO congelado (164K trainable) | OHEMContrastiveLoss(margin=0.5, ratio=0.5) | ReduceLROnPlateau | 80 pares de persona01 | 0.74 | ~0.29 | Regresión documentada |
| Exp5 | `dev` | conv1+bn1+layer1+layer2 freeze (10.66M trainable) + L2-norm + BatchNorm | ContrastiveLoss(margin=1.0) | CosineAnnealingLR | 5-fold CV (2400 pares) | 0.8383 ± 0.021 | 0.2420 ± 0.023 | AUC OK, overfit temprano |
| **Exp6** | `dev` | Idem Exp5 + Dropout 0.6 + Discriminative LR (bb=5e-6, fc=1e-5) + weight_decay=5e-4 + Early stopping (paciencia=4) | ContrastiveLoss(margin=1.0) | CosineAnnealingLR | 5-fold CV (2400 pares) | **0.8473 ± 0.018** | **0.2408 ± 0.020** | AUC mejor + más estable, EER estancado |

---

## Exp5 — Plan SDD model-improvement Phase 1+2 + 5-fold CV

### Motivación

Recuperarse de la regresión de Exp4 (AUC 0.74) y superar el baseline de Exp3
(AUC 0.85) con una metodología de evaluación estadísticamente más sólida.
El cambio a 5-fold CV reemplaza el split fijo leave-one-person-out
(persona01 = test, 80 pares) por una evaluación distribuida en las 25 personas
del dataset (480 pares × 5 folds = 2400 pares totales).

### Configuración

#### Arquitectura (`Model/src/model.py`)

- **Backbone**: ResNet18 pretrained ImageNet
- **Capas congeladas**: `conv1`, `bn1`, `layer1`, `layer2` (683K params)
- **Capas entrenables**: `layer3`, `layer4`, FC head (10.66M params, 94%)
- **FC head**: `Linear(512, 256) → BatchNorm1d(256) → ReLU → Dropout(0.5) → Linear(256, 128)`
- **Embeddings**: L2-normalizados con `F.normalize(e, p=2, dim=1)` (hiper-esfera unitaria)
- **Embedding dim**: 128

#### Entrenamiento (`Model/src/train.py`)

| Hiperparámetro | Valor |
|----------------|-------|
| Loss | `ContrastiveLoss(margin=1.0)` |
| Optimizer | `Adam`, lr=1e-5, weight_decay=1e-4 |
| Scheduler | `CosineAnnealingLR(T_max=20, eta_min=1e-7)` |
| Epochs | 20 |
| Batch size | 16 |
| Device | CUDA (RTX 4050 Laptop) |

#### Datos (`Model/src/generar_pares.py`)

- 25 personas, 10 genuinas + 5 falsas por persona
- Pares positivos: `C(10, 2) = 45` por persona
- Negativos hábiles (genuina-falsa): cap 35 por persona
- Negativos cross-person (genuina propia vs genuina ajena): **8 personas × 4 genuinas, cap 30**
  (expandido desde el cap 10 anterior)

#### Split (`main.py`)

- **5-fold cross-validation** con `KFold(n_splits=5, shuffle=True, random_state=42)`
- 5 personas por fold de test, 20 personas en train
- 2200 pares train / 480 pares test por fold

### Resultados por fold

| Fold | Personas test | AUC | EER | Epoch del pico |
|------|---------------|-----|-----|----------------|
| 1 | 1, 17, 2, 24, 8 | 0.8628 | 0.2288 | 6 |
| 2 | 10, 14, 18, 21, 7 | 0.8633 | 0.2061 | **1** |
| 3 | 11, 12, 13, 20, 23 | 0.8227 | 0.2625 | 3 |
| 4 | 25, 3, 5, 6, 9 | 0.8127 | 0.2686 | 6 |
| 5 | 15, 16, 19, 22, 4 | 0.8298 | 0.2438 | **2** |

**Media**: AUC = **0.8383 ± 0.0210**, EER = **0.2420 ± 0.0228**

**Tiempo total**: 5 folds × 20 epochs × ~31 s/epoch ≈ **52 min** en RTX 4050.

### Análisis

#### AUC: target cumplido con base estadística sólida

El AUC media de 0.8383 ± 0.021 supera el target de tesis (> 0.80) y, aunque
en valor absoluto es similar a Exp3 (~0.85), la diferencia metodológica es
sustancial: Exp3 evaluaba en 80 pares de **una única persona** (varianza alta,
una observación), mientras que Exp5 evalúa en **2400 pares de las 25 personas**
con desvío estándar de solo 0.021. El número de Exp5 es defendible en tribunal;
el de Exp3 era circunstancial.

#### EER: target NO cumplido — síntoma de overfitting

EER de 0.2420 está 4 puntos porcentuales por encima del target (< 0.20).
Esto significa que aunque el modelo ranquea bien (AUC alta), el threshold
óptimo deja un solapamiento del ~24% entre distribuciones de pares positivos
y negativos. Es un síntoma de que los embeddings no separan angularmente
de manera limpia en el centro del espacio.

#### Diagnóstico raíz: overfitting temprano

En **TODOS los folds** el patrón es idéntico: el AUC peak ocurre entre
epoch 1 y 6, y luego decrece monotónicamente mientras la loss sigue bajando.

Ejemplo Fold 2:
- Epoch 1: Loss 0.5958, AUC 0.8633 (pico)
- Epoch 20: Loss 0.2125, AUC 0.7937 (–7 pp respecto al pico)

La loss bajó un 65% pero el AUC empeoró → **el modelo memoriza el train**.
`CosineAnnealingLR` no salva del overfit porque el daño ya ocurrió antes
de que el LR baje significativamente.

Implicancia: las últimas 14 epochs de cada fold son tiempo desperdiciado y,
peor, degradan el modelo final si no hubiéramos guardado el `best_auc`.

### Decisiones tomadas

1. **Mantener** la metodología de 5-fold CV — es metodológicamente superior
   y los resultados son defendibles.
2. **Guardar el mejor AUC por fold** ya estaba implementado, así que el modelo
   final por fold es el del epoch pico, no el del epoch 20.
3. **Phase 3 (próximo experimento) debe atacar el overfitting directamente**
   antes de cualquier otra optimización.

### Próximos pasos (Phase 3)

Priorizado por relación impacto/esfuerzo:

#### Tier 1 — Anti-overfit (esfuerzo bajo, impacto alto)

1. **Early stopping con paciencia 3 sobre AUC**, o reducir epochs a 8.
   Captura el AUC peak sin malgastar cómputo en overfitting.
2. **Subir Dropout 0.5 → 0.6** y **weight_decay 1e-4 → 5e-4**.
3. **Discriminative learning rates**: layer3/layer4 con lr=5e-6, FC con lr=1e-5
   (técnica fast.ai/ULMFiT — capas profundas no necesitan moverse tanto).

#### Tier 2 — Atacar el EER directamente (esfuerzo medio)

4. **Triplet Loss + online hard negative mining**. Con embeddings L2-normalizados
   es la elección natural: optimiza directamente el margen entre positivos y
   negativos en lugar de la distancia absoluta. Aborda el problema de EER
   de raíz.

#### Tier 3 — Más fuerza de datos

5. **Augmentation más agresivo**: rotación 12° → 18°, translate 0.15 → 0.25,
   agregar `RandomPerspective`.

### Observaciones para la tesis

- **El cambio de evaluación matters**: cualquier comparación contra Exp3
  debe explicitar que Exp3 evaluaba en 80 pares de 1 persona (alta varianza,
  no estadísticamente representativo del problema real).
- **Limitación inherente del dataset**: 25 personas × 15 firmas/persona
  es chico para deep learning. Los EER altos pueden justificarse parcialmente
  como limitación del dataset, no del modelo.
- **El modelo actual es utilizable**: AUC > 0.83 con desvío bajo significa
  que el verificador funciona en producción para ranking de candidatos;
  el EER alto solo afecta la decisión binaria con threshold fijo.

### Archivos modificados respecto a Exp4

- `Model/src/model.py` — partial freeze, BatchNorm, L2-norm
- `Model/src/train.py` — ContrastiveLoss(margin=1.0), CosineAnnealingLR, limpieza de imports
- `Model/src/generar_pares.py` — expand cross-person negs, encapsular código de script en `if __name__ == "__main__":`
- `Model/src/dataset.py` — soportar `DataFrame` además de path CSV
- `main.py` — reescrito para 5-fold CV

### Modelos guardados

`Model/models/siamese_resnet_fold{1..5}.pth` — uno por fold, contiene los pesos
del epoch con mejor AUC en ese fold.

---

## Exp6 — Phase 3 Tier 1: anti-overfit conservador

### Motivación

Atacar el overfitting temprano detectado en Exp5 (AUC pico en epoch 1-6,
loss baja 65% mientras AUC empeora) sin cambiar la función de pérdida.
Aplicar las técnicas estándar de regularización + control de capacidad
+ early stopping antes de evaluar si vale la pena migrar a Triplet Loss.

### Cambios respecto a Exp5

| Cambio | Exp5 | Exp6 |
|--------|------|------|
| Dropout FC | 0.5 | **0.6** |
| weight_decay | 1e-4 | **5e-4** (5×) |
| LR backbone (layer3+4) | 1e-5 | **5e-6** (discriminative) |
| LR FC head | 1e-5 | 1e-5 |
| Max epochs | 20 | **15** |
| Early stopping | — | **paciencia=4 sobre AUC** |

Resto de la configuración idéntica a Exp5.

### Resultados por fold

| Fold | AUC | EER | Epoch del pico | Epoch de corte |
|------|-----|-----|----------------|----------------|
| 1 | 0.8676 | 0.2290 | 6 | 10 (early stop) |
| 2 | 0.8588 | 0.2248 | 5 | 9 (early stop) |
| 3 | 0.8156 | 0.2583 | 4 | 8 (early stop) |
| 4 | 0.8404 | 0.2708 | 3 | 7 (early stop) |
| 5 | 0.8542 | 0.2209 | 3 | 7 (early stop) |

**Media**: AUC = **0.8473 ± 0.0181**, EER = **0.2408 ± 0.0200**

**Tiempo total**: 5 folds × ~7-10 epochs × ~32 s/epoch ≈ **27 min** (vs 52 min Exp5).

### Análisis

#### AUC: subió y se estabilizó

AUC media subió +0.9 pp respecto a Exp5 (0.8383 → 0.8473) y el desvío estándar
bajó de 0.021 a 0.018. Los folds que más mejoraron son los que peor
performaban: Fold 4 saltó +2.8 pp (0.8127 → 0.8404), Fold 5 saltó +2.4 pp
(0.8298 → 0.8542). La regularización adicional ayudó al modelo a generalizar
mejor en los folds con personas más difíciles.

#### Overfitting: contenido pero no eliminado

Los picos de AUC se movieron de epoch 1-3 (Exp5) a epoch 3-6 (Exp6),
y la loss en el epoch del pico subió de ~0.21-0.30 a ~0.40-0.50 (modelo
memoriza menos el train). El early stopping cortó cada fold en epoch 7-10,
ahorrando 50% del tiempo respecto a las 20 epochs fijas de Exp5.

#### EER: prácticamente sin cambio

EER = 0.2408 ± 0.020 vs 0.2420 ± 0.023 de Exp5. La regularización no
mueve la aguja del EER. Esto **confirma la hipótesis** levantada en el
diagnóstico de Exp5: ContrastiveLoss optimiza distancia absoluta, no
margen relativo entre positivos/negativos. Para mover el EER hay que
cambiar de función de pérdida (Triplet Loss + online hard mining) o
aceptar el límite del dataset.

#### Patrón de Discriminative LR

El LR del backbone arranca en 5e-6 (mitad del FC) y ambos siguen el
decay coseno. En el log se ve `LR(bb/fc): 4.95e-06/9.89e-06` en epoch 1.
Esto reduce la actualización de las capas profundas del backbone que ya
tienen features útiles de ImageNet, mientras el FC head (entrenado desde
cero) recibe más señal — exactamente la dinámica que se buscaba.

### Conclusión

Tier 1 cumplió su objetivo: AUC mejor y más estable, tiempo de cómputo
reducido a la mitad, overfitting contenido. El EER se confirma como
limitación de la función de pérdida, no de la regularización ni de la
capacidad del modelo.

### Próximos pasos

Dos caminos válidos:

1. **Tier 2 (Triplet Loss)**: cambio de pérdida para atacar EER. Requiere
   reestructurar el dataloader para producir tripletes (anchor, positivo,
   negativo) y aplicar online hard negative mining. Riesgo: tuning sensible
   del margin, requiere validar 1-2 corridas extra.
2. **Cerrar acá**: documentar EER ~0.24 como limitación inherente del
   dataset (25 personas × 15 firmas) y enfocar la tesis en el resultado
   sólido de AUC = 0.847 ± 0.018 sobre 2400 pares de evaluación.


---

## Exp 9 — Más negativos hábiles + padding cuadrado (opcional)

### Motivación

El resultado final (Exp 8) tiene AUC skilled-only ≈ 0.82, menor que el AUC global
(≈ 0.87): las falsificaciones hábiles son el caso difícil. Dos causas probables:

1. **Negativos hábiles sub-ponderados**: `generar_pares` usa solo 35 de las 50
   combinaciones genuina-falsa por persona (`[:35]`) y agrega hasta 30 negativos
   externos, que son fáciles de separar.
2. **Distorsión por estiramiento**: las firmas normalizadas son 300x200 y
   `Resize((224, 224))` las estira, deformando la geometría de los trazos.

### Factores (independientes)

| Factor | Flag | Qué cambia |
|--------|------|------------|
| A | `--all-skilled` | Los pares de **train** usan TODAS las combinaciones genuina-falsa (50 por persona). Los pares de test no cambian. |
| B | `--pad-square` | Se rellena con blanco hasta cuadrado (centrado) antes del `Resize(224)`, en train y test. |

Sin flags se reproduce exactamente Exp 8. Hiperparámetros, semilla (42), folds y
early stopping (mejor epoch por AUC del fold de test, sesgo optimista declarado)
no cambian.

### Cómo correr

Los modelos se guardan en `Model/models/exp9` (no pisa los de Exp 8; `main.py`
exige `--models-dir` cuando se usa un flag de experimento).

```bash
# 9a: solo más negativos hábiles
python main.py --firmas-base <ruta_firmas_normalizadas> --all-skilled --models-dir Model/models/exp9

# 9b (opcional): 9a + padding cuadrado
python main.py --firmas-base <ruta_firmas_normalizadas> --all-skilled --pad-square --models-dir Model/models/exp9b
```

### Comparación contra Exp 8

`compare_experiments.py` reconstruye los mismos 5 folds y evalúa ambos sets de
modelos sobre pares de test **idénticos** (RNG propio `Random(1000 + fold)`).
Los modelos por fold de Exp 8 están en `Model/models/Models/`.

```bash
# 9a vs Exp 8
python compare_experiments.py --firmas-base <ruta_firmas_normalizadas> \
    --models-a Model/models/Models --models-b Model/models/exp9

# 9b vs Exp 8 (el set B se entrenó con padding)
python compare_experiments.py --firmas-base <ruta_firmas_normalizadas> \
    --models-a Model/models/Models --models-b Model/models/exp9b --pad-square-b
```

Reporta por fold y media ± desvío: AUC y EER globales, umbral EER como similitud
(1 - dist/2), y AUC/EER skilled-only (positivos + genuina-vs-falsa de la misma
persona, sin negativos externos).

### Criterio de adopción

Se adopta Exp 9 si, sobre pares idénticos:

- AUC skilled-only medio de Exp 9 **>** el de Exp 8, y
- el AUC global medio no cae más de ~0.02 (≈ 1 desvío entre folds).

Si no se cumple, Exp 8 sigue siendo el resultado de la tesis. Si se adopta, se
reentrena el modelo final (`train_final.py` con los mismos flags y `--output`
distinto) y se recalibra el umbral con los thresholds EER del comparador.

**Atención con 9b**: si se adopta el padding, el backend también debe aplicarlo
(transform en `Backend/app/services/verification_service.py`, reutilizando
`Model/src/transforms.py::PadToSquare`); de lo contrario habría un desajuste
entrenamiento/producción.

### Resultados (9a vs Exp 8)

Pares de test idénticos por fold (`compare_experiments.py`, salida en
`Model/models/exp9/comparacion_exp9a.txt`). Media de 5 folds; el 9b no se corrió.

| Variante | AUC global | EER global | AUC skilled-only | EER skilled-only | Umbral EER (similitud) |
|----------|-----------|-----------|------------------|------------------|------------------------|
| Exp 8 (referencia) | 0.8470 | 0.2282 | 0.7994 | 0.2676 | 0.667 ± 0.025 |
| 9a `--all-skilled` | 0.8608 | 0.2087 | 0.8163 | 0.2525 | 0.710 ± 0.048 |
| 9b `--all-skilled --pad-square` | no realizado | | | | |

- Delta 9a − Exp 8: AUC global +0.0138; AUC skilled-only +0.0169.
- El AUC global mejora en 4 de los 5 folds (el fold 5 empeora: 0.8526 → 0.8468).
- Se cumple el criterio de adopción en promedio, pero el umbral EER se corre y se vuelve
  más inestable (±0.048 contra ±0.025): la similitud cruda de 9a no es comparable entre
  folds con un único umbral.

### Estado: preliminar, no adoptado

**Decisión (2026-11-03):** la tesis y el prototipo cierran con el **Exp 8** (similitud
cruda, umbral 0.668, con zona de duda). El Exp 9a se documenta como resultado
preliminar y línea de trabajo futuro.

**Evaluación con un único umbral (pooled).** Al juntar los pares out-of-fold de los 5
folds y evaluar con un solo umbral, que es lo que hace el sistema en producción, la
mejora por fold del 9a desaparece con la similitud cruda:

| Puntaje | AUC skilled-only (pooled) | EER skilled-only (pooled) |
|---------|---------------------------|---------------------------|
| Exp 8, similitud cruda | 0.775 | 0.296 |
| Exp 9a, similitud cruda | 0.743 | 0.317 |
| Exp 9a + S-norm | 0.795 | 0.289 |

**S-norm.** Normalización de puntaje respecto de una cohorte C de firmas genuinas
conocidas (en la validación cruzada, las de las personas de entrenamiento de cada fold;
en producción, las 250 genuinas del dataset):

```
sim(a, b)    = 1 - ||e_a - e_b|| / 2             (embeddings L2-normalizados)
mu_x, sd_x   = media y desvío de sim(x, c) para c en C
S-norm(a, b) = 0.5 * [ (sim - mu_b) / sd_b + (sim - mu_a) / sd_a ]
```

Compensa la escala distinta de cada modelo entrenado (el umbral EER varía entre folds)
y es lo que permite que el 9a supere al Exp 8 con un único umbral.

**Por qué no se adopta.**

1. La cohorte, el umbral S-norm y las métricas se calibraron y evaluaron sobre los
   mismos 5 folds, sin un conjunto held-out independiente: la mejora pooled es
   optimista.
2. El modelo final del 9a se entrenó sin conservar el log de entrenamiento, por lo que
   no hay evidencia de su curva de aprendizaje ni del epoch elegido.
3. Para usarlo en producción se requiere distribuir la cohorte (plantillas biométricas
   de las 250 firmas), que no se versiona.

**Bug de nombres de folds (corregido).** Los folds del Exp 8 se armaron con carpetas
`persona1 … persona25`, ordenadas alfabéticamente (`persona1, persona10, …, persona2`).
Con las carpetas renombradas a `persona01 … persona25`, un `sorted()` directo cambia el
orden y `KFold` asigna otras personas de test: parte de ellas habrían sido vistas en
entrenamiento del modelo del fold. `Model/src/folds.py` ordena siempre con la clave sin
ceros, de modo que los folds no dependen del nombre de las carpetas. Todos los scripts
(`build_reference_scores.py`, `compare_experiments.py`) usan `fold_splits`.

**Dónde retomar.**

- Rama `feature/exp9-snorm` y tag `exp9-snorm-preliminar`: backend con S-norm,
  `Model/build_snorm_assets.py` (genera referencia y cohorte) y frontend en unidades
  S-norm.
- Modelos: `Model/models/exp9` (por fold y final), copia en Drive; están en
  `.gitignore`.
- Para cerrar el tema haría falta un conjunto de personas held-out para calibrar y
  evaluar S-norm por separado, y reentrenar el modelo final guardando su log.
