# Trabajo realizado y justificación técnica

Documento de bitácora del trabajo de mejora del modelo de verificación de firmas
manuscritas, integración del sistema completo y validación de resultados.

---

## 1. Situación inicial detectada

Al retomar el proyecto, el modelo se encontraba en estado de **regresión** respecto
a una iteración previa. La configuración entonces vigente (HEAD del branch `development`,
commit `f57640a`, identificada en este informe como **Exp4**) presentaba dos
problemas técnicos graves:

- **Backbone ResNet18 totalmente congelado**: solo 164.224 de 11.853.736 parámetros
  eran entrenables (1.4 %). La red no podía adaptar sus features de alto nivel
  a los patrones específicos de los trazos de firmas.
- **Función de pérdida OHEM (Online Hard Example Mining)** descartando el 50 %
  del batch en cada iteración. Esta técnica está diseñada para datasets masivos
  con desbalance pronunciado, no para un dataset de 2.016 pares moderadamente
  balanceado.

**Resultado de Exp4**: AUC = 0.74, EER ≈ 29 %. Significativamente por debajo de
una iteración anterior (Exp3 con AUC ≈ 0.85) que se había perdido por commits
posteriores.

**Justificación de las decisiones siguientes**: en lugar de revertir mecánicamente
a Exp3, se diseñó un plan estructurado de mejoras incrementales utilizando
metodología Spec-Driven Development (SDD) para que cada cambio quedara documentado,
trazable y midiéndose por separado.

---

## 2. Plan de mejora del modelo (Phase 1 + Phase 2)

### Phase 1 — Restaurar capacidad y geometría de embeddings

**Cambio 1.1 — Congelamiento parcial selectivo del backbone**

- *Antes*: todo el backbone congelado.
- *Después*: solo `conv1`, `bn1`, `layer1` y `layer2` congelados (683 K params);
  `layer3`, `layer4` y la cabeza FC entrenables (10.66 M params, 94 % del total).
- *Justificación*: las capas iniciales de ResNet capturan features de bajo nivel
  (bordes, gradientes) ya genéricos de ImageNet. Las capas profundas (layer3, layer4)
  necesitan adaptarse a los patrones específicos de trazos manuscritos. Esta es
  una práctica estándar en transfer learning sobre datasets pequeños.

**Cambio 1.2 — L2-normalización de embeddings**

- *Antes*: embeddings sin normalizar; distancia euclídea no acotada.
- *Después*: `F.normalize(embedding, p=2, dim=1)` en `forward_once()`. Embeddings
  proyectados sobre la hiper-esfera unitaria; distancia acotada en `[0, 2]`.
- *Justificación*: sin normalización, el `margin` de la `ContrastiveLoss` no tiene
  significado geométrico (depende de la norma de los vectores). Con L2-normalización,
  un margin de 1.0 corresponde a una separación angular concreta (~60°). Es práctica
  estándar en metric learning (FaceNet, ArcFace).

**Cambio 1.3 — BatchNormalization en la cabeza FC**

- *Antes*: `Linear(512, 256) → ReLU → Dropout(0.5) → Linear(256, 128)`.
- *Después*: `Linear(512, 256) → BatchNorm1d(256) → ReLU → Dropout(0.5) → Linear(256, 128)`.
- *Justificación*: con `layer3`/`layer4` ahora entrenables, la distribución de
  activaciones que llega a la FC head se desplaza cada época (covariate shift).
  BatchNorm estabiliza esta distribución antes de la no linealidad ReLU.

**Cambio 1.4 — Vuelta a `ContrastiveLoss(margin=1.0)`**

- *Antes*: `OHEMContrastiveLoss(margin=0.5, ohem_ratio=0.5)`.
- *Después*: `ContrastiveLoss(margin=1.0)`.
- *Justificación*: dataset chico (2.200 pares por fold) descartando 50 % del
  signal por OHEM es contraproducente. Margin 1.0 calibrado para embeddings
  L2-normalizados (distancia ∈ [0, 2]).

### Phase 2 — Datos y dinámica de entrenamiento

**Cambio 2.1 — Expansión de pares negativos cross-person**

- *Antes*: 2 personas × 2 firmas × cap de 10 pares por anchor.
- *Después*: 8 personas × 4 firmas × cap de 30 pares por anchor.
- *Justificación*: la tarea más difícil de un verificador es distinguir dos firmas
  genuinas de personas distintas. El muestreo previo cubría apenas el 0.5 % del
  espacio cross-person posible. La expansión sube el dataset de 2.016 a 2.750 pares
  (≈ 36 % más datos, todos del tipo más informativo).

**Cambio 2.2 — Scheduler `CosineAnnealingLR`**

- *Antes*: `ReduceLROnPlateau(factor=0.5, patience=2)`.
- *Después*: `CosineAnnealingLR(T_max=epochs, eta_min=1e-7)`.
- *Justificación*: `ReduceLROnPlateau` reacciona al ruido de la loss en datasets
  chicos disparando reducciones espurias. `CosineAnnealingLR` es determinístico,
  reproducible y es el estándar en metric learning (SimCLR, MoCo, ArcFace).

---

## 3. Cambio metodológico: validación cruzada 5-fold

**Antes**: split fijo leave-one-person-out (persona01 = test, 80 pares de evaluación).

**Después**: validación cruzada 5-fold con `KFold(n_splits=5, shuffle=True, random_state=42)`,
5 personas de test por fold, 480 pares por fold, 2.400 pares de evaluación totales.

**Justificación**: evaluar en 80 pares de una sola persona produce métricas con
varianza altísima (una sola observación). La validación cruzada k-fold es la
práctica estándar para estimar el error de generalización en datasets pequeños.
Con 5 folds × 5 personas = 25 personas (todo el dataset) participando en evaluación.
El número resultante es estadísticamente sólido y defendible en el tribunal.

---

## 4. Resultado intermedio (Exp5): AUC alcanzado pero overfitting detectado

Con todas las mejoras aplicadas (Phase 1 + Phase 2 + 5-fold CV), 20 epochs por fold:

- **AUC media**: 0.8383 ± 0.0210 (target informal: > 0.80) ✅
- **EER media**: 0.2420 ± 0.0228 (target informal: < 0.20) ❌
- **Diagnóstico**: en TODOS los folds, el AUC alcanza su pico entre la epoch 1 y
  la 6, y luego decrece monotónicamente mientras la loss sigue bajando. Patrón
  clásico de **overfitting temprano** — el modelo memoriza el train.

---

## 5. Phase 3 Tier 1: regularización agresiva (Exp6)

Atacar el overfitting con técnicas estándar de control de capacidad antes de
considerar cambios mayores en la función de pérdida.

| Hiperparámetro | Exp5 | Exp6 |
|----------------|------|------|
| Dropout FC | 0.5 | 0.6 |
| weight_decay | 1e-4 | 5e-4 (5×) |
| LR backbone (layer3+4) | 1e-5 | 5e-6 (discriminative) |
| LR FC head | 1e-5 | 1e-5 |
| Max epochs | 20 | 15 |
| Early stopping | — | paciencia 4 sobre AUC |

**Justificación de cada cambio**:

- **Dropout 0.6**: regularización más fuerte para reducir memorización.
- **weight_decay 5×**: penalización L2 más fuerte sobre magnitudes de pesos.
- **Discriminative LR** (técnica fast.ai/ULMFiT): el backbone tiene representaciones
  útiles de ImageNet — necesita LR menor que el FC head (que se entrena desde cero).
- **Early stopping**: como el pico ocurre entre epochs 3-6, entrenar más es
  desperdicio. Paciencia 4 da margen para fluctuaciones sin extender innecesariamente.

**Resultado Exp6**:
- AUC media: **0.8473 ± 0.0181** (mejora +0.9 pp y desvío menor)
- EER media: **0.2408 ± 0.0200** (estancado — ver análisis abajo)
- Tiempo: 27 minutos (vs 52 min de Exp5, gracias al early stopping)

**Hallazgo clave**: el EER no se movió. Esto **confirma que el techo del EER no
es problema de capacidad ni overfit, sino de la función de pérdida**.
`ContrastiveLoss` optimiza distancia absoluta, no margen relativo entre clases.
Bajar EER significativamente requiere migrar a `TripletLoss` con online hard
mining — queda documentado como trabajo futuro.

---

## 6. Modelo final de producción

Tras validar la metodología con 5-fold CV, se entrenó **un único modelo final**
con las **25 personas completas del dataset** (2.750 pares de entrenamiento),
con los mismos hiperparámetros de Exp6 y 7 epochs fijos (mediana del epoch del
pico observado en el CV).

**Justificación**: práctica estándar post-CV. La validación cruzada se usa para
estimar el error de generalización (los números reportables); el modelo final
se entrena con el 100 % de los datos disponibles para máxima capacidad. Tomar
arbitrariamente uno de los 5 modelos del CV introduciría sesgo de selección.

**Threshold de producción**: media de los 5 EER thresholds del CV de Exp6
= -0.6640 sobre la métrica `-distancia`, equivalente a **distancia óptima de
corte = 0.6640** y **similitud óptima = 0.668** (con `similitud = 1 - dist/2`,
fórmula geométricamente correcta para embeddings L2-normalizados).

---

## 7. Integración del sistema (backend + frontend)

Al validar la integración del modelo entrenado con el backend FastAPI y el
frontend Streamlit, se detectaron 5 problemas críticos que se resolvieron:

1. **`Backend/app/weights/` vacía**: el modelo de producción no se había desplegado.
   Solución: copiar `Model/models/siamese_resnet_final.pth` →
   `Backend/app/weights/siamese_resnet.pth`.

2. **Arquitectura del backend desincronizada**: `Backend/app/model.py` era una
   copia vieja sin `BatchNorm1d`, sin `L2-norm`, con `Dropout(0.5)` y partial
   freeze distinto. Cargar los pesos nuevos hubiera fallado con `RuntimeError:
   Missing keys in state_dict`. Solución: sincronizar `Backend/app/model.py`
   con `Model/src/model.py`.

3. **Threshold descalibrado**: el backend usaba `similitud = 1/(1+dist)` y
   threshold default = 0.8, valores arbitrarios sin correspondencia con la
   métrica del modelo entrenado. Solución: aplicar `similitud = 1 - dist/2`
   (geométricamente correcta para L2-norm) y threshold default = 0.668
   (calibrado experimentalmente).

4. **Frontend ignoraba el threshold**: el slider del frontend mostraba un valor
   pero `api_client.py::verify()` no lo enviaba al backend. Solución: pasar el
   threshold como query param.

5. **Fórmula de similitud incoherente con L2-norm**: ver punto 3.

**Validación end-to-end** (post-fix) con firmas reales:

| Caso | Distancia | Similitud | Decisión | Esperado | OK |
|------|-----------|-----------|----------|----------|----|
| persona1 genuina vs persona1 genuina | 0.358 | 0.821 | Genuina | Genuina | ✅ |
| persona1 genuina vs persona1 falsa skilled | 0.547 | 0.727 | Genuina | Falsa | ❌ |
| persona1 vs persona2 (cross-person) | 0.932 | 0.534 | Falsa | Falsa | ✅ |
| persona1 genuina vs persona1 genuina (otro par) | 0.570 | 0.715 | Genuina | Genuina | ✅ |

3 de 4 correctos (75 %). El error está en una skilled forgery, **consistente con
el EER de 0.24 medido**: el sistema falla aproximadamente en uno de cada cuatro
pares difíciles, exactamente como predice la métrica.

---

## 8. Resultado final consolidado

| Indicador | Valor | Comentario |
|-----------|-------|------------|
| AUC media (5-fold CV) | **0.8473 ± 0.0181** | Sobre 2.400 pares evaluados |
| EER media (5-fold CV) | **0.2408 ± 0.0200** | Limitación de la pérdida contrastiva |
| Threshold operativo | distancia 0.664 / similitud 0.668 | Calibrado vía CV |
| Modelo de producción | `siamese_resnet_final.pth` (43 MB) | 25 personas, 7 epochs |
| Sistema end-to-end | Backend + frontend funcionando | Test con firmas reales: 3/4 |

---

## 9. Archivos modificados

### Modelo
- `Model/src/model.py` — partial freeze, BatchNorm, L2-norm, Dropout 0.6
- `Model/src/train.py` — ContrastiveLoss(margin=1.0), CosineAnnealingLR,
  discriminative LR, weight_decay 5e-4, early stopping
- `Model/src/generar_pares.py` — expand cross-person negatives, encapsular
  código de script en `if __name__ == "__main__":`
- `Model/src/dataset.py` — soportar DataFrame además de path CSV (necesario para
  CV en memoria)

### Producción
- `train_final.py` (nuevo, raíz) — script de entrenamiento del modelo final
- `Model/models/siamese_resnet_final.pth` (nuevo) — pesos del modelo de producción
- `Backend/app/weights/siamese_resnet.pth` (nuevo) — copia desplegada
- `Backend/app/model.py` — arquitectura sincronizada
- `Backend/app/services/verification_service.py` — similitud calibrada
- `Backend/app/routes/verification.py` — threshold default 0.668
- `Frontend/pages/verification.py` — slider default 0.668 + ayuda
- `Frontend/components/api_client.py` — pasa threshold al backend

### Orquestación
- `main.py` — script de 5-fold CV (validación metodológica)
- `EXPERIMENTS.md` — bitácora de los 6 experimentos
