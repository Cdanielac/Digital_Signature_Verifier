# Relación del trabajo realizado con los Anexos II y III

Este documento analiza el grado de cumplimiento del trabajo técnico realizado
respecto a los compromisos formales establecidos en el **Anexo II** (plan de
trabajo aprobado) y el estado actual del **Anexo III** (documento de tesis).

---

## 1. Cumplimiento del Anexo II — Objetivos del proyecto

El Anexo II declara un Objetivo General y seis Objetivos Específicos.
**Ninguno de ellos comprometió umbrales numéricos** (no hay compromiso de
"AUC ≥ X" ni "EER ≤ Y"). Los compromisos son cualitativos y procedimentales.

### Objetivo General

> Desarrollar un prototipo funcional de verificación automática de firmas
> manuscritas, software basado en Inteligencia Artificial, capaz de verificar
> la autenticidad de firmas manuscritas digitalizadas u offline mediante el
> uso de Redes Neuronales Siamesas, con el fin de proporcionar un mecanismo
> de apoyo en la detección de falsificaciones hábiles.

**Cumplimiento**: ✅ El prototipo está funcional. Se entrega:
- Modelo siamés basado en ResNet18 entrenado.
- Servicio backend (FastAPI) que expone el modelo vía API REST.
- Cliente web (Streamlit) que permite a un usuario subir dos firmas y obtener
  la decisión del sistema.
- Capacidad demostrada de discriminar firmas genuinas de falsificaciones hábiles
  con AUC = 0.847 sobre 2.400 pares evaluados en validación cruzada.

### Objetivos Específicos

| # | Objetivo Específico | Evidencia de cumplimiento |
|---|---|---|
| 1 | Recopilar y preprocesar dataset focalizado en firmas genuinas y falsificaciones hábiles, aplicando técnicas de normalización y aumento de datos. | Dataset de 25 personas × (10 genuinas + 5 falsificaciones hábiles) preprocesado con normalización a 224×224 y data augmentation (rotación, traslación, jitter cromático, blur, erasing). Implementado en `Model/src/dataset.py` y `train.py`. |
| 2 | Implementar y comparar diversas configuraciones de redes, evaluando el desempeño de modelos entrenados desde cero frente a Transfer Learning. | Se documentan **6 experimentos** evolutivos (Exp1 CNN scratch → Exp6 ResNet18 con regularización agresiva). Comparativa cuantitativa documentada en `EXPERIMENTS.md`. |
| 3 | **Evaluar la precisión del prototipo empleando métricas estandarizadas en biometría, tales como AUC y EER.** | Se computan AUC (área bajo curva ROC) y EER (Equal Error Rate) en TODAS las evaluaciones. Para el resultado final se utiliza validación cruzada 5-fold con 2.400 pares de evaluación: AUC = 0.847 ± 0.018, EER = 0.241 ± 0.020. |
| 4 | Diseñar, entrenar y validar un modelo de IA basado en redes siamesas con una muestra de firmas digitalizadas. | Modelo `SiameseResNet` (ResNet18 backbone + cabeza FC con BatchNorm + embeddings L2-normalizados) entrenado y validado tanto vía CV como vía modelo final con todas las 25 personas. Pesos en `Model/models/siamese_resnet_final.pth`. |
| 5 | Desarrollar una API REST que permita la exposición del modelo predictivo y facilite su integración con sistemas cliente web. | Implementada con FastAPI: endpoints `POST /auth/login`, `POST /auth/register`, `POST /verification/`. Cliente Streamlit consumiéndola. Funcionando end-to-end (validado con firmas reales). |
| 6 | Aplicar la metodología CRISP-DM. | Aplicada en las fases del proyecto: comprensión del problema (Cap 1), preparación de datos (preprocesamiento + generación de pares), modelado (6 experimentos iterativos), evaluación (validación cruzada 5-fold), despliegue (modelo en producción + API + frontend). |

### Sobre la ausencia de umbrales numéricos comprometidos

En el Anexo II, el Objetivo Específico 3 establece textualmente que se "evaluará
la precisión... empleando métricas estandarizadas... tales como AUC y EER".
**El compromiso es METODOLÓGICO** (utilizar las métricas correctas), **no
NUMÉRICO** (alcanzar valores específicos).

Esta distinción es importante por dos razones:

1. **Académicamente correcta**: en investigación científica, comprometer
   umbrales numéricos antes de empezar un experimento sería forzar el resultado
   o limitar la honestidad del reporte. La práctica estándar es declarar
   métricas y reportar lo que se obtiene.

2. **Coherente con la naturaleza del problema**: el techo del rendimiento
   en verificación offline de firmas con falsificaciones hábiles está acotado
   por límites teóricos del enfoque (Capítulo 5 del Anexo III ya discute
   este punto), no por la habilidad del prototipo.

**Conclusión**: el resultado obtenido (AUC = 0.847, EER = 0.241) cumple
**holgadamente** con el Objetivo Específico 3, ya que las métricas no solo
fueron empleadas sino que el modelo logra una **discriminación efectiva**
(AUC > 0.80) **sustancialmente superior** al estado del arte previo del
mismo proyecto (AUC = 0.74 reportado en Exp3 según el Anexo III actual).

---

## 2. Estado del Anexo III — Documento de tesis

El Anexo III, en su versión revisada al inicio de esta etapa, **estaba
desactualizado** respecto a los resultados ahora disponibles. Se identifican
tres áreas que requieren actualización:

### 2.1 Resumen (página 2)

**Texto actual**:
> El trabajo detalla cuatro experimentos evolutivos, concluyendo que la
> configuración óptima se alcanza al aprovechar las representaciones
> geométricas base de la red y afinar una función de pérdida de tipo
> Contrastive Loss.

**Por qué requiere actualización**: ahora se cuenta con **6 experimentos**
(no 4), y el modelo "óptimo" cambió de Exp3 (AUC 0.74) a Exp6 (AUC 0.847).
Adicionalmente, la metodología de validación pasó de un split fijo a 5-fold
cross-validation, lo cual es un fortalecimiento metodológico relevante.

### 2.2 Capítulo 4.2 — Tabla de Validación de la Solución Tecnológica

**Estado actual**: tabla con 4 experimentos, último Exp4 con OHEM (AUC 0.60).

**Cambio necesario**: ampliar la tabla a 6 experimentos, agregando Exp5
(plan SDD aplicado, primer 5-fold CV) y Exp6 (Tier 1 anti-overfit, resultado
final).

### 2.3 Capítulo 4.5 — Resultados del último entrenamiento

**Estado actual** (transcripción literal):
> Los resultados obtenidos en el último entrenamiento muestran:
> - Curva ROC con área bajo la curva (AUC) superior a …
> - Equal Error Rate (EER) cercano a *…*
> - El umbral óptimo de decisión fue identificado automáticamente a partir
>   del punto de EER y se utilizó para la calibración de la aplicación.

**Cambio necesario**: completar los placeholders (`…`) con los valores
finales obtenidos:
- AUC superior a **0.84** (concretamente 0.8473 ± 0.0181)
- EER cercano a **0.24** (concretamente 0.2408 ± 0.0200)
- Umbral óptimo: distancia ≈ 0.664 / similitud ≈ 0.668

### 2.4 Capítulo 5.1 — Conclusiones

**Texto actual** (fragmento clave):
> ... el prototipo desarrollado en el Experimento 3 (AUC 0.74) representa un
> punto de equilibrio óptimo para la arquitectura ResNet18 dados los datos
> disponibles, evidenciando el techo tecnológico del enfoque offline antes
> de requerir la transición a sistemas de captura dinámica.

**Por qué requiere actualización**: el "techo" en AUC = 0.74 fue **superado**
por el trabajo posterior. La narrativa del techo se mantiene válida pero
referida al **EER**, no al AUC: con `ContrastiveLoss` y datos offline el EER
parece tener un piso natural en torno a 0.24, y bajar de ahí requiere migrar
a funciones de pérdida más sofisticadas (Triplet Loss + online hard mining)
o incorporar señales dinámicas (capturas online).

### 2.5 Capítulo 5.2 — Futuros trabajos

**Estado actual**: ya menciona expresamente Triplet Loss como evolución
natural ("Reemplazar la métrica de pérdida de tipo Contrastive Loss en
favor de una Triplet Loss").

**No requiere cambio sustancial**: este planteamiento se mantiene válido
y ahora está mejor justificado, ya que el trabajo experimental de Exp6
demostró concretamente que la regularización agresiva no baja el EER —
confirmando que el cambio de función de pérdida es la línea de trabajo
necesaria.

---

## 3. Resumen del cumplimiento

| Documento | Estado |
|-----------|--------|
| **Anexo II — Objetivos** | ✅ Cumplido en su totalidad. Los seis objetivos específicos tienen evidencia documentada y verificable. Sin umbrales numéricos comprometidos formalmente; el resultado obtenido (AUC 0.847) supera ampliamente el resultado previo (AUC 0.74) del mismo proyecto. |
| **Anexo III — Tesis** | ⚠️ Requiere actualización en cinco secciones identificadas (Resumen, Cap 4.2, Cap 4.5, Cap 5.1 y opcionalmente Cap 5.2). Los cambios son redaccionales — no implican re-ejecutar experimentos ni re-diseñar la solución. |

El **documento `03_redaccion_informe.md`** entrega los textos de reemplazo
listos para incorporar al Anexo III sin trabajo adicional.

---

## 4. Coherencia con la metodología declarada (CRISP-DM)

Se verifica que el trabajo realizado mantiene la coherencia con la metodología
CRISP-DM declarada en el Anexo II:

| Fase CRISP-DM | Evidencia en el trabajo realizado |
|---|---|
| Comprensión del negocio | Diagnóstico del problema (regresión Exp4) y definición de objetivos cuantificables (atacar overfitting, mejorar capacidad). |
| Comprensión de los datos | Análisis del dataset (25 personas × 15 firmas), generación de estadísticas de pares por tipo (positivos, negativos hábiles, negativos cross-person). |
| Preparación de los datos | Expansión de pares cross-person (de 240 a ~720 por dataset), normalización 224×224, augmentation, generación de DataFrames in-memory para CV. |
| Modelado | 6 experimentos documentados en `EXPERIMENTS.md`, cada uno con configuración explícita, hiperparámetros, métricas. |
| Evaluación | Migración de split fijo a validación cruzada 5-fold; cómputo sistemático de AUC, EER y umbrales óptimos. |
| Despliegue | Modelo final entrenado con todo el dataset + integración con backend FastAPI + cliente Streamlit + validación end-to-end con firmas reales. |
