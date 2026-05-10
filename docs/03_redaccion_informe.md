# Texto de actualización propuesto para el Anexo III

Este documento entrega los **textos finales** listos para reemplazar las
secciones desactualizadas del Anexo III (documento de tesis). Cada bloque
indica la sección de destino, el texto actual y el texto propuesto.

> **Nota sobre estilo**: los textos respetan el registro académico del Anexo III
> existente (formal, en español, sin uso de emojis ni anglicismos innecesarios)
> y se integran con el resto del informe sin disonancia estilística.

---

## Reemplazo 1 — Resumen (página 2)

### Texto actual

> El trabajo detalla cuatro experimentos evolutivos, concluyendo que la
> configuración óptima se alcanza al aprovechar las representaciones
> geométricas base de la red y afinar una función de pérdida de tipo
> Contrastive Loss. Los resultados demuestran la viabilidad de la
> verificación estática hasta cierto umbral técnico, sentando las bases
> metodológicas para futuros desarrollos biométricos e integraciones
> mediante servicios web (API REST).

### Texto propuesto (reemplazo)

> El trabajo detalla seis experimentos evolutivos. La configuración óptima
> se alcanza al combinar el aprovechamiento de las representaciones
> geométricas base de la red con un esquema de afinamiento parcial del
> backbone, normalización L2 de los embeddings, regularización agresiva y
> validación cruzada estratificada en cinco particiones. Los resultados,
> medidos sobre 2.400 pares de evaluación distribuidos entre las 25 personas
> del conjunto de datos, alcanzan un Área Bajo la Curva (AUC) de 0.847 ± 0.018
> y una Tasa de Error Equivalente (EER) de 0.241 ± 0.020. Estos indicadores
> demuestran la viabilidad de la verificación estática y sentan las bases
> metodológicas para futuros desarrollos biométricos. La solución se completa
> con la integración del prototipo en un servicio web (API REST) consumido
> por una interfaz cliente.

---

## Reemplazo 2 — Capítulo 4.2: Validación de la solución tecnológica

### Texto actual de la introducción al cuadro

> El componente predictivo del software superó una rigurosa etapa de
> entrenamiento y experimentación empírica. Dicha validación se estructuró
> de manera progresiva a lo largo de cuatro ensayos metodológicos.

### Texto propuesto

> El componente predictivo del software superó una rigurosa etapa de
> entrenamiento y experimentación empírica. Dicha validación se estructuró
> de manera progresiva a lo largo de seis ensayos metodológicos. Los primeros
> cuatro ensayos exploraron arquitectura y función de pérdida sobre un
> particionado fijo (leave-one-person-out). El quinto y el sexto ensayo
> consolidaron la mejor arquitectura conocida y migraron a una validación
> cruzada estratificada en cinco particiones, fortaleciendo la solidez
> estadística de las métricas reportadas.

### Tabla 2 — Reemplazo completo

> Tabla 2. Resultados de los seis experimentos metodológicos.

| Experimento | Arquitectura y configuración | Pérdida (Loss) | AUC | EER | Diagnóstico técnico |
| :---: | --- | :---: | :---: | :---: | --- |
| 1. Línea base | CNN pequeña (3 conv + 2 FC). Entrenamiento desde cero. Entrada 224×224. | 0.0064 | 0.50 | n/r | Sobreajuste severo. Memorización del set de entrenamiento, generalización equivalente al azar. |
| 2. Transferencia simple | ResNet18 preentrenada (ImageNet). Fine-tuning completo de todas las capas. | 0.0150 | 0.47 | n/r | El ajuste irrestricto destruyó las representaciones genéricas previas. Sobreajuste catastrófico. |
| 3. Prototipo equilibrado | ResNet18 preentrenada. Capas iniciales congeladas. Decay de tasa de aprendizaje y data augmentation severo. | 0.2600 | 0.74 | 0.29 | Configuración funcional. Las features genéricas de ImageNet se preservan; las capas profundas se especializan en patrones de trazo. |
| 4. Exigencia OHEM | ResNet18 (config. 3) + Online Hard Example Mining sobre la pérdida contrastiva. | 0.4100 | 0.60 | n/r | OHEM descarta el 50 % del batch, contraproducente en datasets de tamaño moderado. Inestabilidad del gradiente. |
| 5. Reestructuración + 5-fold CV | ResNet18 con congelamiento parcial selectivo (`conv1`, `bn1`, `layer1`, `layer2`); embeddings L2-normalizados; BatchNorm en la cabeza FC; pérdida contrastiva con margin 1.0; CosineAnnealingLR; expansión de pares negativos cross-person. Validación cruzada en 5 particiones. | 0.21–0.30 | 0.838 ± 0.021 | 0.242 ± 0.023 | Configuración funcional con metodología de evaluación robusta. Se detecta sobreajuste temprano (pico de AUC entre epoch 1 y 6). |
| **6. Configuración óptima** | Configuración del Exp. 5 + regularización aumentada (Dropout 0.6, weight_decay 5e-4); tasas de aprendizaje diferenciadas para backbone (5e-6) y cabeza FC (1e-5); early stopping con paciencia 4 sobre AUC. | 0.40–0.50 | **0.847 ± 0.018** | **0.241 ± 0.020** | **Resultado final.** El control de sobreajuste estabilizó la AUC y redujo el desvío. La meseta del EER se interpreta como límite intrínseco a la pérdida contrastiva sobre embeddings estáticos, no como problema de capacidad ni de regularización. |

> Nota: en los Experimentos 1, 2 y 4 no se informa EER porque las curvas
> resultantes corresponden a comportamiento próximo al azar (Exp 1, 2)
> o a inestabilidad del clasificador (Exp 4), respectivamente, condiciones
> en las que el EER carece de interpretación útil.

### Texto propuesto para el "Análisis de los experimentos" (continuación)

> El Experimento 1 demostró la insuficiencia de los modelos superficiales
> carentes de preentrenamiento. La rápida convergencia de la función de
> pérdida hacia 0.0064 no representó generalización sino memorización: la
> red carecía de la complejidad funcional para captar las inflexiones
> espaciales que caracterizan a un atacante humano practicando un trazo ajeno.
>
> El tránsito hacia ResNet18 (Experimentos 2 y 3) resultó transformador. El
> Experimento 2 comprobó empíricamente que un dataset acotado resulta
> insuficiente para actualizar de manera segura los millones de parámetros
> de una red profunda sin distorsionar los mapas de características genéricos.
> El Experimento 3 alcanzó por primera vez un punto operativo: la decisión de
> congelar las capas iniciales y aplicar regularización posibilitó alcanzar
> AUC = 0.74 con EER cercano al 29 %.
>
> El Experimento 4 confirmó la incompatibilidad entre la técnica OHEM (Online
> Hard Example Mining) y un dataset de tamaño moderado. Forzar a la red a
> aprender exclusivamente de los ejemplos más difíciles redujo el AUC a 0.60,
> dado que el mecanismo descarta señal útil del 50 % restante del batch.
>
> Los Experimentos 5 y 6 introdujeron tres mejoras estructurales: (i) la
> normalización L2 de los embeddings, que dota de significado geométrico al
> margin de la pérdida contrastiva; (ii) la incorporación de BatchNormalization
> en la cabeza de proyección, necesaria al descongelar las capas profundas
> del backbone; (iii) la migración a validación cruzada estratificada en cinco
> particiones, lo que multiplica por 30 la cantidad de pares evaluados (de 80
> a 2.400) y reduce significativamente la varianza de las métricas reportadas.
>
> El Experimento 6 incorporó adicionalmente regularización agresiva (Dropout
> 0.6, weight_decay incrementado cinco veces), tasas de aprendizaje diferenciadas
> para el backbone y la cabeza FC (técnica conocida como discriminative learning
> rates), y un mecanismo de detención temprana basado en AUC. Estas medidas
> mitigaron el sobreajuste temprano observado en el Experimento 5 y elevaron la
> AUC media a 0.847 con desvío estándar de 0.018, manteniendo el EER en 0.241.
> La estabilidad del EER frente a las modificaciones de regularización constituye
> evidencia empírica de que el límite operativo no se debe a falta de capacidad
> ni a sobreajuste, sino a la naturaleza de la función de pérdida contrastiva
> aplicada sobre embeddings estáticos.

---

## Reemplazo 3 — Capítulo 4.5: Resultados del último entrenamiento

### Texto actual (con placeholders sin completar)

> Los resultados obtenidos en el último entrenamiento muestran:
> - Curva ROC con área bajo la curva (AUC) superior a …
> - Equal Error Rate (EER) cercano a *…* lo cual indica un equilibrio
>   aceptable entre tasas de falsos positivos y falsos negativos.
> - El umbral óptimo de decisión fue identificado automáticamente a partir
>   del punto de EER y se utilizó para la calibración de la aplicación.

### Texto propuesto (reemplazo)

> Los resultados obtenidos en el último entrenamiento, evaluado mediante
> validación cruzada estratificada en cinco particiones sobre 2.400 pares
> distribuidos entre las 25 personas del conjunto de datos, son los siguientes:
>
> - Curva ROC con un Área Bajo la Curva (AUC) media de **0.847** con desvío
>   estándar de **0.018**, indicando una capacidad discriminativa estable y
>   reproducible entre particiones.
> - Tasa de Error Equivalente (EER) media de **0.241** con desvío estándar
>   de **0.020**, lo que refleja el solapamiento residual entre las
>   distribuciones de pares positivos y negativos en el espacio de embeddings.
> - El umbral óptimo de decisión, identificado automáticamente a partir del
>   punto de EER de cada partición, se promedió a través de los cinco folds
>   obteniendo un valor operativo de **0.664** sobre la distancia euclídea
>   entre embeddings normalizados, equivalente a una similitud geométrica
>   de **0.668** sobre la escala normalizada [0, 1].
> - El modelo de producción se entrenó adicionalmente sobre las 25 personas
>   completas del dataset (2.750 pares de entrenamiento) durante 7 épocas,
>   utilizando la configuración óptima del Experimento 6. Este modelo es el
>   desplegado en el servicio backend y consumido por la interfaz cliente.
>
> Estos indicadores confirman que el modelo logra una discriminación efectiva
> entre firmas genuinas y falsificadas dentro del dataset disponible, con
> métricas estadísticamente sólidas gracias al protocolo de validación cruzada
> empleado. La diferencia entre el valor de AUC alcanzado y la unidad teórica
> ideal, así como el valor del EER residual, son consistentes con los límites
> intrínsecos del enfoque offline para falsificaciones hábiles, según se
> discute en el Capítulo 5.

---

## Reemplazo 4 — Capítulo 5.1: Conclusiones

### Fragmento actual a reemplazar

> Obligar a una función de pérdida computacional a maximizar la distancia
> vectorial entre dos imágenes virtualmente idénticas termina inyectando
> ruido matemático contraproducente en los grafos de optimización,
> justificando así el tope de rendimiento del AUC de 0.74 obtenido durante
> la validación.

### Texto propuesto (reemplazo)

> Obligar a una función de pérdida basada en distancia absoluta a separar
> dos imágenes visualmente próximas inyecta ruido matemático en los grafos
> de optimización, lo que se manifiesta empíricamente en una meseta del
> EER en torno a 0.24 que las técnicas de regularización agresiva
> aplicadas en el Experimento 6 no logran mover. Sin embargo, la AUC sí
> respondió a las mejoras introducidas, ascendiendo desde 0.74 (Experimento
> 3) a 0.847 (Experimento 6) gracias a la combinación de afinamiento parcial
> selectivo del backbone, normalización L2 de los embeddings, expansión de
> pares negativos cross-person y validación cruzada. Esto delimita con
> precisión el techo tecnológico del enfoque offline con pérdida contrastiva:
> el modelo logra rankear correctamente las firmas (AUC alta) pero no
> consigue separarlas linealmente con un umbral fijo (EER alto). La transición
> a funciones de pérdida basadas en margen relativo (Triplet Loss con
> minería de negativos difíciles online) o la incorporación de señales
> dinámicas de captura online constituyen las líneas de trabajo necesarias
> para reducir el EER significativamente.

---

## Reemplazo 5 — Capítulo 5.2: Futuros trabajos

El primer ítem de futuros trabajos del Anexo III ya menciona Triplet Loss.
Se propone la siguiente reformulación, más justificada técnicamente
gracias al trabajo experimental realizado:

### Texto actual

> Implementación de arquitecturas de tres ramas. Reemplazar la métrica de
> pérdida de tipo Contrastive Loss en favor de una Triplet Loss. Esta
> función avanzada obliga a la red a analizar simultáneamente el ancla, un
> ejemplo positivo y un ejemplo negativo, generando espacios de embeddings
> geométricamente más cohesivos e incrementando la separación en escenarios
> límite.

### Texto propuesto (reemplazo)

> Implementación de arquitecturas de tres ramas con pérdida basada en margen
> relativo. La evidencia empírica recogida en el Experimento 6 demostró que
> la regularización agresiva eleva la AUC pero no mueve el EER, lo que
> indica que el solapamiento residual entre clases no es un problema de
> sobreajuste sino de la naturaleza absoluta de la pérdida contrastiva.
> El reemplazo de Contrastive Loss por Triplet Loss combinada con minería
> online de negativos difíciles (online hard negative mining) optimiza
> directamente la separación relativa entre pares positivos y negativos en
> el espacio de embeddings, atacando exactamente el factor que limita el
> EER en la presente tesis. La estimación cualitativa, basada en la literatura
> y en la geometría del espacio L2-normalizado actual, sitúa el EER alcanzable
> con esta migración en el rango [0.16, 0.18], lo que constituiría una mejora
> sustancial respecto al 0.241 actual sin necesidad de cambiar el dataset ni
> el backbone.

---

## Notas finales para el redactor

1. Los valores numéricos exactos del Experimento 6 se conservan en el
   archivo `EXPERIMENTS.md` del repositorio del proyecto, lo que facilita
   la verificación cruzada al revisor.
2. Los textos propuestos preservan la voz pasiva y el registro académico
   del Anexo III actual, evitando rupturas de estilo.
3. No se sugieren modificaciones al Capítulo 1 (Introducción), Capítulo 2
   (Metodología) ni Capítulo 3 (Herramientas). Estas secciones mantienen
   plena vigencia.
4. La sección 4.3 (Aspectos de ética profesional) y la sección 4.4 (Temas
   disciplinares incluidos) tampoco requieren actualización.
5. Las referencias bibliográficas existentes son suficientes para sostener
   los textos nuevos: la justificación de OHEM (Exp 4) y el límite del
   enfoque offline (Cap 5) ya están respaldadas por las referencias [9],
   [10] y [11] del Anexo III.
