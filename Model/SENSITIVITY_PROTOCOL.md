# Protocolo pre-registrado: sensibilidad del Exp 8 a la selección de época en test

Este documento se redactó **antes de ejecutar** el chequeo y fija el criterio de decisión.
No se modifica una vez conocidos los resultados.

## 1. Pregunta

En el Exp 8, `train_and_eval_resnet` evalúa el fold de test en cada época, conserva la época de
mayor AUC y aplica early stopping sobre esa misma curva. La AUC de CV reportada (0,847 ± 0,018)
es por lo tanto una estimación optimista: la época se eligió con los datos con que luego se mide.

**¿Cuánto se infla la AUC por elegir la época en el fold de test en lugar de en datos de validación
independientes?**

## 2. Diseño

- El código de Exp 8 (`main.py`, `Model/src/train.py`, `Model/models/`) no se modifica.
- **Pares de test externos idénticos a Exp 8**: `set_seed(42)` una vez y, por fold,
  `generar_pares_para_fold(personas_train, personas_test, base, all_skilled=False)` con el RNG global,
  igual que `main.py`. Se conserva `df_test` y se descarta `df_train`.
- **Validación interna**: de las 20 personas de entrenamiento de cada fold, 4 pasan a validación
  (`inner_split(..., n_val=4, seed=2000+k)`) y 16 entrenan. Los pares internos usan RNG locales
  (`Random(3000+k)` entrenamiento, `Random(4000+k)` validación), nunca el global.
- **Entrenamiento**: número fijo de épocas (15), mismos transforms, optimizador, scheduler
  (`T_max` = épocas) e hiperparámetros que Exp 8.
- **Registro por época**: AUC, EER y umbral en validación y en test.
- **Dos selecciones sobre la misma corrida y los mismos pesos**, ambas con la regla de Exp 8
  (mejora estricta, valor inicial 0,0, paciencia 4):
  - *Seleccionada por validación*: regla aplicada a la curva de AUC de validación. Su AUC/EER en test es
    la estimación sin sesgo de selección.
  - *Seleccionada por test*: regla aplicada a la curva de AUC de test (estilo Exp 8). Es la estimación optimista.
- El checkpoint solo se guarda para la época seleccionada por validación
  (`Model/models/sensitivity/siamese_resnet_fold{k}.pth`; el script rechaza `Model/models`).

## 3. Métrica primaria y regla de decisión

- **Primaria**: sesgo pareado en AUC por fold = AUC_test (época por test) − AUC_test (época por validación),
  promediado sobre los 5 folds. El emparejamiento aísla el sesgo de selección del ruido entre corridas y de la
  diferencia 16 vs 20 personas.
- **Regla**: el sesgo se declara **despreciable** si el sesgo medio es **≤ 0,02 de AUC**.
  En caso contrario se informa como la magnitud del optimismo, y la tesis presenta las cifras seleccionadas
  por validación como estimación principal.

## 4. Métricas secundarias

- Sesgo en EER por fold (EER seleccionado por validación − EER seleccionado por test; positivo = optimista).
- Umbral elegido en validación (EER en la época seleccionada, en similitud `1 − d/2`) frente al umbral de
  producción 0,668, y sus FRR, FAR (todos los negativos) y FAR hábil (negativos con una imagen `falsa*`)
  sobre los pares de test de esa época.

## 5. Garantías

- No se ajusta ningún hiperparámetro con estos resultados.
- El modelo de producción no cambia.
- Las métricas de test se registran en cada época solo para calcular el contrafactual; nunca se usan para
  obtener las cifras seleccionadas por validación.

## 6. Cómo ejecutarlo (PC con GPU)

Desde la raíz del repositorio:

```bash
python sensitivity.py --firmas-base "C:\Tesis_Correa\firmas_normalizadas\firmas_normalizadas"
```

Opciones: `--models-dir` (por defecto `Model/models/sensitivity`), `--epochs` (15), `--patience` (4),
`--out`, `--folds 1 2` (subconjunto, útil para pruebas de humo).

- Duración estimada: ~40 min en GPU.
- Salida: `Model/results/sensitivity_exp8.json` (configuración, personas por fold, historial por época,
  resumen por fold y agregado con el veredicto). Se escribe tras cada fold. `Model/results/` está en `.gitignore`.
- Pruebas: `python -m unittest discover -s Model/tests -t .`
