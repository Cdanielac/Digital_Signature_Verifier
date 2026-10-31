"""Normalización de puntajes S-norm (solo numpy, sin torch).

Una implementación única, usada por el backend y por `Model/build_snorm_assets.py`.

La similitud cruda depende de la escala de cada modelo entrenado (el umbral EER varía
entre folds). S-norm la expresa respecto de una cohorte de firmas genuinas conocidas:

    sim(a, b)    = 1 - ||e_a - e_b|| / 2          (embeddings L2-normalizados)
    mu_x, sd_x   = media y desvío de sim(x, c) sobre la cohorte C
    S-norm(a, b) = 0.5 * [ (sim - mu_b) / sd_b + (sim - mu_a) / sd_a ]
"""

import numpy as np


def similarity(e1, e2) -> float:
    """Similitud 1 - dist/2 entre dos embeddings L2-normalizados."""
    return float(1.0 - np.linalg.norm(np.asarray(e1, float) - np.asarray(e2, float)) / 2.0)


def cohort_stats(embedding, cohort) -> tuple:
    """Media y desvío (muestral, ddof=1) de la similitud de `embedding` con cada fila de `cohort`."""
    cohort = np.asarray(cohort, dtype=np.float64)
    if cohort.ndim != 2 or cohort.shape[0] < 2:
        raise ValueError("La cohorte necesita al menos 2 embeddings (matriz N x D)")
    dists = np.linalg.norm(cohort - np.asarray(embedding, dtype=np.float64), axis=1)
    sims = 1.0 - dists / 2.0
    return float(sims.mean()), float(sims.std(ddof=1))


def snorm(sim: float, stats_a: tuple, stats_b: tuple) -> float:
    """Puntaje S-norm simétrico a partir de la similitud y las estadísticas (media, desvío) de cada firma."""
    (mu_a, sd_a), (mu_b, sd_b) = stats_a, stats_b
    if sd_a <= 0 or sd_b <= 0:
        raise ValueError("El desvío de la cohorte debe ser positivo")
    return 0.5 * ((sim - mu_b) / sd_b + (sim - mu_a) / sd_a)
