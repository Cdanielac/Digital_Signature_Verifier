"""Asignación de personas a folds, idéntica a la del entrenamiento original.

Los folds del Exp 8 se construyeron sobre carpetas sin ceros a la izquierda
(persona1 ... persona25), ordenadas alfabéticamente: persona1, persona10, ..., persona2.
Si las carpetas se llaman persona01 ... persona25, un `sorted()` directo produce otro
orden y KFold asigna otras personas de test: al evaluar los modelos por fold, parte de
las personas de test habrían sido vistas en entrenamiento. Este módulo ordena siempre
con la clave sin ceros, de modo que los folds no dependen del nombre de las carpetas.
"""

import os
import re

from sklearn.model_selection import KFold

N_FOLDS = 5
SEED = 42
_PATRON = re.compile(r"^persona(\d+)$")


def _clave_original(nombre):
    """persona07 -> 'persona7': el nombre con el que se armaron los folds originales."""
    return f"persona{int(_PATRON.match(nombre).group(1))}"


def listar_personas(base_path):
    """Carpetas personaN de `base_path`, en el orden usado por los folds originales."""
    personas = [
        p for p in os.listdir(base_path)
        if _PATRON.match(p) and os.path.isdir(os.path.join(base_path, p))
    ]
    return sorted(personas, key=_clave_original)


def fold_splits(base_path, n_splits=N_FOLDS, seed=SEED):
    """Lista de (personas_train, personas_test) por fold, con los nombres reales de carpeta."""
    personas = listar_personas(base_path)
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return [
        ([personas[i] for i in train_idx], [personas[i] for i in test_idx])
        for train_idx, test_idx in kf.split(personas)
    ]
