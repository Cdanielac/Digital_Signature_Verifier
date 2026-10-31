import os
import itertools
import random
import pandas as pd


def generar_pares(personas, base_path, modo="train", all_skilled=False, rng=None):
    """Genera pares positivos (genuina-genuina), negativos hábiles (genuina-falsa)
    y negativos externos (genuina propia vs genuina de otra persona).

    all_skilled: solo con modo="train", usa TODAS las combinaciones genuina-falsa
    (sin el tope de 35). En modo="test" se ignora: las reglas de test no cambian.
    rng: generador `random.Random` opcional; por defecto usa el RNG global (Exp 8).
    """
    rng = rng if rng is not None else random
    usar_todas = all_skilled and modo == "train"
    pares = []

    for persona in personas:
        ruta = os.path.join(base_path, persona)
        archivos = os.listdir(ruta)
        genuinas = [os.path.join(ruta, f) for f in archivos if f.lower().startswith("genuina")]
        falsas = [os.path.join(ruta, f) for f in archivos if f.lower().startswith("falsa")]

        # 1. Pares positivos: todas las combinaciones de genuinas (sin repetición)
        for g1, g2 in itertools.combinations(genuinas, 2):
            pares.append([g1, g2, 1])

        # 2. Pares negativos hábiles: genuina vs falsa (skilled forgeries)
        negativos_habiles = [[g, f, 0] for g in genuinas for f in falsas]
        rng.shuffle(negativos_habiles)
        pares.extend(negativos_habiles if usar_todas else negativos_habiles[:35])

        # 3. Pares negativos externos: genuina propia vs genuina de otra persona.
        # Expandimos el muestreo (8 personas × 4 genuinas, cap 30) para forzar
        # al modelo a discriminar identidad — el caso más difícil en verificación.
        negativos_externos = []
        otras_personas = [p for p in personas if p != persona]
        if otras_personas:
            n_otras = min(8, len(otras_personas))
            for otra in rng.sample(otras_personas, n_otras):
                ruta_otra = os.path.join(base_path, otra)
                genuinas_otra = [
                    os.path.join(ruta_otra, f)
                    for f in os.listdir(ruta_otra)
                    if f.lower().startswith("genuina")
                ]
                if genuinas_otra:
                    n_g = min(4, len(genuinas_otra))
                    for g in rng.sample(genuinas_otra, n_g):
                        negativos_externos.append([rng.choice(genuinas), g, 0])
        rng.shuffle(negativos_externos)
        pares.extend(negativos_externos[:30])

    return pares


def generar_pares_para_fold(personas_train, personas_test, base_path, all_skilled=False):
    """Genera DataFrames de train y test para un fold de cross-validation."""
    df_train = pd.DataFrame(
        generar_pares(personas_train, base_path, modo="train", all_skilled=all_skilled),
        columns=["img1", "img2", "label"],
    )
    df_test = pd.DataFrame(
        generar_pares(personas_test, base_path, modo="test"),
        columns=["img1", "img2", "label"],
    )
    return df_train, df_test


if __name__ == "__main__":
    # Ejecución directa: regenera los CSVs persistentes en /data con split fijo
    # leave-one-person-out (persona01 = test). Solo se usa cuando este archivo
    # se corre como script — main.py usa generar_pares_para_fold() in-memory.
    BASE_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "firmas_normalizadas"))
    if not os.path.isdir(BASE_PATH):
        raise FileNotFoundError(f"BASE_PATH directory does not exist: {BASE_PATH}")

    OUTPUT_PATH = os.path.join(os.path.dirname(__file__), "..", "data")
    os.makedirs(OUTPUT_PATH, exist_ok=True)

    persona_val = "persona01"

    personas = sorted([
        p for p in os.listdir(BASE_PATH)
        if os.path.isdir(os.path.join(BASE_PATH, p)) and p.startswith("persona")
    ])

    if not personas:
        raise ValueError(
            f"No se encontraron carpetas de personas en {BASE_PATH}. "
            "Verifica que la carpeta 'firmas_normalizadas' contenga subcarpetas 'personaXX'."
        )

    if persona_val in personas:
        personas_test = [persona_val]
        personas_train = [p for p in personas if p != persona_val]
    else:
        print(f"Advertencia: '{persona_val}' no encontrada. Usando '{personas[-1]}' para validación.")
        personas_test = [personas[-1]]
        personas_train = personas[:-1]

    pares_train = generar_pares(personas_train, BASE_PATH, modo="train")
    pares_test = generar_pares(personas_test, BASE_PATH, modo="test")

    df_train = pd.DataFrame(pares_train, columns=["img1", "img2", "label"])
    df_test = pd.DataFrame(pares_test, columns=["img1", "img2", "label"])

    df_train.to_csv(os.path.join(OUTPUT_PATH, "pares_train_2.csv"), index=False)
    df_test.to_csv(os.path.join(OUTPUT_PATH, "pares_test_2.csv"), index=False)

    print(f"Pares train: {len(df_train)}")
    print(f"Pares test: {len(df_test)}")
    print(f"Archivos guardados en: {OUTPUT_PATH}")
