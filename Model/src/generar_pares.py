import os
import itertools
import random
import pandas as pd

BASE_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "firmas_normalizadas"))
if not os.path.isdir(BASE_PATH):
    raise FileNotFoundError(f"BASE_PATH directory does not exist: {BASE_PATH}")

# Carpeta donde se guardarán los CSV
OUTPUT_PATH = os.path.join(os.path.dirname(__file__), "..", "data")
os.makedirs(OUTPUT_PATH, exist_ok=True)

# Persona que vamos a dejar fuera (validación)
persona_val = "persona01"

# Listar todas las carpetas de personas
personas = sorted([p for p in os.listdir(BASE_PATH) if os.path.isdir(os.path.join(BASE_PATH, p)) and p.startswith("persona")])

if not personas:
    raise ValueError(f"No se encontraron carpetas de personas en {BASE_PATH}. Verifica que la carpeta 'firmas_normalizadas' contenga subcarpetas 'personaXX'.")

# Dividir en train y test
if persona_val in personas:
    personas_test = [persona_val]
    personas_train = [p for p in personas if p != persona_val]
else:
    print(f"Advertencia: '{persona_val}' no encontrada. Usando '{personas[-1]}' para validación.")
    personas_test = [personas[-1]]
    personas_train = personas[:-1]

def generar_pares(personas, base_path, modo="train"):
    pares = []

    for persona in personas:
        ruta = os.path.join(base_path, persona)
        archivos = os.listdir(ruta)
        genuinas = [os.path.join(ruta, f) for f in archivos if f.lower().startswith("genuina")]
        falsas   = [os.path.join(ruta, f) for f in archivos if f.lower().startswith("falsa")]

        # Pares positivos: genuina vs genuina
        # 1. Pares Positivos (Genuina vs Genuina)
        for g1, g2 in itertools.combinations(genuinas, 2):
            pares.append([g1, g2, 1])

        # 2. Pares negativos internos: genuina vs falsa (Hábiles)
        negativos_habiles = []
        for g in genuinas:
            for f in falsas:
                negativos_habiles.append([g, f, 0])
        
        # Mezclamos y tomamos solo 35 pares hábiles
        random.shuffle(negativos_habiles)
        pares.extend(negativos_habiles[:35]) 

        # 3. Pares negativos externos: genuina de esta persona vs genuina de otra
        negativos_externos = []
        otras_personas = [p for p in personas if p != persona]
        if otras_personas:
            for otra in random.sample(otras_personas, min(2, len(otras_personas))):
                ruta_otra = os.path.join(base_path, otra)
                genuinas_otra = [os.path.join(ruta_otra, f) for f in os.listdir(ruta_otra) if f.lower().startswith("genuina")]
                if genuinas_otra:
                    for g in random.sample(genuinas_otra, min(2, len(genuinas_otra))):
                        # IMPORTANTE: Aquí agregamos a 'negativos_externos', NO a 'pares' directamente
                        negativos_externos.append([random.choice(genuinas), g, 0])
        
        # Mezclamos y tomamos solo 10 pares externos
        random.shuffle(negativos_externos)
        pares.extend(negativos_externos[:10])

    return pares

# Generar pares
pares_train = generar_pares(personas_train, BASE_PATH, modo="train")
pares_test  = generar_pares(personas_test, BASE_PATH, modo="test")

# Guardar en CSV dentro de /data
df_train = pd.DataFrame(pares_train, columns=["img1", "img2", "label"])
df_test  = pd.DataFrame(pares_test,  columns=["img1", "img2", "label"])

df_train.to_csv(os.path.join(OUTPUT_PATH, "pares_train_2.csv"), index=False)
df_test.to_csv(os.path.join(OUTPUT_PATH, "pares_test_2.csv"), index=False)

print(f"Pares train: {len(df_train)}")
print(f"Pares test: {len(df_test)}")
print(f"Archivos guardados en: {OUTPUT_PATH}")
