"""
Etape 1 : decouper le dataset en train / val / test
"""
import os
import shutil
import random

SOURCE = "C:/Users/Sirine/Documents/weather-streaming/dataset"
DEST   = "C:/Users/Sirine/Documents/weather-streaming/ml_service/data"

P_TRAIN = 0.70
P_VAL   = 0.15
# le reste (0.15) -> test

random.seed(42)  # meme decoupage a chaque fois (reproductible)

# On trouve les categories (les sous-dossiers du dataset)
categories = [
    d for d in os.listdir(SOURCE)
    if os.path.isdir(os.path.join(SOURCE, d))
]
print(f"[info] {len(categories)} categories : {categories}")

# On cree les dossiers de sortie
for split in ["train", "val", "test"]:
    for cat in categories:
        os.makedirs(os.path.join(DEST, split, cat), exist_ok=True)

# On repartit les images
total = 0
for cat in categories:
    dossier_cat = os.path.join(SOURCE, cat)
    images = [f for f in os.listdir(dossier_cat)
              if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    random.shuffle(images)

    n = len(images)
    n_train = int(n * P_TRAIN)
    n_val   = int(n * P_VAL)

    paquets = {
        "train": images[:n_train],
        "val":   images[n_train:n_train + n_val],
        "test":  images[n_train + n_val:],
    }

    for split, fichiers in paquets.items():
        for f in fichiers:
            src = os.path.join(dossier_cat, f)
            dst = os.path.join(DEST, split, cat, f)
            shutil.copy(src, dst)   # COPIE : les originaux restent intacts

    total += n
    print(f"  {cat:12s} : {n:4d} -> train={n_train}, val={n_val}, test={n - n_train - n_val}")

print(f"[info] Termine ! {total} images reparties dans {DEST}")