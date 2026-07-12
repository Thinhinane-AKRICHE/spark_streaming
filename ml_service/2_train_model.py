"""
Etape 2 : entrainer le modele (MobileNetV2 - transfer learning)
Classe les images meteo en 11 categories.
"""
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
import json

# --- Reglages ---
DATA = "C:/Users/Sirine/Documents/weather-streaming/ml_service/data"
IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 10

# --- 1. Charger les images ---
print("[info] Chargement des images...")

train_ds = tf.keras.utils.image_dataset_from_directory(
    f"{DATA}/train",
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    label_mode="categorical"
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    f"{DATA}/val",
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    label_mode="categorical"
)

# On garde les noms des categories (dans l'ordre) pour plus tard
class_names = train_ds.class_names
print(f"[info] Categories : {class_names}")
with open("class_names.json", "w") as f:
    json.dump(class_names, f)

# Optimisation de la vitesse de lecture
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.prefetch(AUTOTUNE)
val_ds   = val_ds.prefetch(AUTOTUNE)

# --- 2. Construire le modele (transfer learning) ---
print("[info] Construction du modele...")

# On prend MobileNetV2 pre-entraine, SANS sa derniere couche
base = MobileNetV2(
    input_shape=(IMG_SIZE, IMG_SIZE, 3),
    include_top=False,
    weights="imagenet"
)
base.trainable = False  # on GELE le modele de base (il sait deja voir les images)

# On ajoute NOTRE tete pour les 11 categories meteo
model = models.Sequential([
    layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3)),
    layers.Rescaling(1./127.5, offset=-1),   # normalisation attendue par MobileNetV2
    base,
    layers.GlobalAveragePooling2D(),
    layers.Dropout(0.2),
    layers.Dense(len(class_names), activation="softmax")  # 11 sorties
])

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# --- 3. Entrainer ---
print("[info] Debut de l'entrainement...")
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS
)

# --- 4. Sauvegarder le modele ---
model.save("weather_model.keras")
print("[info] Modele sauvegarde : weather_model.keras")
print("[info] Termine !")