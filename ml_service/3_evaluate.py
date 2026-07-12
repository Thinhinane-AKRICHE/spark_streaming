"""
Etape 3 : evaluer le modele sur le paquet TEST (images jamais vues).
Produit : la note finale (accuracy) + une matrice de confusion + un rapport par classe.
"""
import tensorflow as tf
import numpy as np
import json
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

DATA = "C:/Users/Sirine/Documents/weather-streaming/ml_service/data"
IMG_SIZE = 224
BATCH_SIZE = 32

# --- 1. Charger le modele et les categories ---
print("[info] Chargement du modele...")
model = tf.keras.models.load_model("weather_model.keras")

with open("class_names.json") as f:
    class_names = json.load(f)
print(f"[info] Categories : {class_names}")

# --- 2. Charger le paquet TEST ---
test_ds = tf.keras.utils.image_dataset_from_directory(
    f"{DATA}/test",
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    label_mode="categorical",
    shuffle=False          # important : on garde l'ordre pour la matrice
)

# --- 3. La note officielle ---
loss, acc = model.evaluate(test_ds)
print(f"\n[RESULTAT] Precision sur le TEST : {acc*100:.1f} %\n")

# --- 4. Predictions pour la matrice de confusion ---
print("[info] Calcul des predictions...")
y_true = []
y_pred = []
for images, labels in test_ds:
    preds = model.predict(images, verbose=0)
    y_true.extend(np.argmax(labels.numpy(), axis=1))
    y_pred.extend(np.argmax(preds, axis=1))

y_true = np.array(y_true)
y_pred = np.array(y_pred)

# --- 5. Rapport detaille par categorie ---
print("\n=== Rapport par categorie ===")
print(classification_report(y_true, y_pred, target_names=class_names))

# --- 6. Matrice de confusion (image) ---
cm = confusion_matrix(y_true, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
fig, ax = plt.subplots(figsize=(10, 10))
disp.plot(ax=ax, xticks_rotation=45, cmap="Blues", colorbar=False)
plt.title("Matrice de confusion - Test")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=120)
print("[info] Matrice de confusion sauvegardee : confusion_matrix.png")
print("[info] Termine !")