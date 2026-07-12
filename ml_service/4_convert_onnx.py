"""
Etape 4 : convertir le modele .keras en .onnx (le format demande par le prof).
Puis verifier que le .onnx predit PAREIL que le .keras.
"""
import tensorflow as tf
import tf2onnx
import onnx
import numpy as np
import onnxruntime as ort

IMG_SIZE = 224

# --- 1. Charger le modele Keras ---
print("[info] Chargement du modele .keras...")
model = tf.keras.models.load_model("weather_model.keras")

# --- 2. Convertir en ONNX ---
print("[info] Conversion en ONNX...")
# On decrit la forme de l'entree : une image 224x224x3
spec = (tf.TensorSpec((None, IMG_SIZE, IMG_SIZE, 3), tf.float32, name="input"),)

onnx_model, _ = tf2onnx.convert.from_keras(model, input_signature=spec, opset=13)
onnx.save(onnx_model, "weather_model.onnx")
print("[info] Modele sauvegarde : weather_model.onnx")

# --- 3. VERIFICATION : le .onnx predit-il pareil que le .keras ? ---
print("[info] Verification (keras vs onnx)...")

# Une fausse image aleatoire pour tester
fake = np.random.rand(1, IMG_SIZE, IMG_SIZE, 3).astype(np.float32)

# Prediction avec Keras
pred_keras = model.predict(fake, verbose=0)

# Prediction avec ONNX
session = ort.InferenceSession("weather_model.onnx")
input_name = session.get_inputs()[0].name
pred_onnx = session.run(None, {input_name: fake})[0]

# On compare
ecart = np.abs(pred_keras - pred_onnx).max()
print(f"[info] Ecart max entre keras et onnx : {ecart:.6f}")

if ecart < 0.001:
    print("[OK] Les deux modeles predisent PAREIL. Conversion reussie ! ✅")
else:
    print("[ATTENTION] Ecart important, a verifier.")

print("[info] Termine !")