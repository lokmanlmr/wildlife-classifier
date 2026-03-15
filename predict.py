import tensorflow as tf
import numpy as np
import os

# --- 1. Load the Trained Model and Class Names ---
model = tf.keras.models.load_model('animal_tracker_model_final.h5')
class_names = ['bear', 'bird', 'cat', 'leopard', 'otter', 'wolf']

# Image parameters (must match the training script)
IMG_HEIGHT = 224
IMG_WIDTH = 224

# --- 2. Prepare the Image for Prediction ---
# The path to the image you want to classify
image_path = 'test_image.jpg'

print(f"Loading image: {image_path}")
# Load the image and resize it to the target size
img = tf.keras.utils.load_img(
    image_path, target_size=(IMG_HEIGHT, IMG_WIDTH)
)

# Convert the image to a numpy array
img_array = tf.keras.utils.img_to_array(img)
# Add a batch dimension (the model expects a batch of images, not just one)
img_array = tf.expand_dims(img_array, 0) # Create a batch

# --- 3. Make the Prediction ---
predictions = model.predict(img_array)
# The output is a probability distribution, so we find the highest probability
predicted_class_index = np.argmax(predictions[0])
confidence = 100 * np.max(predictions[0])
predicted_class_name = class_names[predicted_class_index]

# --- 4. Display the Result ---
print("\n--- Prediction Result ---")
print(f"This image is most likely a: {predicted_class_name.upper()}")
print(f"Confidence: {confidence:.2f}%")
