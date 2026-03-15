import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import os

# --- 1. Define Parameters and Paths ---
train_dir = os.path.join('data', 'train')
IMG_HEIGHT = 224
IMG_WIDTH = 224
BATCH_SIZE = 32

# --- 2. Load and Split the Data with Augmentation ---
print("Loading training data with augmentation...")
train_datagen = tf.keras.preprocessing.image.ImageDataGenerator(
    validation_split=0.2,
    rescale=1./255,
    rotation_range=40,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest'
)

train_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE,
    subset='training',
    class_mode='sparse'
)

validation_datagen = tf.keras.preprocessing.image.ImageDataGenerator(
    validation_split=0.2,
    rescale=1./255
)

validation_generator = validation_datagen.flow_from_directory(
    train_dir,
    target_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE,
    subset='validation',
    class_mode='sparse'
)

# --- 3. Build the Model with Fine-Tuning of Top Layers ---
# Load model without the top layer
base_model = tf.keras.applications.MobileNetV2(input_shape=(IMG_HEIGHT, IMG_WIDTH, 3),
                                               include_top=False,
                                               weights='imagenet')

base_model.trainable = True  # Unlock the entire model for fine tuning

# Freeze all layers first
for layer in base_model.layers:
    layer.trainable = False

# Unfreeze top 20 layers for fine tuning
for layer in base_model.layers[-20:]:
    layer.trainable = True

# Model architecture
inputs = keras.Input(shape=(IMG_HEIGHT, IMG_WIDTH, 3))
x = base_model(inputs, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.3)(x)  # Increase dropout to reduce overfitting
outputs = layers.Dense(train_generator.num_classes, activation='softmax')(x)
model = keras.Model(inputs, outputs)

# --- 4. Compile with a lower learning rate for fine tuning ---
model.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-5),
              loss=keras.losses.SparseCategoricalCrossentropy(),
              metrics=['accuracy'])

print("Model built and compiled successfully.")
model.summary()

# --- 5. Train the Model for more epochs ---
epochs = 20
history = model.fit(
    train_generator,
    validation_data=validation_generator,
    epochs=epochs
)

print("--- Training Finished ---")

# --- 6. Evaluate and Save ---
loss, accuracy = model.evaluate(validation_generator)
print(f"\nFinal Validation Accuracy: {accuracy*100:.2f}%")

model.save('animal_tracker_model_finetuned.h5')
print("\nModel saved as animal_tracker_model_finetuned.h5")
