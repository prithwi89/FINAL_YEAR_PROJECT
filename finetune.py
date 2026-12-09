"""import tensorflow as tf
from sklearn.metrics import classification_report
from config import CLASSES, THRESHOLD
from data_multilabel import make_dataset

model = tf.keras.models.load_model("models/mobilenet_multilabel.keras", compile=False)
for layer in model.layers[-40:]:
    if not isinstance(layer, tf.keras.layers.BatchNormalization):
        layer.trainable = True
model.compile(optimizer=tf.keras.optimizers.Adam(1e-5), loss="binary_crossentropy",
              metrics=[tf.keras.metrics.AUC(name="auc", multi_label=True)])

train_ds, _ = make_dataset("train", training=True)
val_ds, _ = make_dataset("val")
test_ds, y_test = make_dataset("test")
cb = [tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True)]
model.fit(train_ds, validation_data=val_ds, epochs=15, callbacks=cb)

p = model.predict(test_ds, verbose=0)
print(classification_report(y_test.astype(int), (p >= THRESHOLD).astype(int),
                            target_names=CLASSES, zero_division=0))
model.save("models/mobilenet_ft_multilabel.keras")"""
import os
import tensorflow as tf
from sklearn.metrics import classification_report
from config import CLASSES, THRESHOLD, MODELS_DIR
from data_multilabel import make_dataset

# 1. Load the pre-trained multi-label MobileNet baseline
base_model_path = os.path.join(MODELS_DIR, "mobilenet_multilabel.keras")
print(f"Loading base model from {base_model_path}...")
model = tf.keras.models.load_model(base_model_path, compile=False)

# 2. Unfreeze the last 50 layers for fine-tuning while preserving BatchNormalization stats
print("Unfreezing deep layers for fine-tuning...")
for layer in model.layers[-50:]:
    if not isinstance(layer, tf.keras.layers.BatchNormalization):
        layer.trainable = True

# 3. Compile with a lower learning rate suited for fine-tuning
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
    loss="binary_crossentropy",
    metrics=[tf.keras.metrics.AUC(name="auc", multi_label=True)]
)

# 4. Load train, validation, and test datasets
print("Loading tf.data pipelines...")
train_ds, _ = make_dataset("train", training=True)
val_ds, _ = make_dataset("val")
test_ds, y_test = make_dataset("test")

# 5. Define training callbacks
ft_model_path = os.path.join(MODELS_DIR, "mobilenet_ft_multilabel.keras")
cb = [
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", 
        patience=4, 
        restore_best_weights=True
    ),
    tf.keras.callbacks.ModelCheckpoint(
        filepath=ft_model_path, 
        monitor="val_loss", 
        save_best_only=True
    )
]

# 6. Fit the fine-tuned model
print("Starting fine-tuning...")
model.fit(
    train_ds, 
    validation_data=val_ds, 
    epochs=15, 
    callbacks=cb
)

# 7. Evaluate on the test set using the tuned sigmoid threshold
print("\nEvaluating fine-tuned model performance...")
predictions = model.predict(test_ds, verbose=0)
binary_preds = (predictions >= THRESHOLD).astype(int)

print(classification_report(
    y_test.astype(int), 
    binary_preds,
    target_names=CLASSES, 
    zero_division=0
))

# Save final weights
model.save(ft_model_path)
print(f"Fine-tuned model successfully saved to {ft_model_path}")