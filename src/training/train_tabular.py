import tensorflow as tf
import pandas as pd
from sklearn.preprocessing import StandardScaler

# -------------------------------
#  GPU CHECK
# -------------------------------
print("TensorFlow version:", tf.__version__)
print("GPUs available:", tf.config.list_physical_devices('GPU'))

# -------------------------------
#  LOAD DATA
# -------------------------------
train_df = pd.read_csv("data/tabular/heart/splits/train.csv")
val_df   = pd.read_csv("data/tabular/heart/splits/val.csv")
test_df  = pd.read_csv("data/tabular/heart/splits/test.csv")

X_train, y_train = train_df.drop("target", axis=1), train_df["target"]
X_val, y_val     = val_df.drop("target", axis=1), val_df["target"]
X_test, y_test   = test_df.drop("target", axis=1), test_df["target"]

# -------------------------------
#  MODEL DEFINITION
# -------------------------------
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(X_train.shape[1],)),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(64, activation='relu'),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(1, activation='sigmoid')
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

model.summary()

# -------------------------------
#  TRAINING
# -------------------------------
history = model.fit(
    X_train, y_train,
    epochs=100,
    batch_size=32,
    validation_data=(X_val, y_val),
    verbose=1
)

# -------------------------------
#  EVALUATION
# -------------------------------
test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
print(f"\n Test Accuracy: {test_acc*100:.2f}%")

# -------------------------------
#  SAVE MODEL
# -------------------------------
model.save("models/heart_disease_model_tf.h5")
print(" Model saved as models/heart_disease_model_tf.h5")
