import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import tensorflow as tf
import os
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import (
    ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
)

from data import get_data_generators
from model import build_model

BASE_DIR = os.path.dirname(os.path.abspath(__file__))  
PROJECT_ROOT = os.path.dirname(BASE_DIR)

# PATH TO DATASET
FOLDER_PATH = os.path.join(PROJECT_ROOT, "Data", "FER-2013")

EPOCHS = 50

train_set, test_set = get_data_generators()

model = build_model(no_of_classes=7)

opt = Adam(learning_rate=1e-4)
model.compile(
    optimizer=opt,
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

checkpoint = ModelCheckpoint(
    "../saved_model/best_model.keras",
    monitor="val_accuracy",
    verbose=1,
    save_best_only=True,
    mode="max"
)

early_stopping = EarlyStopping(
    monitor="val_accuracy",
    patience=12,
    mode="max",
    min_delta=0.001,
    restore_best_weights=True,
    verbose=1
)

reduce_learningrate = ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=5,
    min_delta=0.0003,
    min_lr=1e-6,
    verbose=1
)

callbacks_list = [
    checkpoint,
    early_stopping,
    reduce_learningrate
]

history = model.fit(
    train_set,
    epochs=EPOCHS,
    validation_data=test_set,
    callbacks=callbacks_list
)
import numpy as np
from tensorflow.keras.models import load_model
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

from dataset import get_data_generators

FOLDER_PATH = os.path.join(PROJECT_ROOT, "Data", "FER-2013")

_, test_set = get_data_generators(FOLDER_PATH)

model = load_model("../saved_model/best_model.keras")

predictions = model.predict(test_set)
y_pred = np.argmax(predictions, axis=1)
y_true = test_set.classes

print("Classification Report:")
print(classification_report(y_true, y_pred))

cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(8,6))
sns.heatmap(cm, annot=True, fmt="d")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.savefig("../results/confusion_matrix.png")
plt.show()