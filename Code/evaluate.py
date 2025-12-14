import os

import numpy as np
from tensorflow.keras.models import load_model
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

from data import get_data_generators, PROJECT_ROOT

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