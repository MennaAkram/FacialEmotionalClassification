import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BASE_DIR)
DATA_DIR = os.path.join(PROJECT_ROOT, "Data", "FER-2013")

train_path = os.path.join(DATA_DIR, "train")
test_path  = os.path.join(DATA_DIR, "test")


PICTURE_SIZE = 48
BATCH_SIZE = 128

def get_data_generators():
    datagen_train = ImageDataGenerator(rescale=1./255)
    datagen_test  = ImageDataGenerator(rescale=1./255)

    train_set = datagen_train.flow_from_directory(
        train_path,
        target_size=(PICTURE_SIZE, PICTURE_SIZE),
        color_mode="grayscale",
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        shuffle=True
    )

    test_set = datagen_test.flow_from_directory(
        test_path,
        target_size=(PICTURE_SIZE, PICTURE_SIZE),
        color_mode="grayscale",
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        shuffle=False
    )

    return train_set, test_set


if __name__ == "__main__":
    train_set, test_set = get_data_generators()

    print("=== DATA GENERATORS INITIALIZED ===")
    print(f"Train samples: {train_set.n}")
    print(f"Test samples:  {test_set.n}")
    print(f"Number of classes: {train_set.num_classes}")
    print("Class indices:", train_set.class_indices)

    x_batch, y_batch = next(train_set)
    print("\n=== ONE TRAINING BATCH ===")
    print("Input batch shape:", x_batch.shape)
    print("Label batch shape:", y_batch.shape)
    print("Pixel value range:",
          f"min={x_batch.min():.3f}, max={x_batch.max():.3f}")
